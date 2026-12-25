package operator

import (
	"errors"
	"fmt"

	"github.com/frinknet/tensitive/pkg/tensor"
)

// convTileFloats bounds one worker's im2col tile (128 KiB) so the GEMM over it
// stays in cache.
const convTileFloats = 1 << 15

// Conv1D performs a deterministic CPU Conv1d.
// activation: [batch, in_channels, length] F32
// kernel: [out_channels, in_channels/groups, kernel_size] (F32, INT8, or INT4)
// bias: [out_channels] F32 (optional)
func Conv1D(activation *tensor.Tensor, kernel WeightTensor, bias *tensor.Tensor, stride, padding, dilation, groups int64) (*tensor.Tensor, error) {
	return conv1DWithAsymmetricPadding(activation, kernel, bias, stride, padding, padding, dilation, groups)
}

// Conv1DLeftPad is Conv1D with left-only zero padding and no right padding.
func Conv1DLeftPad(activation *tensor.Tensor, kernel WeightTensor, bias *tensor.Tensor, stride, leftPadding, dilation, groups int64) (*tensor.Tensor, error) {
	return conv1DWithAsymmetricPadding(activation, kernel, bias, stride, leftPadding, 0, dilation, groups)
}

func conv1DWithAsymmetricPadding(
	activation *tensor.Tensor, kernel WeightTensor, bias *tensor.Tensor,
	stride, leftPadding, rightPadding, dilation, groups int64,
) (*tensor.Tensor, error) {
	p, out, biasData, err := prepareConv1D(activation, kernel.Tensor, bias, stride, leftPadding, rightPadding, dilation, groups)
	if err != nil {
		return nil, err
	}

	if groups != 1 {
		return nil, fmt.Errorf("operator: conv1d quantized path requires groups=1, got %d", groups)
	}

	inputData := activation.RawData()
	outData := out.RawData()

	switch kernel.DType {
	case WeightF32:
		conv1DFastGroups1F32(inputData, kernel.Tensor.RawData(), biasData,
			p.batch, p.inChannels, p.length, p.outChannels, p.kernelSize, p.outLength,
			stride, leftPadding, dilation, outData)
	case WeightINT8, WeightINT4:
		conv1DQuantizedGroups1(inputData, kernel.Tensor, kernel.DType, kernel.Scale, biasData,
			p.batch, p.inChannels, p.length, p.outChannels, p.kernelSize, p.outLength,
			stride, leftPadding, dilation, outData)
	default:
		return nil, fmt.Errorf("operator: conv1d unsupported weight dtype %q", kernel.DType)
	}

	return out, nil
}

// conv1DFastGroups1F32 is the im2col fast path for F32 kernel.
func conv1DFastGroups1F32(
	inputData, kernelData, biasData []float32,
	batch, inCh, length, outCh, kSize, outLen,
	stride, leftPadding, dilation int64,
	outData []float32,
) {
	tileRows := max(1, convTileFloats/max(1, int(inCh*kSize)))
	if int(outLen) <= tileRows {
		conv1DIm2colFullF32(inputData, kernelData, biasData, batch, inCh, length, outCh, kSize, outLen,
			stride, leftPadding, dilation, outData)
		return
	}
	conv1DIm2colTiledF32(inputData, kernelData, biasData, batch, inCh, length, outCh, kSize, outLen,
		stride, leftPadding, dilation, outData, tileRows)
}

func conv1DIm2colFullF32(
	inputData, kernelData, biasData []float32,
	batch, inCh, length, outCh, kSize, outLen,
	stride, leftPadding, dilation int64,
	outData []float32,
) {
	patchLen := int(inCh * kSize)
	outChI := int(outCh)
	outLenI := int(outLen)
	inBatch := int(inCh * length)

	imcol := make([]float32, int(outLen)*patchLen)

	for b := range int(batch) {
		fillIm2colRowsF32(imcol, inputData[b*inBatch:(b+1)*inBatch], inCh, length, kSize,
			stride, leftPadding, dilation, 0, outLenI)

		outB := outData[b*outChI*outLenI : (b+1)*outChI*outLenI]
		im2colGEMMF32(imcol, kernelData, biasData, patchLen, 0, outChI, outB, outLenI, 0, outLenI)
	}
}

func conv1DIm2colTiledF32(
	inputData, kernelData, biasData []float32,
	batch, inCh, length, outCh, kSize, outLen,
	stride, leftPadding, dilation int64,
	outData []float32, tileRows int,
) {
	patchLen := int(inCh * kSize)
	outChI := int(outCh)
	outLenI := int(outLen)
	inBatch := int(inCh * length)
	tiles := (outLenI + tileRows - 1) / tileRows

	for b := range int(batch) {
		in := inputData[b*inBatch : (b+1)*inBatch]
		outB := outData[b*outChI*outLenI : (b+1)*outChI*outLenI]

		for tile := 0; tile < tiles; tile++ {
			ox0 := tile * tileRows
			rows := min(tileRows, outLenI-ox0)
			imcol := make([]float32, rows*patchLen)
			fillIm2colRowsF32(imcol, in, inCh, length, kSize, stride, leftPadding, dilation, ox0, rows)
			im2colGEMMF32(imcol, kernelData, biasData, patchLen, 0, outChI, outB, outLenI, ox0, rows)
		}
	}
}

func fillIm2colRowsF32(
	imcol, in []float32,
	inCh, length, kSize, stride, leftPadding, dilation int64,
	ox0, rows int,
) {
	kSizeI := int(kSize)
	lenI := int(length)
	patchLen := int(inCh) * kSizeI

	for r := range rows {
		start := int64(ox0+r)*stride - leftPadding
		inside := start >= 0 && start+(kSize-1)*dilation < length
		row := imcol[r*patchLen : (r+1)*patchLen]

		for ic := range int(inCh) {
			dst := row[ic*kSizeI : (ic+1)*kSizeI]
			src := in[ic*lenI : (ic+1)*lenI]

			if inside && dilation == 1 {
				copy(dst, src[start:start+kSize])
				continue
			}

			for kx := range dst {
				pos := start + int64(kx)*dilation
				if pos >= 0 && pos < int64(lenI) {
					dst[kx] = src[pos]
				} else {
					dst[kx] = 0
				}
			}
		}
	}
}

func im2colGEMMF32(
	imcol, kernelData, biasData []float32,
	patchLen, ocLo, ocHi int,
	out []float32, outLen, ox0, rows int,
) {
	m := ocHi - ocLo
	kRows := kernelData[ocLo*patchLen : ocHi*patchLen]
	patches := imcol[:rows*patchLen]

	if rows < 4 && m >= 4 {
		prod := make([]float32, rows*m)
		tensor.MatMulTransB(prod, m, patches, kRows, rows, m, patchLen)

		for r := range rows {
			for i, v := range prod[r*m : (r+1)*m] {
				out[(ocLo+i)*outLen+ox0+r] = v
			}
		}

	} else {
		tensor.MatMulTransB(out[ocLo*outLen+ox0:], outLen, kRows, patches, m, rows, patchLen)
	}

	if biasData == nil {
		return
	}

	for oc := ocLo; oc < ocHi; oc++ {
		bv := biasData[oc]
		outRow := out[oc*outLen+ox0 : oc*outLen+ox0+rows]
		for r := range outRow {
			outRow[r] += bv
		}
	}
}

// conv1DQuantizedGroups1 is the direct convolution path for quantized kernels.
func conv1DQuantizedGroups1(
	inputData []float32, kernel *tensor.Tensor, kernelDType WeightDType, kernelScale float32,
	biasData []float32,
	batch, inCh, length, outCh, kSize, outLen,
	stride, leftPadding, dilation int64,
	outData []float32,
) {
	inChI := int(inCh)
	lenI := int(length)
	outChI := int(outCh)
	kSizeI := int(kSize)
	outLenI := int(outLen)
	inBatch := inChI * lenI
	outBatch := outChI * outLenI
	kPatch := inChI * kSizeI

	kernelData := kernel.RawData()

	for b := range batch {
		inBase := int(b) * inBatch
		outBase := int(b) * outBatch

		for oc := range outChI {
			wBase := oc * kPatch
			outRow := outData[outBase+oc*outLenI : outBase+(oc+1)*outLenI]

			for ox := range outLenI {
				acc := float32(0)
				if biasData != nil {
					acc = biasData[oc]
				}
				start := int64(ox)*stride - leftPadding

				for ic := range inChI {
					inCBase := inBase + ic*lenI
					wICBase := wBase + ic*kSizeI

					for kx := range kSizeI {
						pos := start + int64(kx)*dilation
						if pos < 0 || pos >= int64(lenI) {
							continue
						}

						xVal := inputData[inCBase+int(pos)]
						var wVal float32
						switch kernelDType {
						case WeightINT8:
							wVal = float32(int8(kernelData[wICBase+kx])) * kernelScale
						case WeightINT4:
							ab := int8(kernelData[(wICBase+kx)/2])
							var nib byte
							if kx%2 == 0 {
								nib = byte(ab >> 4)
							} else {
								nib = byte(ab & 0x0f)
							}
							wVal = float32(int(nib)-8) * kernelScale
						}
						acc += xVal * wVal
					}
				}

				outRow[ox] = acc
			}
		}
	}
}

type conv1DParams struct {
	batch       int64
	inChannels  int64
	length      int64
	outChannels int64
	kInChannels int64
	kernelSize  int64
	outLength   int64
	inPerGroup  int64
	outPerGroup int64
}

func prepareConv1D(
	activation, kernel *tensor.Tensor, bias *tensor.Tensor,
	stride, leftPadding, rightPadding, dilation, groups int64,
) (conv1DParams, *tensor.Tensor, []float32, error) {
	if activation == nil || kernel == nil {
		return conv1DParams{}, nil, nil, errors.New("operator: conv1d requires non-nil activation/kernel")
	}

	if stride <= 0 || dilation <= 0 || groups <= 0 {
		return conv1DParams{}, nil, nil, errors.New("operator: conv1d stride/dilation/groups must be > 0")
	}

	inShape := activation.Shape()
	kShape := kernel.Shape()

	if len(inShape) != 3 || len(kShape) != 3 {
		return conv1DParams{}, nil, nil, fmt.Errorf("operator: conv1d expects activation/kernel rank 3, got %v and %v", inShape, kShape)
	}

	p := conv1DParams{
		batch:       inShape[0],
		inChannels:  inShape[1],
		length:      inShape[2],
		outChannels: kShape[0],
		kInChannels: kShape[1],
		kernelSize:  kShape[2],
	}

	if p.inChannels%groups != 0 || p.outChannels%groups != 0 {
		return conv1DParams{}, nil, nil, fmt.Errorf("operator: conv1d channels not divisible by groups (%d, %d, groups=%d)", p.inChannels, p.outChannels, groups)
	}

	if p.kInChannels != p.inChannels/groups {
		return conv1DParams{}, nil, nil, fmt.Errorf("operator: conv1d kernel in_channels/groups mismatch: got %d want %d", p.kInChannels, p.inChannels/groups)
	}

	p.inPerGroup = p.inChannels / groups
	p.outPerGroup = p.outChannels / groups

	if bias != nil {
		bShape := bias.Shape()
		if len(bShape) != 1 || bShape[0] != p.outChannels {
			return conv1DParams{}, nil, nil, fmt.Errorf("operator: conv1d bias shape %v does not match out_channels %d", bShape, p.outChannels)
		}
	}

	p.outLength = (p.length+leftPadding+rightPadding-dilation*(p.kernelSize-1)-1)/stride + 1
	if p.outLength <= 0 {
		return conv1DParams{}, nil, nil, fmt.Errorf("operator: conv1d produced non-positive output length %d", p.outLength)
	}

	out, err := tensor.Zeros([]int64{p.batch, p.outChannels, p.outLength})
	if err != nil {
		return conv1DParams{}, nil, nil, err
	}

	var biasData []float32
	if bias != nil {
		biasData = bias.RawData()
	}

	return p, out, biasData, nil
}

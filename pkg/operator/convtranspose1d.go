package operator

import (
	"errors"
	"fmt"

	"github.com/frinknet/tensitive/pkg/tensor"
)

// RepackConvTransposeKernel repacks a ConvTranspose1D weight tensor from the
// standard [inCh, outCh, kSize] layout to [kSize, outCh, inCh].
func RepackConvTransposeKernel(kernel *tensor.Tensor) []float32 {
	s := kernel.Shape() // [inCh, outCh, kSize]
	inChI := int(s[0])
	outChI := int(s[1])
	kSizeI := int(s[2])
	data := kernel.RawData()

	kernelT := make([]float32, kSizeI*outChI*inChI)
	for ic := range inChI {
		for oc := range outChI {
			for kx := range kSizeI {
				kernelT[(kx*outChI+oc)*inChI+ic] = data[(ic*outChI+oc)*kSizeI+kx]
			}
		}
	}

	return kernelT
}

// ConvTranspose1DPrePacked is like ConvTranspose1D but accepts a pre-packed
// kernelT.
func ConvTranspose1DPrePacked(activation *tensor.Tensor, kernel WeightTensor, bias *tensor.Tensor, kernelT []float32, stride, padding, outputPadding, dilation, groups int64) (*tensor.Tensor, error) {
	return ConvTranspose1DPrePackedRightTrim(activation, kernel, bias, kernelT, stride, padding, outputPadding, dilation, groups, 0)
}

// ConvTranspose1DPrePackedRightTrim trims rightTrim samples from the output
// tail during convolution.
func ConvTranspose1DPrePackedRightTrim(activation *tensor.Tensor, kernel WeightTensor, bias *tensor.Tensor, kernelT []float32, stride, padding, outputPadding, dilation, groups, rightTrim int64) (*tensor.Tensor, error) {
	if groups != 1 {
		return nil, fmt.Errorf("operator: ConvTranspose1DPrePacked requires groups=1, got %d", groups)
	}

	if kernel.DType != WeightF32 {
		return nil, fmt.Errorf("operator: ConvTranspose1DPrePacked requires F32 kernel, got %q", kernel.DType)
	}

	if kernelT == nil {
		return ConvTranspose1DRightTrim(activation, kernel, bias, stride, padding, outputPadding, dilation, groups, rightTrim)
	}

	p, out, biasData, err := prepareConvTranspose1D(activation, kernel.Tensor, bias, stride, padding, outputPadding, dilation, groups, rightTrim)
	if err != nil {
		return nil, err
	}

	inShape := activation.Shape()
	kShape := kernel.Tensor.Shape()

	expected := int(inShape[1] * kShape[1] * kShape[2])
	if len(kernelT) != expected {
		return nil, fmt.Errorf("operator: prepacked kernel length mismatch: got %d want %d", len(kernelT), expected)
	}

	convTranspose1DGroups1F32(activation.RawData(), nil, biasData, kernelT,
		p.batch, p.inChannels, p.inLength, p.outChannels, p.kernelSize, p.outLength,
		stride, padding, dilation, out.RawData())

	return out, nil
}

// ConvTranspose1D performs a deterministic CPU ConvTranspose1d.
func ConvTranspose1D(activation *tensor.Tensor, kernel WeightTensor, bias *tensor.Tensor, stride, padding, outputPadding, dilation, groups int64) (*tensor.Tensor, error) {
	return ConvTranspose1DRightTrim(activation, kernel, bias, stride, padding, outputPadding, dilation, groups, 0)
}

// ConvTranspose1DRightTrim is ConvTranspose1D with optional tail trimming.
func ConvTranspose1DRightTrim(activation *tensor.Tensor, kernel WeightTensor, bias *tensor.Tensor, stride, padding, outputPadding, dilation, groups, rightTrim int64) (*tensor.Tensor, error) {
	p, out, biasData, err := prepareConvTranspose1D(activation, kernel.Tensor, bias, stride, padding, outputPadding, dilation, groups, rightTrim)
	if err != nil {
		return nil, err
	}

	inputData := activation.RawData()
	kernelData := kernel.Tensor.RawData()
	outData := out.RawData()

	if groups == 1 {
		switch kernel.DType {
		case WeightF32:
			convTranspose1DGroups1F32(inputData, kernelData, biasData, nil,
				p.batch, p.inChannels, p.inLength, p.outChannels, p.kernelSize, p.outLength,
				stride, padding, dilation, outData)
		case WeightINT8, WeightINT4:
			convTranspose1DQuantizedGroups1(inputData, kernel.Tensor, kernel.DType, kernel.Scale, biasData,
				p.batch, p.inChannels, p.inLength, p.outChannels, p.kernelSize, p.outLength,
				stride, padding, dilation, outData)
		default:
			return nil, fmt.Errorf("operator: convtranspose1d unsupported weight dtype %q", kernel.DType)
		}

		return out, nil
	}

	if groups == p.inChannels {
		convTranspose1DFastDepthwiseF32(inputData, kernelData, biasData,
			p.batch, p.inChannels, p.inLength, p.outPerGroup, p.kernelSize, p.outLength,
			stride, padding, dilation, outData)

		return out, nil
	}

	convTranspose1DGroupedF32(inputData, kernelData, outData,
		p.batch, p.inChannels, p.inLength, p.outChannels, p.kernelSize, p.outLength,
		p.inPerGroup, p.outPerGroup, stride, padding, dilation)

	addConvTransposeBias(outData, biasData, p.batch, p.outChannels, p.outLength)

	return out, nil
}

type convTranspose1DParams struct {
	batch       int64
	inChannels  int64
	inLength    int64
	outChannels int64
	outPerGroup int64
	inPerGroup  int64
	kernelSize  int64
	outLength   int64
}

func prepareConvTranspose1D(
	activation, kernel *tensor.Tensor, bias *tensor.Tensor,
	stride, padding, outputPadding, dilation, groups, rightTrim int64,
) (convTranspose1DParams, *tensor.Tensor, []float32, error) {
	if activation == nil || kernel == nil {
		return convTranspose1DParams{}, nil, nil, errors.New("operator: convtranspose1d requires non-nil activation/kernel")
	}

	if stride <= 0 || dilation <= 0 || groups <= 0 {
		return convTranspose1DParams{}, nil, nil, errors.New("operator: convtranspose1d stride/dilation/groups must be > 0")
	}

	if outputPadding < 0 || outputPadding >= stride {
		return convTranspose1DParams{}, nil, nil, fmt.Errorf("operator: convtranspose1d output_padding must be in [0, stride), got %d", outputPadding)
	}

	inShape := activation.Shape()

	kShape := kernel.Shape()
	if len(inShape) != 3 || len(kShape) != 3 {
		return convTranspose1DParams{}, nil, nil, fmt.Errorf("operator: convtranspose1d expects activation/kernel rank 3, got %v and %v", inShape, kShape)
	}

	p := convTranspose1DParams{
		batch:       inShape[0],
		inChannels:  inShape[1],
		inLength:    inShape[2],
		outPerGroup: kShape[1],
		kernelSize:  kShape[2],
	}

	kInChannels := kShape[0]
	if kInChannels != p.inChannels {
		return convTranspose1DParams{}, nil, nil, fmt.Errorf("operator: convtranspose1d kernel in_channels mismatch %d vs %d", kInChannels, p.inChannels)
	}

	if p.inChannels%groups != 0 {
		return convTranspose1DParams{}, nil, nil, fmt.Errorf("operator: convtranspose1d in_channels %d must be divisible by groups %d", p.inChannels, groups)
	}

	p.outChannels = p.outPerGroup * groups
	p.inPerGroup = p.inChannels / groups

	if bias != nil {
		bShape := bias.Shape()
		if len(bShape) != 1 || bShape[0] != p.outChannels {
			return convTranspose1DParams{}, nil, nil, fmt.Errorf("operator: convtranspose1d bias shape %v does not match out_channels %d", bShape, p.outChannels)
		}
	}

	p.outLength = (p.inLength-1)*stride - 2*padding + dilation*(p.kernelSize-1) + outputPadding + 1

	if rightTrim < 0 {
		return convTranspose1DParams{}, nil, nil, fmt.Errorf("operator: convtranspose1d rightTrim must be >= 0, got %d", rightTrim)
	}

	p.outLength -= rightTrim
	if p.outLength <= 0 {
		return convTranspose1DParams{}, nil, nil, fmt.Errorf("operator: convtranspose1d produced non-positive output length %d", p.outLength)
	}

	out, err := tensor.Zeros([]int64{p.batch, p.outChannels, p.outLength})
	if err != nil {
		return convTranspose1DParams{}, nil, nil, err
	}

	var biasData []float32
	if bias != nil {
		biasData = bias.RawData()
	}

	return p, out, biasData, nil
}

func convTranspose1DGroups1F32(
	inputData, kernelData, biasData, kernelT []float32,
	batch, inCh, inLen, outCh, kSize, outLen,
	stride, padding, dilation int64,
	outData []float32,
) {
	inChI := int(inCh)
	inLenI := int(inLen)
	outChI := int(outCh)
	outLenI := int(outLen)
	kSizeI := int(kSize)

	if kernelT == nil {
		kernelT = make([]float32, kSizeI*outChI*inChI)
		for ic := range inChI {
			for oc := range outChI {
				for kx := range kSizeI {
					kernelT[(kx*outChI+oc)*inChI+ic] = kernelData[(ic*outChI+oc)*kSizeI+kx]
				}
			}
		}
	}

	inputT := make([]float32, inLenI*inChI)

	for b := range batch {
		bI := int(b)

		if b > 0 {
			for i := range inputT {
				inputT[i] = 0
			}
		}

		for ic := range inChI {
			base := (bI*inChI + ic) * inLenI

			src := inputData[base : base+inLenI]
			for ix, v := range src {
				inputT[ix*inChI+ic] = v
			}
		}

		outBase := bI * outChI * outLenI
		outBatch := outData[outBase : outBase+outChI*outLenI]

		convTransposeScatterGEMMF32(kernelT, inputT, outBatch, inChI, inLenI, outChI, kSizeI, outLenI,
			int(stride), int(padding), int(dilation), 0, outChI)

		if biasData == nil {
			continue
		}

		for oc := range outChI {
			bv := biasData[oc]
			outRow := outBatch[oc*outLenI : (oc+1)*outLenI]
			for i := range outRow {
				outRow[i] += bv
			}
		}
	}
}

func convTransposeScatterGEMMF32(
	kernelT, inputT, outBatch []float32,
	inCh, inLen, outCh, kSize, outLen, stride, padding, dilation, ocLo, ocHi int,
) {
	m := ocHi - ocLo
	if m <= 0 {
		return
	}

	tileIx := min(inLen, max(1, convTileFloats/m))
	if tileIx >= 4 {
		tileIx &^= 3
	}

	prod := make([]float32, m*tileIx)

	for kx := range kSize {
		shift := kx*dilation - padding
		ixLo, ixHi := convTransposeInRange(shift, stride, inLen, outLen)
		kRows := kernelT[(kx*outCh+ocLo)*inCh : (kx*outCh+ocHi)*inCh]

		for ix0 := ixLo; ix0 < ixHi; ix0 += tileIx {
			n := min(tileIx, ixHi-ix0)
			inRows := inputT[ix0*inCh : (ix0+n)*inCh]

			rStep, cStep := n, 1
			if n < 4 && m >= 4 {
				rStep, cStep = 1, m
				tensor.MatMulTransB(prod, m, inRows, kRows, n, m, inCh)
			} else {
				tensor.MatMulTransB(prod, n, kRows, inRows, m, n, inCh)
			}

			for r := range m {
				outRow := outBatch[(ocLo+r)*outLen : (ocLo+r+1)*outLen]
				pos := ix0*stride + shift

				for c := range n {
					outRow[pos] += prod[r*rStep+c*cStep]
					pos += stride
				}
			}
		}
	}
}

func convTransposeInRange(shift, stride, inLen, outLen int) (int, int) {
	ixLo := 0
	if shift < 0 {
		ixLo = (-shift + stride - 1) / stride
	}

	last := outLen - 1 - shift
	if last < 0 {
		return 0, 0
	}

	return ixLo, min(inLen, last/stride+1)
}

func convTranspose1DFastDepthwiseF32(
	inputData, kernelData, biasData []float32,
	batch, inCh, inLen, outPerGroup, kSize, outLen,
	stride, padding, dilation int64,
	outData []float32,
) {
	outChI := int(inCh * outPerGroup)
	inLenI := int(inLen)
	outLenI := int(outLen)
	kSizeI := int(kSize)

	for b := range batch {
		for g := range inCh {
			ocBase := int(g * outPerGroup)

			inBase := int(b*inCh+g) * inLenI
			for ix := range inLen {
				inVal := inputData[inBase+int(ix)]
				if inVal == 0 {
					continue
				}

				for ocg := range outPerGroup {
					oc := int(g*outPerGroup + ocg)
					kBase := oc * kSizeI
					outSlice := outData[int(b)*outChI*outLenI+(ocBase+int(ocg))*outLenI:]

					for kx := range kSizeI {
						outPos := int64(ix)*stride - padding + int64(kx)*dilation
						if outPos >= 0 && outPos < outLen {
							outSlice[outPos] += inVal * kernelData[kBase+kx]
						}
					}
				}
			}
		}
		if biasData != nil {
			for oc := range outChI {
				outSlice := outData[int(b)*outChI*outLenI+oc*outLenI : int(b)*outChI*outLenI+(oc+1)*outLenI]

				bv := biasData[oc]
				for i := range outSlice {
					outSlice[i] += bv
				}
			}
		}
	}
}

func convTranspose1DGroupedF32(
	inputData, kernelData, outData []float32,
	batch, inChannels, inLength, outChannels, kernelSize, outLength, inPerGroup, outPerGroup, stride, padding, dilation int64,
) {
	for b := range batch {
		for ic := range inChannels {
			g := ic / inPerGroup
			ocBase := g * outPerGroup

			for ix := range inLength {
				inVal := inputData[((b*inChannels+ic)*inLength)+ix]

				for ocg := range outPerGroup {
					oc := ocBase + ocg

					for kx := range kernelSize {
						outPos := ix*stride - padding + kx*dilation
						if outPos < 0 || outPos >= outLength {
							continue
						}

						kernelIdx := ((ic*outPerGroup + ocg) * kernelSize) + kx
						outIdx := ((b*outChannels + oc) * outLength) + outPos
						outData[outIdx] += inVal * kernelData[kernelIdx]
					}
				}
			}
		}
	}
}

func addConvTransposeBias(outData, biasData []float32, batch, outChannels, outLength int64) {
	if biasData == nil {
		return
	}

	for b := range batch {
		for oc := range outChannels {
			base := ((b*outChannels + oc) * outLength)
			for ox := range outLength {
				outData[base+ox] += biasData[oc]
			}
		}
	}
}

// convTranspose1DQuantizedGroups1 is the direct scatter-accumulate path for
// quantized ConvTranspose1D kernels.
func convTranspose1DQuantizedGroups1(
	inputData []float32, kernel *tensor.Tensor, kernelDType WeightDType, kernelScale float32,
	biasData []float32,
	batch, inCh, inLen, outCh, kSize, outLen,
	stride, padding, dilation int64,
	outData []float32,
) {
	inChI := int(inCh)
	inLenI := int(inLen)
	outChI := int(outCh)
	outLenI := int(outLen)
	kSizeI := int(kSize)

	kernelData := kernel.RawData()

	for b := range batch {
		inBase := int(b) * inChI * inLenI
		outBase := int(b) * outChI * outLenI

		for ic := range inChI {
			for ix := range inLenI {
				xVal := inputData[inBase+ic*inLenI+ix]

				for oc := range outChI {
					for kx := range kSizeI {
						outPos := int64(ix)*stride - padding + int64(kx)*dilation
						if outPos < 0 || outPos >= int64(outLenI) {
							continue
						}

						kernelIdx := (ic*outChI + oc) * kSizeI + kx
						var wVal float32
						switch kernelDType {
						case WeightINT8:
							wVal = float32(int8(kernelData[kernelIdx])) * kernelScale
						case WeightINT4:
							ab := int8(kernelData[kernelIdx/2])
							var nib byte
							if kx%2 == 0 {
								nib = byte(ab >> 4)
							} else {
								nib = byte(ab & 0x0f)
							}
							wVal = float32(int(nib)-8) * kernelScale
						}
						outIdx := outBase + oc*outLenI + int(outPos)
						outData[outIdx] += xVal * wVal
					}
				}
			}
		}
	}

	if biasData != nil {
		for bI := range batch {
			bOutBase := int(bI) * outChI * outLenI
			for oc := range outChI {
				base := bOutBase + oc*outLenI
				bv := biasData[oc]
				for ox := range outLenI {
					outData[base+ox] += bv
				}
			}
		}
	}
}

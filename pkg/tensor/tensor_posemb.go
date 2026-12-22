package tensor

import (
	"errors"
	"fmt"
	"math"
)

// ---------- SinusoidalPosEmbed ----------
// SinusoidalPosEmbed creates 1D sinusoidal position embeddings:
//
//	PE[pos, 2i]   = sin(pos / 10000^(2i/d))
//	PE[pos, 2i+1] = cos(pos / 10000^(2i/d))
//
// Output shape: [len(positions), dim]. dim must be even.
func SinusoidalPosEmbed(positions []int, dim int) ([][]float32, error) {
	if dim <= 0 || dim%2 != 0 {
		return nil, fmt.Errorf("tensor: sinusoidal pos embed dim must be positive even, got %d", dim)
	}

	out := make([][]float32, len(positions))
	halfDim := dim / 2
	for i, p := range positions {
		row := make([]float32, dim)
		for j := 0; j < halfDim; j++ {
			angle := float64(p) / math.Pow(10000.0, float64(2*j)/float64(dim))
			row[2*j] = float32(math.Sin(angle))
			row[2*j+1] = float32(math.Cos(angle))
		}
		out[i] = row
	}
	return out, nil
}

// SinusoidalPosEmbedTensor creates 1D sinusoidal position embeddings as a Tensor.
// Output shape: [len(positions), dim].
func SinusoidalPosEmbedTensor(positions []int, dim int) (*Tensor, error) {
	emb, err := SinusoidalPosEmbed(positions, dim)
	if err != nil {
		return nil, err
	}
	flat := make([]float32, len(positions)*dim)
	for i, row := range emb {
		copy(flat[i*dim:], row)
	}
	return NewOwned(flat, []int64{int64(len(positions)), int64(dim)}), nil
}

// ---------- FourierFeatures ----------
// FourierFeatures creates random Fourier feature embeddings:
//
//	FF[x] = cos(2*pi * W @ x + b)
//
// where W is [dim, inputDim] random Gaussian, b is [dim] uniform [0, 2pi].
// Output shape: [..., dim].
func FourierFeatures(x *Tensor, weight, bias *Tensor) (*Tensor, error) {
	if x == nil {
		return nil, errors.New("tensor: fourier features requires non-nil x")
	}
	if weight == nil {
		return nil, errors.New("tensor: fourier features requires non-nil weight")
	}
	if bias == nil {
		return nil, errors.New("tensor: fourier features requires non-nil bias")
	}
	if weight.Rank() != 2 {
		return nil, fmt.Errorf("tensor: fourier features weight requires rank 2, got rank %d", weight.Rank())
	}

	inputDim := int(x.shape[x.Rank()-1])
	Wdim := int(weight.shape[0])
	WinputDim := int(weight.shape[1])
	if WinputDim != inputDim {
		return nil, fmt.Errorf("tensor: fourier features weight input dim %d != x last dim %d", WinputDim, inputDim)
	}
	if int(bias.shape[0]) != Wdim {
		return nil, fmt.Errorf("tensor: fourier features bias dim %d != weight rows %d", bias.shape[0], Wdim)
	}

	nonChan := int64(1)
	for i := 0; i < x.Rank()-1; i++ {
		nonChan *= x.shape[i]
	}

	out := make([]float32, int(nonChan)*Wdim)
	xData := x.RawData()
	wData := weight.RawData()
	bData := bias.RawData()
	twoPi := 2.0 * math.Pi

	for nc := int64(0); nc < nonChan; nc++ {
		base := nc * int64(inputDim)
		outBase := nc * int64(Wdim)
		for d := 0; d < Wdim; d++ {
			var acc float64
			for i := 0; i < inputDim; i++ {
				acc += float64(xData[base+int64(i)]) * float64(wData[d*WinputDim+i])
			}
			acc += float64(bData[d])
			out[outBase+int64(d)] = float32(math.Cos(twoPi * acc))
		}
	}

	outShape := make([]int64, x.Rank())
	copy(outShape, x.shape)
	outShape[x.Rank()-1] = int64(Wdim)
	return NewOwned(out, outShape), nil
}

// ---------- RoPE1D (helper) ----------
// applyRoPE1D applies 1D rotary position embedding to pairs of dimensions.
// x is [..., dim] where dim is even. positions is [...] with same leading
// shape as x minus last dim. theta is the base frequency.
func applyRoPE1D(x *Tensor, positions []float32, theta float32) (*Tensor, error) {
	if x == nil {
		return nil, errors.New("tensor: rope requires non-nil x")
	}
	if x.Rank() < 1 {
		return nil, errors.New("tensor: rope requires rank >= 1")
	}

	dim := int(x.shape[x.Rank()-1])
	if dim%2 != 0 {
		return nil, fmt.Errorf("tensor: rope dim must be even, got %d", dim)
	}

	nonChan := int64(1)
	for i := 0; i < x.Rank()-1; i++ {
		nonChan *= x.shape[i]
	}

	out := make([]float32, len(x.RawData()))
	xData := x.RawData()
	halfDim := dim / 2

	for nc := int64(0); nc < nonChan; nc++ {
		base := nc * int64(dim)
		pos := positions[nc]
		for i := 0; i < halfDim; i++ {
			angle := float64(pos) / math.Pow(float64(theta), float64(2*i)/float64(dim))
			sinA := float32(math.Sin(angle))
			cosA := float32(math.Cos(angle))
			x0 := xData[base+int64(i)]
			x1 := xData[base+int64(halfDim+i)]
			out[base+int64(i)] = x0*cosA - x1*sinA
			out[base+int64(halfDim+i)] = x0*sinA + x1*cosA
		}
	}

	outShape := make([]int64, x.Rank())
	copy(outShape, x.shape)
	return NewOwned(out, outShape), nil
}

// ---------- RoPE 2D Axial ----------
// RoPE2DAxial applies separate 1D RoPE to height and width dimensions.
// x is [N, H, W, C] where C is even. hPos and wPos are [N, H, W] position
// indices for each spatial location. theta is the base frequency.
func RoPE2DAxial(x *Tensor, hPos, wPos []float32, theta float32) (*Tensor, error) {
	if x == nil {
		return nil, errors.New("tensor: rope2d axial requires non-nil x")
	}
	if x.Rank() != 4 {
		return nil, fmt.Errorf("tensor: rope2d axial requires rank 4 NHWC, got rank %d", x.Rank())
	}

	N := int(x.shape[0])
	H := int(x.shape[1])
	W := int(x.shape[2])
	C := int(x.shape[3])

	if C%2 != 0 {
		return nil, fmt.Errorf("tensor: rope2d axial channels must be even, got %d", C)
	}
	halfC := C / 2

	if len(hPos) != N*H*W || len(wPos) != N*H*W {
		return nil, fmt.Errorf("tensor: rope2d axial positions must have length N*H*W=%d", N*H*W)
	}

	out := make([]float32, len(x.RawData()))
	xData := x.RawData()

	for n := 0; n < N; n++ {
		for h := 0; h < H; h++ {
			for w := 0; w < W; w++ {
				posIdx := (n*H+h)*W + w
				ph := hPos[posIdx]
				pw := wPos[posIdx]
				base := ((n*H+h)*W + w) * C

				// Apply RoPE to first half of channels using h position
				for i := 0; i < halfC/2; i++ {
					angleH := float64(ph) / math.Pow(float64(theta), float64(2*i)/float64(halfC))
					sinA := float32(math.Sin(angleH))
					cosA := float32(math.Cos(angleH))
					x0 := xData[base+i]
					x1 := xData[base+halfC/2+i]
					out[base+i] = x0*cosA - x1*sinA
					out[base+halfC/2+i] = x0*sinA + x1*cosA
				}

				// Apply RoPE to second half of channels using w position
				for i := 0; i < halfC/2; i++ {
					angleW := float64(pw) / math.Pow(float64(theta), float64(2*i)/float64(halfC))
					sinA := float32(math.Sin(angleW))
					cosA := float32(math.Cos(angleW))
					idx0 := base + halfC + i
					idx1 := base + halfC + halfC/2 + i
					x0 := xData[idx0]
					x1 := xData[idx1]
					out[idx0] = x0*cosA - x1*sinA
					out[idx1] = x0*sinA + x1*cosA
				}
			}
		}
	}

	outShape := make([]int64, x.Rank())
	copy(outShape, x.shape)
	return NewOwned(out, outShape), nil
}

// ---------- RoPE 3D ----------
// RoPE3D applies 1D RoPE to each of three dimensions (depth, height, width).
// x is [N, D, H, W, C] where C is even and divisible by 3.
// dPos, hPos, wPos are [N, D, H, W] position indices. theta is base freq.
func RoPE3D(x *Tensor, dPos, hPos, wPos []float32, theta float32) (*Tensor, error) {
	if x == nil {
		return nil, errors.New("tensor: rope3d requires non-nil x")
	}
	if x.Rank() != 5 {
		return nil, fmt.Errorf("tensor: rope3d requires rank 5 NDHWC, got rank %d", x.Rank())
	}

	N := int(x.shape[0])
	D := int(x.shape[1])
	H := int(x.shape[2])
	W := int(x.shape[3])
	C := int(x.shape[4])

	if C%6 != 0 {
		return nil, fmt.Errorf("tensor: rope3d channels must be divisible by 6, got %d", C)
	}
	thirdC := C / 3

	total := N * D * H * W
	if len(dPos) != total || len(hPos) != total || len(wPos) != total {
		return nil, fmt.Errorf("tensor: rope3d positions must have length N*D*H*W=%d", total)
	}

	out := make([]float32, len(x.RawData()))
	xData := x.RawData()

	for n := 0; n < N; n++ {
		for d := 0; d < D; d++ {
			for h := 0; h < H; h++ {
				for w := 0; w < W; w++ {
					posIdx := ((n*D+d)*H+h)*W + w
					pd := dPos[posIdx]
					ph := hPos[posIdx]
					pw := wPos[posIdx]
					base := ((n*D+d)*H+h)*W*C + w*C

					third := thirdC / 2
					// D dimension RoPE (first third)
					for i := 0; i < third; i++ {
						angle := float64(pd) / math.Pow(float64(theta), float64(2*i)/float64(thirdC))
						sinA := float32(math.Sin(angle))
						cosA := float32(math.Cos(angle))
						x0 := xData[base+i]
						x1 := xData[base+third+i]
						out[base+i] = x0*cosA - x1*sinA
						out[base+third+i] = x0*sinA + x1*cosA
					}
					// H dimension RoPE (second third)
					for i := 0; i < third; i++ {
						angle := float64(ph) / math.Pow(float64(theta), float64(2*i)/float64(thirdC))
						sinA := float32(math.Sin(angle))
						cosA := float32(math.Cos(angle))
						idx0 := base + thirdC + i
						idx1 := base + thirdC + third + i
						x0 := xData[idx0]
						x1 := xData[idx1]
						out[idx0] = x0*cosA - x1*sinA
						out[idx1] = x0*sinA + x1*cosA
					}
					// W dimension RoPE (third third)
					for i := 0; i < third; i++ {
						angle := float64(pw) / math.Pow(float64(theta), float64(2*i)/float64(thirdC))
						sinA := float32(math.Sin(angle))
						cosA := float32(math.Cos(angle))
						idx0 := base + 2*thirdC + i
						idx1 := base + 2*thirdC + third + i
						x0 := xData[idx0]
						x1 := xData[idx1]
						out[idx0] = x0*cosA - x1*sinA
						out[idx1] = x0*sinA + x1*cosA
					}
				}
			}
		}
	}

	outShape := make([]int64, x.Rank())
	copy(outShape, x.shape)
	return NewOwned(out, outShape), nil
}

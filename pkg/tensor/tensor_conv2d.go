package tensor

import (
	"errors"
	"fmt"
)

// Conv2D_NHWC computes a 2D convolution in NHWC layout:
//
//	out[n, y, x, co] = sum_{ky, kx, ci} pad(n, y*stride+ky, x*stride+kx, ci) * weight[ky, kx, ci, co] + bias[co]
//
// Input x is [N, H, W, C_in], weight is [KH, KW, C_in, C_out], bias is [C_out].
// Output is [N, H_out, W_out, C_out] where H_out = (H + 2*pad - KH)/stride + 1.
//
// Uses im2col to lower the convolution into a GEMM over existing
// MatMulTransB/AVX2/NEON kernels.
//
// Support: 3x3 and 1x1 kernels, stride 1 and 2, pad 0 or 1.
func Conv2D_NHWC(x, weight, bias *Tensor, stride, pad int) (*Tensor, error) {
	if x == nil || weight == nil {
		return nil, errors.New("tensor: conv2d requires non-nil x and weight")
	}
	if x.Rank() != 4 {
		return nil, fmt.Errorf("tensor: conv2d requires rank 4 input (NHWC), got rank %d", x.Rank())
	}
	if weight.Rank() != 4 {
		return nil, fmt.Errorf("tensor: conv2d requires rank 4 weight (KH,KW,Cin,Cout), got rank %d", weight.Rank())
	}

	N := int(x.shape[0])
	H := int(x.shape[1])
	W := int(x.shape[2])
	Cin := int(x.shape[3])

	KH := int(weight.shape[0])
	KW := int(weight.shape[1])
	Wcin := int(weight.shape[2])
	Cout := int(weight.shape[3])

	if Wcin != Cin {
		return nil, fmt.Errorf("tensor: conv2d weight cin %d != input cin %d", Wcin, Cin)
	}
	if KH != KW {
		return nil, fmt.Errorf("tensor: conv2d requires square kernel, got %dx%d", KH, KW)
	}
	if KH != 3 && KH != 1 {
		return nil, fmt.Errorf("tensor: conv2d supports kernel 3x3 or 1x1, got %dx%d", KH, KW)
	}
	if stride != 1 && stride != 2 {
		return nil, fmt.Errorf("tensor: conv2d supports stride 1 or 2, got %d", stride)
	}
	if pad != 0 && pad != 1 {
		return nil, fmt.Errorf("tensor: conv2d supports pad 0 or 1, got %d", pad)
	}

	Hout := (H + 2*pad - KH)/stride + 1
	Wout := (W + 2*pad - KW)/stride + 1

	if Hout <= 0 || Wout <= 0 {
		return nil, fmt.Errorf("tensor: conv2d output dims too small: Hout=%d Wout=%d", Hout, Wout)
	}

	// Build im2col matrix: [N*Hout*Wout, KH*KW*Cin]
	colRows := N * Hout * Wout
	colCols := KH * KW * Cin
	col := make([]float32, colRows*colCols)

	colIdx := 0
	for n := 0; n < N; n++ {
		for oy := 0; oy < Hout; oy++ {
			for ox := 0; ox < Wout; ox++ {
				for ky := 0; ky < KH; ky++ {
					for kx := 0; kx < KW; kx++ {
						iy := oy*stride + ky - pad
						ix := ox*stride + kx - pad
						if iy >= 0 && iy < H && ix >= 0 && ix < W {
							base := ((n*H+iy)*W+ix)*Cin
							for ci := 0; ci < Cin; ci++ {
								col[colIdx] = x.data[base+ci]
								colIdx++
							}
						} else {
							for ci := 0; ci < Cin; ci++ {
								col[colIdx] = 0
								colIdx++
							}
						}
					}
				}
			}
		}
	}

	// Reshape weight to [KH*KW*Cin, Cout]
	wFlat := make([]float32, colCols*Cout)
	for ky := 0; ky < KH; ky++ {
		for kx := 0; kx < KW; kx++ {
			for ci := 0; ci < Cin; ci++ {
				for co := 0; co < Cout; co++ {
					wIdx := ((ky*KW+kx)*Cin+ci)*Cout + co
					cIdx := ((ky*KW+kx)*Cin+ci)*Cout + co
					wFlat[cIdx] = weight.data[wIdx]
				}
			}
		}
	}

	// col [colRows, colCols] * wFlat [colCols, Cout] -> out [colRows, Cout]
	// Use MatMulTransB: c[i,j] = dot(a[i,:], b[j,:]) where a is col (row-major),
	// b is wFlat transposed so that wFlat[j,:] is a row of wFlat...
	// Actually MatMulTransB computes c[i,j] = dot(a_row_i, b_row_j) where b rows
	// are the columns of wFlat. We want c = col * wFlat, which is:
	// c[i,co] = sum_k col[i,k] * wFlat[k,co] = dot(col[i,:], wFlat[:,co])
	// So b row j = wFlat column j = wFlat[j*Cout : (j+1)*Cout] ... no.
	// wFlat is [colCols, Cout] row-major. Column co is wFlat[k*Cout + co] for k in 0..colCols.
	// To use MatMulTransB which does dot(a_row, b_row), we need b rows = wFlat columns.
	// wFlat column co is strided by Cout. That's not contiguous.
	//
	// Simpler: transpose wFlat to [Cout, colCols] so that each row is a column
	// of the original. Then MatMulTransB(col [colRows,colCols], wT [Cout,colCols])
	// gives c[i,co] = dot(col[i,:], wT[co,:]) = dot(col[i,:], wFlat[:,co]).

	wT := make([]float32, Cout*colCols)
	for k := 0; k < colCols; k++ {
		for co := 0; co < Cout; co++ {
			wT[co*colCols+k] = wFlat[k*Cout+co]
		}
	}

	outData := make([]float32, colRows*Cout)
	MatMulTransB(outData, Cout, col, wT, colRows, Cout, colCols)

	// Add bias
	if bias != nil {
		for i := range outData {
			outData[i] += bias.data[i%Cout]
		}
	}

	outShape := []int64{int64(N), int64(Hout), int64(Wout), int64(Cout)}
	return NewOwned(outData, outShape), nil
}

// UpsampleNearest2x duplicates each spatial element 2x2:
//
//	out[n, 2*y, 2*x, c] = out[n, 2*y+1, 2*x, c] = out[n, 2*y, 2*x+1, c] = out[n, 2*y+1, 2*x+1, c] = x[n, y, x, c]
//
// Input [N, H, W, C], output [N, 2H, 2W, C].
func UpsampleNearest2x(x *Tensor) (*Tensor, error) {
	if x == nil {
		return nil, errors.New("tensor: upsample requires non-nil x")
	}
	if x.Rank() != 4 {
		return nil, fmt.Errorf("tensor: upsample requires rank 4 input (NHWC), got rank %d", x.Rank())
	}

	N := int(x.shape[0])
	H := int(x.shape[1])
	W := int(x.shape[2])
	C := int(x.shape[3])

	outH := H * 2
	outW := W * 2
	out := make([]float32, N*outH*outW*C)

	for n := 0; n < N; n++ {
		for y := 0; y < H; y++ {
			for xx := 0; xx < W; xx++ {
				base := ((n*H+y)*W+xx)*C
				outBase := ((n*outH+y*2)*outW+xx*2)*C
				for c := 0; c < C; c++ {
					v := x.data[base+c]
					out[outBase+c] = v
					out[outBase+C+c] = v
					out[outBase+outW*C+c] = v
					out[outBase+outW*C+C+c] = v
				}
			}
		}
	}

	return NewOwned(out, []int64{int64(N), int64(outH), int64(outW), int64(C)}), nil
}

// PixelShuffle2x rearranges [N, H, W, 4C] into [N, 2H, 2W, C] (depth-to-space
// with upscale factor 2). Used at the final output stage of SPAN 2x upscaler.
func PixelShuffle2x(x *Tensor) (*Tensor, error) {
	if x == nil {
		return nil, errors.New("tensor: pixelshuffle requires non-nil x")
	}
	if x.Rank() != 4 {
		return nil, fmt.Errorf("tensor: pixelshuffle requires rank 4 input (NHWC), got rank %d", x.Rank())
	}

	N := int(x.shape[0])
	H := int(x.shape[1])
	W := int(x.shape[2])
	C4 := int(x.shape[3])

	if C4%4 != 0 {
		return nil, fmt.Errorf("tensor: pixelshuffle requires channels divisible by 4, got %d", C4)
	}
	C := C4 / 4

	out := make([]float32, N*H*2*W*2*C)

	for n := 0; n < N; n++ {
		for y := 0; y < H; y++ {
			for xx := 0; xx < W; xx++ {
				base := ((n*H+y)*W+xx)*C4
				for r := 0; r < 2; r++ {
					for s := 0; s < 2; s++ {
						for c := 0; c < C; c++ {
							// channel index: (r*2 + s)*C + c
							srcIdx := base + (r*2+s)*C + c
							dstY := y*2 + r
							dstX := xx*2 + s
							dstIdx := ((n*H*2+dstY)*W*2+dstX)*C + c
							out[dstIdx] = x.data[srcIdx]
						}
					}
				}
			}
		}
	}

	return NewOwned(out, []int64{int64(N), int64(H * 2), int64(W * 2), int64(C)}), nil
}

// DepthwiseConv2D applies a separate KxK filter to each input channel.
// Input x is [N, H, W, C_in], weight is [KH, KW, C_in] (one filter per channel),
// bias is [C_in] or nil. Output is [N, H_out, W_out, C_in] where channels are
// not mixed (groups == C_in).
//
// Support: 3x3 kernel, stride 1, pad 1.
func DepthwiseConv2D(x, weight, bias *Tensor, stride, pad int) (*Tensor, error) {
	if x == nil || weight == nil {
		return nil, errors.New("tensor: depthwise conv2d requires non-nil x and weight")
	}
	if x.Rank() != 4 {
		return nil, fmt.Errorf("tensor: depthwise conv2d requires rank 4 input (NHWC), got rank %d", x.Rank())
	}
	if weight.Rank() != 3 {
		return nil, fmt.Errorf("tensor: depthwise conv2d requires rank 3 weight (KH,KW,Cin), got rank %d", weight.Rank())
	}

	N := int(x.shape[0])
	H := int(x.shape[1])
	W := int(x.shape[2])
	Cin := int(x.shape[3])

	KH := int(weight.shape[0])
	KW := int(weight.shape[1])
	Wcin := int(weight.shape[2])

	if Wcin != Cin {
		return nil, fmt.Errorf("tensor: depthwise conv2d weight cin %d != input cin %d", Wcin, Cin)
	}
	if KH != KW {
		return nil, fmt.Errorf("tensor: depthwise conv2d requires square kernel, got %dx%d", KH, KW)
	}
	if KH != 3 {
		return nil, fmt.Errorf("tensor: depthwise conv2d supports kernel 3x3 only, got %dx%d", KH, KW)
	}
	if stride != 1 {
		return nil, fmt.Errorf("tensor: depthwise conv2d supports stride 1 only, got %d", stride)
	}
	if pad != 1 {
		return nil, fmt.Errorf("tensor: depthwise conv2d supports pad 1 only, got %d", pad)
	}

	Hout := H
	Wout := W

	out := make([]float32, N*Hout*Wout*Cin)

	for n := 0; n < N; n++ {
		for oy := 0; oy < Hout; oy++ {
			for ox := 0; ox < Wout; ox++ {
				for ci := 0; ci < Cin; ci++ {
					var sum float32
					for ky := 0; ky < KH; ky++ {
						for kx := 0; kx < KW; kx++ {
							iy := oy*stride + ky - pad
							ix := ox*stride + kx - pad
							if iy >= 0 && iy < H && ix >= 0 && ix < W {
								xIdx := ((n*H+iy)*W+ix)*Cin + ci
								wIdx := (ky*KW+kx)*Cin + ci
								sum += x.data[xIdx] * weight.data[wIdx]
							}
						}
					}
					if bias != nil {
						sum += bias.data[ci]
					}
					outIdx := ((n*Hout+oy)*Wout+ox)*Cin + ci
					out[outIdx] = sum
				}
			}
		}
	}

	return NewOwned(out, []int64{int64(N), int64(Hout), int64(Wout), int64(Cin)}), nil
}

// ConvTranspose2D performs a transposed convolution (fractionally-strided
// convolution) in NHWC layout.
//
// Input x is [N, H, W, C_in], weight is [KH, KW, C_out, C_in] where each
// output channel has its own filter over input channels, bias is [C_out].
// Output is [N, H_out, W_out, C_out] where
// H_out = (H-1)*stride - 2*pad + KH.
//
// Support: 2x2 kernel, stride 2, pad 0 or 1.
func ConvTranspose2D(x, weight, bias *Tensor, stride, pad int) (*Tensor, error) {
	if x == nil || weight == nil {
		return nil, errors.New("tensor: conv transpose requires non-nil x and weight")
	}
	if x.Rank() != 4 {
		return nil, fmt.Errorf("tensor: conv transpose requires rank 4 input (NHWC), got rank %d", x.Rank())
	}
	if weight.Rank() != 4 {
		return nil, fmt.Errorf("tensor: conv transpose requires rank 4 weight (KH,KW,Cout,Cin), got rank %d", weight.Rank())
	}

	N := int(x.shape[0])
	H := int(x.shape[1])
	W := int(x.shape[2])
	Cin := int(x.shape[3])

	KH := int(weight.shape[0])
	KW := int(weight.shape[1])
	Cout := int(weight.shape[2])
	Wcin := int(weight.shape[3])

	if Wcin != Cin {
		return nil, fmt.Errorf("tensor: conv transpose weight cin %d != input cin %d", Wcin, Cin)
	}
	if KH != KW {
		return nil, fmt.Errorf("tensor: conv transpose requires square kernel, got %dx%d", KH, KW)
	}
	if KH != 2 {
		return nil, fmt.Errorf("tensor: conv transpose supports kernel 2x2 only, got %dx%d", KH, KW)
	}
	if stride != 2 {
		return nil, fmt.Errorf("tensor: conv transpose supports stride 2 only, got %d", stride)
	}
	if pad != 0 && pad != 1 {
		return nil, fmt.Errorf("tensor: conv transpose supports pad 0 or 1, got %d", pad)
	}

	Hout := (H-1)*stride - 2*pad + KH
	Wout := (W-1)*stride - 2*pad + KW

	out := make([]float32, N*Hout*Wout*Cout)

	for n := 0; n < N; n++ {
		for oy := 0; oy < Hout; oy++ {
			for ox := 0; ox < Wout; ox++ {
				for co := 0; co < Cout; co++ {
					var sum float32
					for ky := 0; ky < KH; ky++ {
						for kx := 0; kx < KW; kx++ {
							iy := oy - ky + pad
							ix := ox - kx + pad
							if iy >= 0 && iy < H && ix >= 0 && ix < W {
								for ci := 0; ci < Cin; ci++ {
									xIdx := ((n*H+iy)*W+ix)*Cin + ci
									wIdx := ((ky*KW+kx)*Cout+co)*Cin + ci
									sum += x.data[xIdx] * weight.data[wIdx]
								}
							}
						}
					}
					if bias != nil {
						sum += bias.data[co]
					}
					outIdx := ((n*Hout+oy)*Wout+ox)*Cout + co
					out[outIdx] = sum
				}
			}
		}
	}

	return NewOwned(out, []int64{int64(N), int64(Hout), int64(Wout), int64(Cout)}), nil
}

// AvgPool2D performs average pooling over a KxK window with stride.
// Input x is [N, H, W, C], output is [N, H_out, W_out, C].
//
// Support: kernel K, stride K, pad 0 (no padding).
func AvgPool2D(x *Tensor, k, stride int) (*Tensor, error) {
	if x == nil {
		return nil, errors.New("tensor: avg pool requires non-nil x")
	}
	if x.Rank() != 4 {
		return nil, fmt.Errorf("tensor: avg pool requires rank 4 input (NHWC), got rank %d", x.Rank())
	}

	N := int(x.shape[0])
	H := int(x.shape[1])
	W := int(x.shape[2])
	C := int(x.shape[3])

	if k <= 0 {
		return nil, fmt.Errorf("tensor: avg pool kernel must be > 0, got %d", k)
	}
	if stride <= 0 {
		return nil, fmt.Errorf("tensor: avg pool stride must be > 0, got %d", stride)
	}

	Hout := (H - k)/stride + 1
	Wout := (W - k)/stride + 1

	if Hout <= 0 || Wout <= 0 {
		return nil, fmt.Errorf("tensor: avg pool output dims too small: Hout=%d Wout=%d", Hout, Wout)
	}

	area := float32(k * k)
	out := make([]float32, N*Hout*Wout*C)

	for n := 0; n < N; n++ {
		for oy := 0; oy < Hout; oy++ {
			for ox := 0; ox < Wout; ox++ {
				for c := 0; c < C; c++ {
					var sum float32
					for ky := 0; ky < k; ky++ {
						for kx := 0; kx < k; kx++ {
							iy := oy*stride + ky
							ix := ox*stride + kx
							if iy < H && ix < W {
								sum += x.data[((n*H+iy)*W+ix)*C+c]
							}
						}
					}
					outIdx := ((n*Hout+oy)*Wout+ox)*C + c
					out[outIdx] = sum / area
				}
			}
		}
	}

	return NewOwned(out, []int64{int64(N), int64(Hout), int64(Wout), int64(C)}), nil
}

// MaxPool2D performs max pooling over a KxK window with stride.
// Input x is [N, H, W, C], output is [N, H_out, W_out, C].
//
// Support: kernel K, stride K, pad 0.
func MaxPool2D(x *Tensor, k, stride int) (*Tensor, error) {
	if x == nil {
		return nil, errors.New("tensor: max pool requires non-nil x")
	}
	if x.Rank() != 4 {
		return nil, fmt.Errorf("tensor: max pool requires rank 4 input (NHWC), got rank %d", x.Rank())
	}

	N := int(x.shape[0])
	H := int(x.shape[1])
	W := int(x.shape[2])
	C := int(x.shape[3])

	if k <= 0 {
		return nil, fmt.Errorf("tensor: max pool kernel must be > 0, got %d", k)
	}
	if stride <= 0 {
		return nil, fmt.Errorf("tensor: max pool stride must be > 0, got %d", stride)
	}

	Hout := (H - k)/stride + 1
	Wout := (W - k)/stride + 1

	if Hout <= 0 || Wout <= 0 {
		return nil, fmt.Errorf("tensor: max pool output dims too small: Hout=%d Wout=%d", Hout, Wout)
	}

	out := make([]float32, N*Hout*Wout*C)

	for n := 0; n < N; n++ {
		for oy := 0; oy < Hout; oy++ {
			for ox := 0; ox < Wout; ox++ {
				for c := 0; c < C; c++ {
					var maxV float32
					first := true
					for ky := 0; ky < k; ky++ {
						for kx := 0; kx < k; kx++ {
							iy := oy*stride + ky
							ix := ox*stride + kx
							if iy < H && ix < W {
								v := x.data[((n*H+iy)*W+ix)*C+c]
								if first || v > maxV {
									maxV = v
									first = false
								}
							}
						}
					}
					if first {
						maxV = 0
					}
					outIdx := ((n*Hout+oy)*Wout+ox)*C + c
					out[outIdx] = maxV
				}
			}
		}
	}

	return NewOwned(out, []int64{int64(N), int64(Hout), int64(Wout), int64(C)}), nil
}

// InterpolateBilinear resizes a NHWC image using bilinear interpolation.
// Input x is [N, H, W, C], output is [N, outH, outW, C].
//
// alignCorners=false uses the standard corner-aligned sampling used by
// most deep learning frameworks.
func InterpolateBilinear(x *Tensor, outH, outW int) (*Tensor, error) {
	if x == nil {
		return nil, errors.New("tensor: interpolate bilinear requires non-nil x")
	}
	if x.Rank() != 4 {
		return nil, fmt.Errorf("tensor: interpolate bilinear requires rank 4 input (NHWC), got rank %d", x.Rank())
	}
	if outH <= 0 || outW <= 0 {
		return nil, fmt.Errorf("tensor: interpolate bilinear output dims must be > 0, got %dx%d", outH, outW)
	}

	N := int(x.shape[0])
	H := int(x.shape[1])
	W := int(x.shape[2])
	C := int(x.shape[3])

	if H == outH && W == outW {
		return x.Clone(), nil
	}

	out := make([]float32, N*outH*outW*C)

	for n := 0; n < N; n++ {
		for oy := 0; oy < outH; oy++ {
			for ox := 0; ox < outW; ox++ {
				// Map output pixel to input coordinate
				inY := float64(oy) * float64(H-1) / float64(outH-1)
				inX := float64(ox) * float64(W-1) / float64(outW-1)

				y0 := int(inY)
				x0 := int(inX)
				y1 := minInt(y0+1, H-1)
				x1 := minInt(x0+1, W-1)

				dy := inY - float64(y0)
				dx := inX - float64(x0)

				dxf := float32(dx)
				dyf := float32(dy)

				for c := 0; c < C; c++ {
					v00 := x.data[((n*H+y0)*W+x0)*C+c]
					v01 := x.data[((n*H+y0)*W+x1)*C+c]
					v10 := x.data[((n*H+y1)*W+x0)*C+c]
					v11 := x.data[((n*H+y1)*W+x1)*C+c]

					top := v00*(1-dxf) + v01*dxf
					bottom := v10*(1-dxf) + v11*dxf
					outIdx := ((n*outH+oy)*outW+ox)*C + c
					out[outIdx] = top*(1-dyf) + bottom*dyf
				}
			}
		}
	}

	return NewOwned(out, []int64{int64(N), int64(outH), int64(outW), int64(C)}), nil
}

func minInt(a, b int) int {
	if a < b {
		return a
	}
	return b
}

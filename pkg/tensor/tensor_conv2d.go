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

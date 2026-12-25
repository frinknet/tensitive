package tensor

import (
	"errors"
	"fmt"
	"math"
)

// ---------- Conv3D ----------

// Conv3D computes a 3D convolution in NDHWC layout:
//
//	out[n, d, h, w, co] = sum_{kd, kh, kw, ci} pad[n, d*sd+kd, h*sh+kh, w*sw+kw, ci] * weight[kd, kh, kw, ci, co] + bias[co]
//
// x is [N, D, H, W, Cin], weight is [KD, KH, KW, Cin, Cout], bias is [Cout].
// Output is [N, Dout, Hout, Wout, Cout].
func Conv3D(x, weight, bias *Tensor, sd, sh, sw, pd, ph, pw int) (*Tensor, error) {
	if x == nil || weight == nil {
		return nil, errors.New("tensor: conv3d requires non-nil x and weight")
	}
	if x.Rank() != 5 {
		return nil, fmt.Errorf("tensor: conv3d requires rank 5 input (NDHWC), got rank %d", x.Rank())
	}
	if weight.Rank() != 5 {
		return nil, fmt.Errorf("tensor: conv3d requires rank 5 weight (KD,KH,KW,Cin,Cout), got rank %d", weight.Rank())
	}

	N := int(x.shape[0])
	D := int(x.shape[1])
	H := int(x.shape[2])
	W := int(x.shape[3])
	Cin := int(x.shape[4])

	KD := int(weight.shape[0])
	KH := int(weight.shape[1])
	KW := int(weight.shape[2])
	Wcin := int(weight.shape[3])
	Cout := int(weight.shape[4])

	if Wcin != Cin {
		return nil, fmt.Errorf("tensor: conv3d weight cin %d != input cin %d", Wcin, Cin)
	}
	if sd <= 0 || sh <= 0 || sw <= 0 {
		return nil, fmt.Errorf("tensor: conv3d strides must be positive, got sd=%d sh=%d sw=%d", sd, sh, sw)
	}

	Dout := (D+2*pd-KD)/sd + 1
	Hout := (H+2*ph-KH)/sh + 1
	Wout := (W+2*pw-KW)/sw + 1

	if Dout <= 0 || Hout <= 0 || Wout <= 0 {
		return nil, fmt.Errorf("tensor: conv3d output dims too small: Dout=%d Hout=%d Wout=%d", Dout, Hout, Wout)
	}

	// Build im2col matrix: [N*Dout*Hout*Wout, KD*KH*KW*Cin]
	colRows := N * Dout * Hout * Wout
	colCols := KD * KH * KW * Cin
	col := make([]float32, colRows*colCols)

	colIdx := 0
	for n := 0; n < N; n++ {
		for od := 0; od < Dout; od++ {
			for oh := 0; oh < Hout; oh++ {
				for ow := 0; ow < Wout; ow++ {
					for kd := 0; kd < KD; kd++ {
						id := od*sd + kd - pd
						if id < 0 || id >= D {
							for kh := 0; kh < KH; kh++ {
								for kw := 0; kw < KW; kw++ {
									for ci := 0; ci < Cin; ci++ {
										col[colIdx] = 0
										colIdx++
									}
								}
							}
							continue
						}
						for kh := 0; kh < KH; kh++ {
							ih := oh*sh + kh - ph
							if ih < 0 || ih >= H {
								for kw := 0; kw < KW; kw++ {
									for ci := 0; ci < Cin; ci++ {
										col[colIdx] = 0
										colIdx++
									}
								}
								continue
							}
							for kw := 0; kw < KW; kw++ {
								iw := ow*sw + kw - pw
								if iw < 0 || iw >= W {
									for ci := 0; ci < Cin; ci++ {
										col[colIdx] = 0
										colIdx++
									}
									continue
								}
								base := ((n*D+id)*H+ih)*W + iw
								for ci := 0; ci < Cin; ci++ {
									col[colIdx] = x.data[base+ci]
									colIdx++
								}
							}
						}
					}
				}
			}
		}
	}

	// Reshape weight to [KD*KH*KW*Cin, Cout]
	wFlat := make([]float32, colCols*Cout)
	for kd := 0; kd < KD; kd++ {
		for kh := 0; kh < KH; kh++ {
			for kw := 0; kw < KW; kw++ {
				for ci := 0; ci < Cin; ci++ {
					for co := 0; co < Cout; co++ {
						wIdx := (((kd*KH+kh)*KW+kw)*Cin+ci)*Cout + co
						cIdx := (((kd*KH+kh)*KW+kw)*Cin+ci)*Cout + co
						wFlat[cIdx] = weight.data[wIdx]
					}
				}
			}
		}
	}

	// Transpose wFlat to [Cout, KD*KH*KW*Cin] so each row is a column of wFlat.
	// MatMulTransB(col [colRows, colCols], wT [Cout, colCols]) gives
	// c[i,co] = dot(col[i,:], wT[co,:]) = dot(col[i,:], wFlat[:,co]).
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

	outShape := []int64{int64(N), int64(Dout), int64(Hout), int64(Wout), int64(Cout)}
	return NewOwned(outData, outShape), nil
}

// ---------- CausalConv3D ----------

// CausalConv3D computes a causal 3D convolution along the time (depth) axis:
// padding is applied only before the current time step so output at time t
// only depends on input at time <= t.
// Spatial dimensions use same padding; depth uses causal (left-only) padding.
func CausalConv3D(x, weight, bias *Tensor, sd, sh, sw, pd, ph, pw int) (*Tensor, error) {
	if x == nil || weight == nil {
		return nil, errors.New("tensor: causal conv3d requires non-nil x and weight")
	}
	if x.Rank() != 5 {
		return nil, fmt.Errorf("tensor: causal conv3d requires rank 5 input (NDHWC), got rank %d", x.Rank())
	}
	if weight.Rank() != 5 {
		return nil, fmt.Errorf("tensor: causal conv3d requires rank 5 weight, got rank %d", weight.Rank())
	}

	N := int(x.shape[0])
	D := int(x.shape[1])
	H := int(x.shape[2])
	W := int(x.shape[3])
	Cin := int(x.shape[4])

	KD := int(weight.shape[0])
	KH := int(weight.shape[1])
	KW := int(weight.shape[2])
	Wcin := int(weight.shape[3])
	Cout := int(weight.shape[4])

	if Wcin != Cin {
		return nil, fmt.Errorf("tensor: causal conv3d weight cin %d != input cin %d", Wcin, Cin)
	}
	if sd <= 0 || sh <= 0 || sw <= 0 {
		return nil, fmt.Errorf("tensor: causal conv3d strides must be positive, got sd=%d sh=%d sw=%d", sd, sh, sw)
	}

	// Causal: pad only before (left side) in depth
	Dout := (D+pd-KD)/sd + 1
	Hout := (H+2*ph-KH)/sh + 1
	Wout := (W+2*pw-KW)/sw + 1

	if Dout <= 0 || Hout <= 0 || Wout <= 0 {
		return nil, fmt.Errorf("tensor: causal conv3d output dims too small: Dout=%d Hout=%d Wout=%d", Dout, Hout, Wout)
	}

	out := make([]float32, N*Dout*Hout*Wout*Cout)

	for n := 0; n < N; n++ {
		for od := 0; od < Dout; od++ {
			for oh := 0; oh < Hout; oh++ {
				for ow := 0; ow < Wout; ow++ {
					outBase := (((n*Dout+od)*Hout+oh)*Wout + ow) * Cout
					for co := 0; co < Cout; co++ {
						var acc float32
						for kd := 0; kd < KD; kd++ {
							id := od*sd + kd - pd
							if id < 0 || id >= D {
								continue
							}
							for kh := 0; kh < KH; kh++ {
								ih := oh*sh + kh - ph
								if ih < 0 || ih >= H {
									continue
								}
								for kw := 0; kw < KW; kw++ {
									iw := ow*sw + kw - pw
									if iw < 0 || iw >= W {
										continue
									}
									inBase := ((n*D+id)*H+ih)*W + iw
									wBase := ((kd*KH+kh)*KW+kw)*Cin + co
									for ci := 0; ci < Cin; ci++ {
										acc += x.RawData()[inBase*Cin+ci] * weight.RawData()[wBase+ci*Cout+co]
									}
								}
							}
						}
						out[outBase+co] = acc
					}
				}
			}
		}
	}

	if bias != nil {
		for i := range out {
			out[i] += bias.RawData()[i%Cout]
		}
	}

	return NewOwned(out, []int64{int64(N), int64(Dout), int64(Hout), int64(Wout), int64(Cout)}), nil
}

// ---------- ConvTranspose3D ----------

// ConvTranspose3D computes a 3D transposed convolution (deconvolution) in NDHWC layout.
// x is [N, D, H, W, Cin], weight is [KD, KH, KW, Cout, Cin], bias is [Cout].
// Output is [N, Dout, Hout, Wout, Cout] where Dout = (D-1)*sd - 2*pd + KD, etc.
func ConvTranspose3D(x, weight, bias *Tensor, sd, sh, sw, pd, ph, pw int) (*Tensor, error) {
	if x == nil || weight == nil {
		return nil, errors.New("tensor: conv transpose 3d requires non-nil x and weight")
	}
	if x.Rank() != 5 {
		return nil, fmt.Errorf("tensor: conv transpose 3d requires rank 5 input (NDHWC), got rank %d", x.Rank())
	}
	if weight.Rank() != 5 {
		return nil, fmt.Errorf("tensor: conv transpose 3d requires rank 5 weight (KD,KH,KW,Cout,Cin), got rank %d", weight.Rank())
	}

	N := int(x.shape[0])
	D := int(x.shape[1])
	H := int(x.shape[2])
	W := int(x.shape[3])
	Cin := int(x.shape[4])

	KD := int(weight.shape[0])
	KH := int(weight.shape[1])
	KW := int(weight.shape[2])
	CwOut := int(weight.shape[3])
	CwIn := int(weight.shape[4])

	if CwIn != Cin {
		return nil, fmt.Errorf("tensor: conv transpose 3d weight cin %d != input cin %d", CwIn, Cin)
	}

	Dout := (D-1)*sd - 2*pd + KD
	Hout := (H-1)*sh - 2*ph + KH
	Wout := (W-1)*sw - 2*pw + KW
	Cout := CwOut

	if Dout <= 0 || Hout <= 0 || Wout <= 0 {
		return nil, fmt.Errorf("tensor: conv transpose 3d output dims too small: Dout=%d Hout=%d Wout=%d", Dout, Hout, Wout)
	}

	out := make([]float32, N*Dout*Hout*Wout*Cout)

	for n := 0; n < N; n++ {
		for d := 0; d < D; d++ {
			for h := 0; h < H; h++ {
				for w := 0; w < W; w++ {
					inBase := ((n*D+d)*H+h)*W + w
					for kd := 0; kd < KD; kd++ {
						od := d*sd + kd - pd
						if od < 0 || od >= Dout {
							continue
						}
						for kh := 0; kh < KH; kh++ {
							oh := h*sh + kh - ph
							if oh < 0 || oh >= Hout {
								continue
							}
							for kw := 0; kw < KW; kw++ {
								ow := w*sw + kw - pw
								if ow < 0 || ow >= Wout {
									continue
								}
								wBase := ((kd*KH+kh)*KW + kw) * Cout
								for co := 0; co < Cout; co++ {
									for ci := 0; ci < Cin; ci++ {
										outIdx := (((n*Dout+od)*Hout+oh)*Wout+ow)*Cout + co
										wIdx := wBase + co*CwIn + ci
										out[outIdx] += x.RawData()[inBase*Cin+ci] * weight.RawData()[wIdx]
									}
								}
							}
						}
					}
				}
			}
		}
	}

	if bias != nil {
		for i := range out {
			out[i] += bias.RawData()[i%Cout]
		}
	}

	return NewOwned(out, []int64{int64(N), int64(Dout), int64(Hout), int64(Wout), int64(Cout)}), nil
}

// ---------- DeformableConv2D ----------

// DeformableConv2D computes a deformable 2D convolution in NHWC layout.
// x is [N, H, W, Cin], offset is [N, Hout, Wout, 2*KH*KW] with (dy, dx)
// offsets per kernel position, weight is [KH, KW, Cin, Cout], bias is [Cout].
// Output is [N, Hout, Wout, Cout].
//
// Uses bilinear sampling at offset locations. Offset coordinates are in the
// input's coordinate space.
func DeformableConv2D(x, offset, weight, bias *Tensor, kh, kw, sh, sw, ph, pw int) (*Tensor, error) {
	if x == nil || offset == nil || weight == nil {
		return nil, errors.New("tensor: deformable conv2d requires non-nil x, offset, and weight")
	}
	if x.Rank() != 4 {
		return nil, fmt.Errorf("tensor: deformable conv2d requires rank 4 NHWC input, got rank %d", x.Rank())
	}
	if offset.Rank() != 4 {
		return nil, fmt.Errorf("tensor: deformable conv2d requires rank 4 NHWC offset, got rank %d", offset.Rank())
	}
	if weight.Rank() != 4 {
		return nil, fmt.Errorf("tensor: deformable conv2d requires rank 4 weight (KH,KW,Cin,Cout), got rank %d", weight.Rank())
	}

	N := int(x.shape[0])
	H := int(x.shape[1])
	W := int(x.shape[2])
	Cin := int(x.shape[3])

	Wcin := int(weight.shape[2])
	Cout := int(weight.shape[3])

	if Wcin != Cin {
		return nil, fmt.Errorf("tensor: deformable conv2d weight cin %d != input cin %d", Wcin, Cin)
	}
	if sh <= 0 || sw <= 0 {
		return nil, fmt.Errorf("tensor: deformable conv2d strides must be positive, got sh=%d sw=%d", sh, sw)
	}

	Hout := (H+2*ph-kh)/sh + 1
	Wout := (W+2*pw-kw)/sw + 1

	if Hout <= 0 || Wout <= 0 {
		return nil, fmt.Errorf("tensor: deformable conv2d output dims too small: Hout=%d Wout=%d", Hout, Wout)
	}

	expectedOffsetChan := 2 * kh * kw
	if int(offset.shape[3]) != expectedOffsetChan {
		return nil, fmt.Errorf("tensor: deformable conv2d offset channels %d != 2*KH*KW=%d", offset.shape[3], expectedOffsetChan)
	}
	if offset.shape[0] != int64(N) || offset.shape[1] != int64(Hout) || offset.shape[2] != int64(Wout) {
		return nil, fmt.Errorf("tensor: deformable conv2d offset shape [N,Hout,Wout,C] mismatch: got %v, want N=%d Hout=%d Wout=%d", offset.shape, N, Hout, Wout)
	}

	out := make([]float32, N*Hout*Wout*Cout)
	imgData := x.RawData()
	offData := offset.RawData()
	wData := weight.RawData()

	for n := 0; n < N; n++ {
		for oh := 0; oh < Hout; oh++ {
			for ow := 0; ow < Wout; ow++ {
				outBase := (((n*Hout+oh)*Wout + ow) * Cout)
				for kk := 0; kk < kh*kw; kk++ {
					kkh := kk / kw
					kkw := kk % kw
					// Offset for this kernel position: (dy, dx)
					offBase := ((n*Hout+oh)*Wout+ow)*expectedOffsetChan + kk*2
					dy := offData[offBase+0]
					dx := offData[offBase+1]

					// Sample location in input
					sy := float32(oh*sh+kkh-ph) + dy
					sx := float32(ow*sw+kkw-pw) + dx

					// Bilinear sample
					y0 := int(math.Floor(float64(sy)))
					x0 := int(math.Floor(float64(sx)))
					y1 := y0 + 1
					x1 := x0 + 1
					if y1 >= H {
						y1 = H - 1
					}
					if x1 >= W {
						x1 = W - 1
					}
					ty := float32(float64(sy) - float64(y0))
					tx := float32(float64(sx) - float64(x0))

					for ci := 0; ci < Cin; ci++ {
						base00 := n*H*W*Cin + y0*W*Cin + x0*Cin
						base01 := n*H*W*Cin + y0*W*Cin + x1*Cin
						base10 := n*H*W*Cin + y1*W*Cin + x0*Cin
						base11 := n*H*W*Cin + y1*W*Cin + x1*Cin
						v00 := imgData[base00+ci]
						v01 := imgData[base01+ci]
						v10 := imgData[base10+ci]
						v11 := imgData[base11+ci]
						sampled := (1-ty)*(1-tx)*v00 + (1-ty)*tx*v01 + ty*(1-tx)*v10 + ty*tx*v11

						wBase := (kkh*kw+kkw)*Cin + ci
						for co := 0; co < Cout; co++ {
							out[outBase+co] += sampled * wData[wBase+co*Cin]
						}
					}
				}
			}
		}
	}

	if bias != nil {
		for i := range out {
			out[i] += bias.RawData()[i%Cout]
		}
	}

	return NewOwned(out, []int64{int64(N), int64(Hout), int64(Wout), int64(Cout)}), nil
}

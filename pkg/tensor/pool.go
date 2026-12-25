package tensor

import (
	"errors"
	"fmt"
	"math"
)

func MaxPool1D(x *Tensor, k, stride, pad int) (*Tensor, error) {
	if x == nil || x.Rank() != 3 {
		return nil, errors.New("tensor: max pool1d requires rank 3 input [N,T,C]")
	}
	N, T, C := int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
	if k <= 0 || stride <= 0 || pad != 0 && pad != 1 {
		return nil, fmt.Errorf("tensor: max pool1d invalid params")
	}
	Tout := (T+2*pad-k)/stride + 1
	if Tout <= 0 {
		return nil, fmt.Errorf("tensor: max pool1d output too small")
	}
	out := make([]float32, N*Tout*C)
	for n := 0; n < N; n++ {
		for t := 0; t < Tout; t++ {
			for c := 0; c < C; c++ {
				var maxV float32
				first := true
				for ki := 0; ki < k; ki++ {
					ti := t*stride + ki - pad
					if ti >= 0 && ti < T {
						v := x.data[(n*T+ti)*C+c]
						if first || v > maxV {
							maxV = v
							first = false
						}
					}
				}
				if first {
					maxV = 0
				}
				out[(n*Tout+t)*C+c] = maxV
			}
		}
	}
	return NewOwned(out, []int64{int64(N), int64(Tout), int64(C)}), nil
}

func AvgPool1D(x *Tensor, k, stride, pad int) (*Tensor, error) {
	if x == nil || x.Rank() != 3 {
		return nil, errors.New("tensor: avg pool1d requires rank 3 input [N,T,C]")
	}
	N := int(x.shape[0])
	T := int(x.shape[1])
	C := int(x.shape[2])
	if k <= 0 || stride <= 0 || pad != 0 && pad != 1 {
		return nil, fmt.Errorf("tensor: avg pool1d invalid params")
	}
	Tout := (T+2*pad-k)/stride + 1
	if Tout <= 0 {
		return nil, fmt.Errorf("tensor: avg pool1d output too small")
	}
	out := make([]float32, N*Tout*C)
	for n := 0; n < N; n++ {
		for t := 0; t < Tout; t++ {
			for c := 0; c < C; c++ {
				var sum float32
				var count int
				for ki := 0; ki < k; ki++ {
					ti := t*stride + ki - pad
					if ti >= 0 && ti < T {
						sum += x.data[(n*T+ti)*C+c]
						count++
					}
				}
				out[(n*Tout+t)*C+c] = sum / float32(count)
			}
		}
	}
	return NewOwned(out, []int64{int64(N), int64(Tout), int64(C)}), nil
}

func AvgPool3D(x *Tensor, kd, kh, kw, stride, pad int) (*Tensor, error) {
	if x == nil || x.Rank() != 5 {
		return nil, errors.New("tensor: avg pool3d requires rank 5 input [N,D,H,W,C]")
	}
	N := int(x.shape[0])
	D := int(x.shape[1])
	H := int(x.shape[2])
	W := int(x.shape[3])
	C := int(x.shape[4])
	if kd <= 0 || kh <= 0 || kw <= 0 {
		return nil, fmt.Errorf("tensor: avg pool3d kernel dims must be > 0")
	}
	if stride <= 0 {
		return nil, fmt.Errorf("tensor: avg pool3d stride must be > 0, got %d", stride)
	}
	if pad != 0 && pad != 1 {
		return nil, fmt.Errorf("tensor: avg pool3d pad must be 0 or 1, got %d", pad)
	}
	Do := (D+2*pad-kd)/stride + 1
	Ho := (H+2*pad-kh)/stride + 1
	Wo := (W+2*pad-kw)/stride + 1
	if Do <= 0 || Ho <= 0 || Wo <= 0 {
		return nil, fmt.Errorf("tensor: avg pool3d output too small: Do=%d Ho=%d Wo=%d", Do, Ho, Wo)
	}
	out := make([]float32, N*Do*Ho*Wo*C)
	for n := 0; n < N; n++ {
		for od := 0; od < Do; od++ {
			for oh := 0; oh < Ho; oh++ {
				for ow := 0; ow < Wo; ow++ {
					for c := 0; c < C; c++ {
						var sum float32
						var count int
						for kd_ := 0; kd_ < kd; kd_++ {
							for kh_ := 0; kh_ < kh; kh_++ {
								for kw_ := 0; kw_ < kw; kw_++ {
									d := od*stride + kd_ - pad
									h := oh*stride + kh_ - pad
									w := ow*stride + kw_ - pad
									if d >= 0 && d < D && h >= 0 && h < H && w >= 0 && w < W {
										sum += x.data[(((n*D+d)*H+h)*W+w)*C+c]
										count++
									}
								}
							}
						}
						out[((n*Do+od)*Ho+oh)*Wo*C+ow*C+c] = sum / float32(count)
					}
				}
			}
		}
	}
	return NewOwned(out, []int64{int64(N), int64(Do), int64(Ho), int64(Wo), int64(C)}), nil
}

func MaxPool3D(x *Tensor, kd, kh, kw, stride, pad int) (*Tensor, error) {
	if x == nil || x.Rank() != 5 {
		return nil, errors.New("tensor: max pool3d requires rank 5 input [N,D,H,W,C]")
	}
	N := int(x.shape[0])
	D := int(x.shape[1])
	H := int(x.shape[2])
	W := int(x.shape[3])
	C := int(x.shape[4])
	if kd <= 0 || kh <= 0 || kw <= 0 {
		return nil, fmt.Errorf("tensor: max pool3d kernel dims must be > 0")
	}
	if stride <= 0 {
		return nil, fmt.Errorf("tensor: max pool3d stride must be > 0, got %d", stride)
	}
	if pad != 0 && pad != 1 {
		return nil, fmt.Errorf("tensor: max pool3d pad must be 0 or 1, got %d", pad)
	}
	Do := (D+2*pad-kd)/stride + 1
	Ho := (H+2*pad-kh)/stride + 1
	Wo := (W+2*pad-kw)/stride + 1
	if Do <= 0 || Ho <= 0 || Wo <= 0 {
		return nil, fmt.Errorf("tensor: max pool3d output too small: Do=%d Ho=%d Wo=%d", Do, Ho, Wo)
	}
	out := make([]float32, N*Do*Ho*Wo*C)
	for n := 0; n < N; n++ {
		for od := 0; od < Do; od++ {
			for oh := 0; oh < Ho; oh++ {
				for ow := 0; ow < Wo; ow++ {
					for c := 0; c < C; c++ {
						var maxV float32
						first := true
						for kd_ := 0; kd_ < kd; kd_++ {
							for kh_ := 0; kh_ < kh; kh_++ {
								for kw_ := 0; kw_ < kw; kw_++ {
									d := od*stride + kd_ - pad
									h := oh*stride + kh_ - pad
									w := ow*stride + kw_ - pad
									if d >= 0 && d < D && h >= 0 && h < H && w >= 0 && w < W {
										v := x.data[(((n*D+d)*H+h)*W+w)*C+c]
										if first || v > maxV {
											maxV = v
											first = false
										}
									}
								}
							}
						}
						if first {
							maxV = 0
						}
						out[((n*Do+od)*Ho+oh)*Wo*C+ow*C+c] = maxV
					}
				}
			}
		}
	}
	return NewOwned(out, []int64{int64(N), int64(Do), int64(Ho), int64(Wo), int64(C)}), nil
}

func AdaptiveAvgPool1D(x *Tensor, outT int) (*Tensor, error) {
	if x == nil {
		return nil, errors.New("tensor: adaptive avg pool1d requires non-nil x")
	}
	if x.Rank() != 3 {
		return nil, fmt.Errorf("tensor: adaptive avg pool1d requires rank 3 input [N,T,C], got rank %d", x.Rank())
	}
	if outT <= 0 {
		return nil, fmt.Errorf("tensor: adaptive avg pool1d output size must be > 0, got %d", outT)
	}
	N := int(x.shape[0])
	T := int(x.shape[1])
	C := int(x.shape[2])
	out := make([]float32, N*outT*C)
	for n := 0; n < N; n++ {
		for ot := 0; ot < outT; ot++ {
			start := ot * T / outT
			end := (ot + 1) * T / outT
			if end <= start {
				end = start + 1
			}
			var sum float32
			for c := 0; c < C; c++ {
				for t := start; t < end; t++ {
					sum += x.data[(n*T+t)*C+c]
				}
				out[(n*outT+ot)*C+c] = sum / float32(end-start)
			}
		}
	}
	return NewOwned(out, []int64{int64(N), int64(outT), int64(C)}), nil
}

func AdaptiveAvgPool2D(x *Tensor, outH, outW int) (*Tensor, error) {
	if x == nil {
		return nil, errors.New("tensor: adaptive avg pool2d requires non-nil x")
	}
	if x.Rank() != 4 {
		return nil, fmt.Errorf("tensor: adaptive avg pool2d requires rank 4 input [N,H,W,C], got rank %d", x.Rank())
	}
	if outH <= 0 || outW <= 0 {
		return nil, fmt.Errorf("tensor: adaptive avg pool2d output dims must be > 0, got %dx%d", outH, outW)
	}
	N := int(x.shape[0])
	H := int(x.shape[1])
	W := int(x.shape[2])
	C := int(x.shape[3])
	out := make([]float32, N*outH*outW*C)
	for n := 0; n < N; n++ {
		for oh := 0; oh < outH; oh++ {
			for ow := 0; ow < outW; ow++ {
				for c := 0; c < C; c++ {
					var sum float32
					var count int
					hStart := oh * H / outH
					hEnd := (oh + 1) * H / outH
					wStart := ow * W / outW
					wEnd := (ow + 1) * W / outW
					if hEnd <= hStart {
						hEnd = hStart + 1
					}
					if wEnd <= wStart {
						wEnd = wStart + 1
					}
					for h := hStart; h < hEnd; h++ {
						for w := wStart; w < wEnd; w++ {
							sum += x.data[((n*H+h)*W+w)*C+c]
							count++
						}
					}
					out[(n*outH+oh)*outW*C+ow*C+c] = sum / float32(count)
				}
			}
		}
	}
	return NewOwned(out, []int64{int64(N), int64(outH), int64(outW), int64(C)}), nil
}

func AdaptiveMaxPool2D(x *Tensor, outH, outW int) (*Tensor, error) {
	if x == nil {
		return nil, errors.New("tensor: adaptive max pool2d requires non-nil x")
	}
	if x.Rank() != 4 {
		return nil, fmt.Errorf("tensor: adaptive max pool2d requires rank 4 input [N,H,W,C], got rank %d", x.Rank())
	}
	if outH <= 0 || outW <= 0 {
		return nil, fmt.Errorf("tensor: adaptive max pool2d output dims must be > 0, got %dx%d", outH, outW)
	}
	N := int(x.shape[0])
	H := int(x.shape[1])
	W := int(x.shape[2])
	C := int(x.shape[3])
	out := make([]float32, N*outH*outW*C)
	for n := 0; n < N; n++ {
		for oh := 0; oh < outH; oh++ {
			for ow := 0; ow < outW; ow++ {
				for c := 0; c < C; c++ {
					var maxV float32
					first := true
					hStart := oh * H / outH
					hEnd := (oh + 1) * H / outH
					wStart := ow * W / outW
					wEnd := (ow + 1) * W / outW
					if hEnd <= hStart {
						hEnd = hStart + 1
					}
					if wEnd <= wStart {
						wEnd = wStart + 1
					}
					for h := hStart; h < hEnd; h++ {
						for w := wStart; w < wEnd; w++ {
							v := x.data[((n*H+h)*W+w)*C+c]
							if first || v > maxV {
								maxV = v
								first = false
							}
						}
					}
					if first {
						maxV = 0
					}
					out[(n*outH+oh)*outW*C+ow*C+c] = maxV
				}
			}
		}
	}
	return NewOwned(out, []int64{int64(N), int64(outH), int64(outW), int64(C)}), nil
}

func LpPool2D(x *Tensor, k, stride, pad int, p float32) (*Tensor, error) {
	if x == nil {
		return nil, errors.New("tensor: lp pool2d requires non-nil x")
	}
	if x.Rank() != 4 {
		return nil, fmt.Errorf("tensor: lp pool2d requires rank 4 input [N,H,W,C], got rank %d", x.Rank())
	}
	if k <= 0 {
		return nil, fmt.Errorf("tensor: lp pool2d kernel must be > 0, got %d", k)
	}
	if stride <= 0 {
		return nil, fmt.Errorf("tensor: lp pool2d stride must be > 0, got %d", stride)
	}
	if pad != 0 && pad != 1 {
		return nil, fmt.Errorf("tensor: lp pool2d pad must be 0 or 1, got %d", pad)
	}
	if p <= 0 {
		return nil, fmt.Errorf("tensor: lp pool2d p must be > 0, got %f", p)
	}
	N := int(x.shape[0])
	H := int(x.shape[1])
	W := int(x.shape[2])
	C := int(x.shape[3])
	Hout := (H+2*pad-k)/stride + 1
	Wout := (W+2*pad-k)/stride + 1
	if Hout <= 0 || Wout <= 0 {
		return nil, fmt.Errorf("tensor: lp pool2d output too small: Hout=%d Wout=%d", Hout, Wout)
	}
	out := make([]float32, N*Hout*Wout*C)
	for n := 0; n < N; n++ {
		for oh := 0; oh < Hout; oh++ {
			for ow := 0; ow < Wout; ow++ {
				for c := 0; c < C; c++ {
					var sum float32
					for ky := 0; ky < k; ky++ {
						for kx := 0; kx < k; kx++ {
							hy := oh*stride + ky - pad
							wx := ow*stride + kx - pad
							if hy >= 0 && hy < H && wx >= 0 && wx < W {
								v := x.data[((n*H+hy)*W+wx)*C+c]
								sum += float32(math.Pow(math.Abs(float64(v)), float64(p)))
							}
						}
					}
					out[(n*Hout+oh)*Wout*C+ow*C+c] = float32(math.Pow(float64(sum/float32(k*k)), 1.0/float64(p)))
				}
			}
		}
	}
	return NewOwned(out, []int64{int64(N), int64(Hout), int64(Wout), int64(C)}), nil
}

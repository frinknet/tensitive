package tensor

import (
	"errors"
	"fmt"
)

// Conv1D performs 1D convolution along the time dimension.
// Input x is [B, T, C_in] (channels last).
// Weight w is [K, C_in, C_out] — one filter per output channel over input channels.
// Bias is [C_out] or nil.
// Output is [B, T_out, C_out] where
// T_out = (T + 2*pad - dilation*(K-1) - 1)/stride + 1.
//
// Support: any kernel size, stride >= 1, pad >= 0, dilation >= 1.
func Conv1D(x, weight, bias *Tensor, stride, pad, dilation int) (*Tensor, error) {
	if x == nil || weight == nil {
		return nil, errors.New("tensor: conv1d requires non-nil x and weight")
	}
	if x.Rank() != 3 {
		return nil, fmt.Errorf("tensor: conv1d requires rank 3 input [B, T, C], got rank %d", x.Rank())
	}
	if weight.Rank() != 3 {
		return nil, fmt.Errorf("tensor: conv1d requires rank 3 weight [K, Cin, Cout], got rank %d", weight.Rank())
	}

	B := int(x.shape[0])
	T := int(x.shape[1])
	Cin := int(x.shape[2])

	K := int(weight.shape[0])
	Wcin := int(weight.shape[1])
	Cout := int(weight.shape[2])

	if Wcin != Cin {
		return nil, fmt.Errorf("tensor: conv1d weight cin %d != input cin %d", Wcin, Cin)
	}
	if K <= 0 {
		return nil, fmt.Errorf("tensor: conv1d kernel must be > 0, got %d", K)
	}
	if stride <= 0 {
		return nil, fmt.Errorf("tensor: conv1d stride must be > 0, got %d", stride)
	}
	if pad < 0 {
		return nil, fmt.Errorf("tensor: conv1d pad must be >= 0, got %d", pad)
	}
	if dilation < 1 {
		return nil, fmt.Errorf("tensor: conv1d dilation must be >= 1, got %d", dilation)
	}

	Tout := (T + 2*pad - dilation*(K-1) - 1)/stride + 1
	if Tout <= 0 {
		return nil, fmt.Errorf("tensor: conv1d output too small: Tout=%d", Tout)
	}

	out := make([]float32, B*Tout*Cout)

	for b := 0; b < B; b++ {
		for t := 0; t < Tout; t++ {
			for co := 0; co < Cout; co++ {
				var sum float32
				for ki := 0; ki < K; ki++ {
					ti := t*stride + ki*dilation - pad
					if ti >= 0 && ti < T {
						for ci := 0; ci < Cin; ci++ {
							sum += x.data[(b*T+ti)*Cin+ci] * weight.data[(ki*Cin+ci)*Cout+co]
						}
					}
				}
				out[(b*Tout+t)*Cout+co] = sum
			}
		}
	}

	if bias != nil {
		for b := 0; b < B; b++ {
			for t := 0; t < Tout; t++ {
				for co := 0; co < Cout; co++ {
					out[(b*Tout+t)*Cout+co] += bias.data[co]
				}
			}
		}
	}

	return NewOwned(out, []int64{int64(B), int64(Tout), int64(Cout)}), nil
}

// ConvTranspose1D performs a transposed convolution (fractionally-strided
// convolution) along the time dimension.
// Input x is [B, T, C_in].
// Weight is [K, C_out, C_in] — each output channel has its own filter over
// input channels.
// Bias is [C_out] or nil.
// Output is [B, T_out, C_out] where
// T_out = (T-1)*stride - 2*pad + K.
//
// Support: any kernel size, stride >= 1, pad >= 0.
func ConvTranspose1D(x, weight, bias *Tensor, stride, pad int) (*Tensor, error) {
	if x == nil || weight == nil {
		return nil, errors.New("tensor: conv transpose 1d requires non-nil x and weight")
	}
	if x.Rank() != 3 {
		return nil, fmt.Errorf("tensor: conv transpose 1d requires rank 3 input [B, T, C], got rank %d", x.Rank())
	}
	if weight.Rank() != 3 {
		return nil, fmt.Errorf("tensor: conv transpose 1d requires rank 3 weight [K, Cout, Cin], got rank %d", weight.Rank())
	}

	B := int(x.shape[0])
	T := int(x.shape[1])
	Cin := int(x.shape[2])

	K := int(weight.shape[0])
	Cout := int(weight.shape[1])
	Wcin := int(weight.shape[2])

	if Wcin != Cin {
		return nil, fmt.Errorf("tensor: conv transpose 1d weight cin %d != input cin %d", Wcin, Cin)
	}
	if K <= 0 {
		return nil, fmt.Errorf("tensor: conv transpose 1d kernel must be > 0, got %d", K)
	}
	if stride <= 0 {
		return nil, fmt.Errorf("tensor: conv transpose 1d stride must be > 0, got %d", stride)
	}
	if pad < 0 {
		return nil, fmt.Errorf("tensor: conv transpose 1d pad must be >= 0, got %d", pad)
	}

	Tout := (T-1)*stride - 2*pad + K
	if Tout <= 0 {
		return nil, fmt.Errorf("tensor: conv transpose 1d output too small: Tout=%d", Tout)
	}

	out := make([]float32, B*Tout*Cout)

	for b := 0; b < B; b++ {
		for t := 0; t < T; t++ {
			for ki := 0; ki < K; ki++ {
				ti := t*stride - pad + ki
				if ti < 0 || ti >= Tout {
					continue
				}
				for ci := 0; ci < Cin; ci++ {
					for co := 0; co < Cout; co++ {
						out[(b*Tout+ti)*Cout+co] += x.data[(b*T+t)*Cin+ci] * weight.data[(ki*Cout+co)*Cin+ci]
					}
				}
			}
		}
	}

	if bias != nil {
		for b := 0; b < B; b++ {
			for t := 0; t < Tout; t++ {
				for co := 0; co < Cout; co++ {
					out[(b*Tout+t)*Cout+co] += bias.data[co]
				}
			}
		}
	}

	return NewOwned(out, []int64{int64(B), int64(Tout), int64(Cout)}), nil
}

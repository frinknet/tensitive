package tensor

import (
	"errors"
	"fmt"
	"math"
)

// TokenShift performs channel-mixing token shift:
//	out[t, :shift] = x[t-1, :shift]
//	out[t, shift:2*shift] = x[t, shift:2*shift]   (kept)
//	out[t, 2*shift:] = x[t, 2*shift:]             (kept)
//
// x is [T, C] or [N, T, C]. shift channels are shifted by one time step;
// the first time step is zero-filled.
func TokenShift(x *Tensor, shift int) (*Tensor, error) {
	if x == nil {
		return nil, errors.New("tensor: token shift requires non-nil x")
	}
	if x.Rank() < 2 {
		return nil, errors.New("tensor: token shift requires rank >= 2 [T, C] or [N, T, C]")
	}

	C := int(x.shape[x.Rank()-1])
	if C < 3*shift {
		return nil, fmt.Errorf("tensor: token shift requires C >= 3*shift, got C=%d shift=%d", C, shift)
	}

	var T int
	var N int
	var is3D bool
	if x.Rank() == 2 {
		T = int(x.shape[0])
		N = 1
	} else {
		N = int(x.shape[0])
		T = int(x.shape[1])
		is3D = true
	}

	out := make([]float32, len(x.data))

	for n := 0; n < N; n++ {
		for t := 0; t < T; t++ {
			var base int64
			if is3D {
				base = int64((n*T+t)*C)
			} else {
				base = int64(t * C)
			}

			var prevBase int64
			if t > 0 {
				if is3D {
					prevBase = int64((n*T+(t-1))*C)
				} else {
					prevBase = int64((t - 1) * C)
				}
			}

			// Channel group 1: shifted from previous time step
			for c := 0; c < shift; c++ {
				if t > 0 {
					out[base+int64(c)] = x.data[prevBase+int64(c)]
				} else {
					out[base+int64(c)] = 0
				}
			}

			// Channel group 2: kept (current time step)
			for c := shift; c < 2*shift; c++ {
				out[base+int64(c)] = x.data[base+int64(c)]
			}

			// Channel group 3: kept (current time step)
			for c := 2 * shift; c < C; c++ {
				out[base+int64(c)] = x.data[base+int64(c)]
			}
		}
	}

	outShape := make([]int64, x.Rank())
	copy(outShape, x.shape)
	return NewOwned(out, outShape), nil
}

// WKVDecay computes WKV time-mixing decay state:
//	state[t] = decay * state[t-1] + x[t]
//
// x is [T, d] or [N, T, d]. decay is [d] or scalar.
// Returns the final state and all intermediate states.
func WKVDecay(x *Tensor, decay *Tensor) (*Tensor, error) {
	if x == nil {
		return nil, errors.New("tensor: wkv decay requires non-nil x")
	}
	if x.Rank() < 2 {
		return nil, errors.New("tensor: wkv decay requires rank >= 2 [T, d] or [N, T, d]")
	}

	d := int(x.shape[x.Rank()-1])

	var T int
	var N int
	var is3D bool
	if x.Rank() == 2 {
		T = int(x.shape[0])
		N = 1
	} else {
		N = int(x.shape[0])
		T = int(x.shape[1])
		is3D = true
	}

	// decay per channel or scalar
	decayVals := make([]float32, d)
	if decay != nil {
		if decay.Rank() == 1 && len(decay.data) == d {
			copy(decayVals, decay.data)
		} else if decay.Rank() == 0 || len(decay.data) == 1 {
			for i := range decayVals {
				decayVals[i] = decay.data[0]
			}
		} else {
			return nil, fmt.Errorf("tensor: wkv decay must be scalar or [d], got shape %v", decay.shape)
		}
	} else {
		for i := range decayVals {
			decayVals[i] = 1.0
		}
	}

	out := make([]float32, len(x.data))

	for n := 0; n < N; n++ {
		// state starts at zero
		state := make([]float32, d)

		for t := 0; t < T; t++ {
			var base int64
			if is3D {
				base = int64((n*T+t)*d)
			} else {
				base = int64(t * d)
			}

			for c := 0; c < d; c++ {
				state[c] = decayVals[c]*state[c] + x.data[base+int64(c)]
				out[base+int64(c)] = state[c]
			}
		}
	}

	outShape := make([]int64, x.Rank())
	copy(outShape, x.shape)
	return NewOwned(out, outShape), nil
}

// WKV6 computes WKV6 recurrence with L1-cached state:
//	state[t] = decay * state[t-1] + x[t] * key[t]
//	wkv[t] = state[t] / (1 + sum(state[t]))   (L1 normalization)
//
// x is [T, d], key is [T, d], decay is [d].
// Returns [T, d] WKV output.
func WKV6(x, key *Tensor, decay *Tensor) (*Tensor, error) {
	if x == nil || key == nil {
		return nil, errors.New("tensor: wkv6 requires non-nil x and key")
	}
	if x.Rank() != 2 || key.Rank() != 2 {
		return nil, errors.New("tensor: wkv6 requires rank 2 inputs [T, d]")
	}

	T := int(x.shape[0])
	d := int(x.shape[1])
	if int(key.shape[0]) != T || int(key.shape[1]) != d {
		return nil, errors.New("tensor: wkv6 key shape must match x shape")
	}

	decayVals := make([]float32, d)
	if decay != nil {
		if len(decay.data) == d {
			copy(decayVals, decay.data)
		} else if len(decay.data) == 1 {
			for i := range decayVals {
				decayVals[i] = decay.data[0]
			}
		} else {
			return nil, fmt.Errorf("tensor: wkv6 decay must be scalar or [d], got %d", len(decay.data))
		}
	} else {
		for i := range decayVals {
			decayVals[i] = 1.0
		}
	}

	out := make([]float32, T*d)
	state := make([]float32, d)

	for t := 0; t < T; t++ {
		xBase := t * d
		kBase := t * d

		// state[t] = decay * state[t-1] + x[t] * key[t]
		var l1Sum float32
		for c := 0; c < d; c++ {
			state[c] = decayVals[c]*state[c] + x.data[xBase+c]*key.data[kBase+c]
			l1Sum += state[c]
		}

		// wkv[t] = state[t] / (1 + L1(state))
		inv := float32(1.0 / (1.0 + l1Sum))
		for c := 0; c < d; c++ {
			out[xBase+c] = state[c] * inv
		}
	}

	return NewOwned(out, []int64{int64(T), int64(d)}), nil
}

// WKV7 is a variant of WKV6 with gated decay:
//	state[t] = gate[t] * (decay * state[t-1]) + x[t] * key[t]
//	wkv[t] = state[t] / (1 + sum(state[t]))
//
// gate is [T, d] or scalar.
func WKV7(x, key, gate *Tensor, decay *Tensor) (*Tensor, error) {
	if x == nil || key == nil {
		return nil, errors.New("tensor: wkv7 requires non-nil x and key")
	}
	if x.Rank() != 2 || key.Rank() != 2 {
		return nil, errors.New("tensor: wkv7 requires rank 2 inputs [T, d]")
	}

	T := int(x.shape[0])
	d := int(x.shape[1])
	if int(key.shape[0]) != T || int(key.shape[1]) != d {
		return nil, errors.New("tensor: wkv7 key shape must match x shape")
	}

	decayVals := make([]float32, d)
	if decay != nil {
		if len(decay.data) == d {
			copy(decayVals, decay.data)
		} else if len(decay.data) == 1 {
			for i := range decayVals {
				decayVals[i] = decay.data[0]
			}
		} else {
			return nil, fmt.Errorf("tensor: wkv7 decay must be scalar or [d], got %d", len(decay.data))
		}
	} else {
		for i := range decayVals {
			decayVals[i] = 1.0
		}
	}

	gateVals := make([][]float32, T)
	if gate != nil {
		if gate.Rank() == 2 && int(gate.shape[0]) == T && int(gate.shape[1]) == d {
			for t := 0; t < T; t++ {
				gateVals[t] = gate.data[t*d : (t+1)*d]
			}
		} else if len(gate.data) == 1 {
			for t := 0; t < T; t++ {
				g := make([]float32, d)
				for c := 0; c < d; c++ {
					g[c] = gate.data[0]
				}
				gateVals[t] = g
			}
		} else {
			return nil, fmt.Errorf("tensor: wkv7 gate must be scalar or [T, d], got shape %v", gate.shape)
		}
	} else {
		for t := 0; t < T; t++ {
			g := make([]float32, d)
			for c := 0; c < d; c++ {
				g[c] = 1.0
			}
			gateVals[t] = g
		}
	}

	out := make([]float32, T*d)
	state := make([]float32, d)

	for t := 0; t < T; t++ {
		xBase := t * d
		kBase := t * d
		g := gateVals[t]

		var l1Sum float32
		for c := 0; c < d; c++ {
			state[c] = g[c]*(decayVals[c]*state[c]) + x.data[xBase+c]*key.data[kBase+c]
			l1Sum += state[c]
		}

		inv := float32(1.0 / (1.0 + l1Sum))
		for c := 0; c < d; c++ {
			out[xBase+c] = state[c] * inv
		}
	}

	return NewOwned(out, []int64{int64(T), int64(d)}), nil
}

// HeadGroupNorm applies group norm per attention head:
//	x is [N, H, T, d_head]. Groups split the head dimension.
//	y[h] = gamma * (x[h] - mean[h]) / sqrt(var[h] + eps) + beta
func HeadGroupNorm(x, gamma, beta *Tensor, numGroups int, eps float32) (*Tensor, error) {
	if x == nil {
		return nil, errors.New("tensor: head groupnorm requires non-nil x")
	}
	if x.Rank() != 4 {
		return nil, fmt.Errorf("tensor: head groupnorm requires rank 4 [N, H, T, d], got rank %d", x.Rank())
	}

	N := int(x.shape[0])
	H := int(x.shape[1])
	T := int(x.shape[2])
	d := int(x.shape[3])

	if H%numGroups != 0 {
		return nil, fmt.Errorf("tensor: head groupnorm heads %d not divisible by groups %d", H, numGroups)
	}
	headsPerGroup := H / numGroups

	out := make([]float32, len(x.data))

	for n := 0; n < N; n++ {
		for g := 0; g < numGroups; g++ {
			// All heads in this group share mean/var
			groupHeads := headsPerGroup
			groupElems := groupHeads * T * d

			// Compute mean
			var mean float64
			for h := 0; h < groupHeads; h++ {
				hIdx := g*headsPerGroup + h
				for ti := 0; ti < T; ti++ {
					for ci := 0; ci < d; ci++ {
						idx := ((n*H+hIdx)*T+ti)*d + ci
						mean += float64(x.data[idx])
					}
				}
			}
			mean /= float64(groupElems)

			// Compute variance
			var variance float64
			for h := 0; h < groupHeads; h++ {
				hIdx := g*headsPerGroup + h
				for ti := 0; ti < T; ti++ {
					for ci := 0; ci < d; ci++ {
						idx := ((n*H+hIdx)*T+ti)*d + ci
						diff := float64(x.data[idx]) - mean
						variance += diff * diff
					}
				}
			}
			variance /= float64(groupElems)

			invStd := float32(1.0 / math.Sqrt(variance+float64(eps)))

			// Normalize
			for h := 0; h < groupHeads; h++ {
				hIdx := g*headsPerGroup + h
				for ti := 0; ti < T; ti++ {
					for ci := 0; ci < d; ci++ {
						idx := ((n*H+hIdx)*T+ti)*d + ci
						v := (x.data[idx] - float32(mean)) * invStd
						if gamma != nil {
							v *= gamma.data[ci]
						}
						if beta != nil {
							v += beta.data[ci]
						}
						out[idx] = v
					}
				}
			}
		}
	}

	outShape := []int64{int64(N), int64(H), int64(T), int64(d)}
	return NewOwned(out, outShape), nil
}

// SquaredReLU applies ReLU(x)^2 element-wise.
func SquaredReLU(x *Tensor) (*Tensor, error) {
	if x == nil {
		return nil, errors.New("tensor: squared relu requires non-nil x")
	}

	out := make([]float32, len(x.data))
	for i, v := range x.data {
		if v > 0 {
			out[i] = v * v
		} else {
			out[i] = 0
		}
	}

	outShape := make([]int64, x.Rank())
	copy(outShape, x.shape)
	return NewOwned(out, outShape), nil
}

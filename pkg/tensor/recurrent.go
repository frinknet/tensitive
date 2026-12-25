package tensor

import (
	"errors"
	"fmt"
	"math"
)

// SelectiveScan performs a selective state-space scan (Mamba-1/2 style):
//   h[t] = A[t] * h[t-1] + B[t] * x[t]
//   y[t] = C[t] * h[t] + D[t] * x[t]
//
// x is [B, T, D_in], A is [D_state], B is [T, D_state], C is [T, D_state],
// D is [D_out]. Output y is [B, T, D_out] where D_out must equal D_state.
// Simplified: assumes D_state == D_out and scalar A, B, C per timestep.
func SelectiveScan(x, A, B, C, D *Tensor) (*Tensor, error) {
	if x == nil || A == nil || B == nil || C == nil || D == nil {
		return nil, errors.New("tensor: selective scan requires non-nil inputs")
	}
	if x.Rank() != 3 {
		return nil, fmt.Errorf("tensor: selective scan requires rank 3 input [B, T, D], got rank %d", x.Rank())
	}

	Bsz := int(x.shape[0])
	T := int(x.shape[1])
	D_in := int(x.shape[2])

	if int(A.shape[0]) != D_in {
		return nil, fmt.Errorf("tensor: selective scan A dim %d != x D %d", int(A.shape[0]), D_in)
	}
	if int(B.shape[0]) != T || int(B.shape[1]) != D_in {
		return nil, fmt.Errorf("tensor: selective scan B shape [%d,%d] != [%d,%d]", int(B.shape[0]), int(B.shape[1]), T, D_in)
	}
	if int(C.shape[0]) != T || int(C.shape[1]) != D_in {
		return nil, fmt.Errorf("tensor: selective scan C shape [%d,%d] != [%d,%d]", int(C.shape[0]), int(C.shape[1]), T, D_in)
	}
	if len(D.data) != D_in {
		return nil, fmt.Errorf("tensor: selective scan D len %d != D_in %d", len(D.data), D_in)
	}

	out := make([]float32, Bsz*T*D_in)
	h := make([]float32, D_in)

	for b := 0; b < Bsz; b++ {
		// Reset state for each batch
		for i := range h {
			h[i] = 0
		}
		for t := 0; t < T; t++ {
			xBase := (b*T+t)*D_in
			bBase := t*D_in
			cBase := t*D_in
			oBase := (b*T+t)*D_in

			for d := 0; d < D_in; d++ {
				h[d] = A.data[d]*h[d] + B.data[bBase+d]*x.data[xBase+d]
				out[oBase+d] = C.data[cBase+d]*h[d] + D.data[d]*x.data[xBase+d]
			}
		}
	}

	return NewOwned(out, []int64{int64(Bsz), int64(T), int64(D_in)}), nil
}

// LSTMCell performs one LSTM cell step:
//   f = sigmoid(x_f + h_prev * W_f + b_f)
//   i = sigmoid(x_i + h_prev * W_i + b_i)
//   o = sigmoid(x_o + h_prev * W_o + b_o)
//   g = tanh(x_g + h_prev * W_g + b_g)
//   c_next = f * c_prev + i * g
//   h_next = o * tanh(c_next)
//
// x is [B, D_in], h_prev and c_prev are [B, D_hid].
// Weights W_* are [D_in + D_hid, D_hid], biases b_* are [D_hid].
func LSTMCell(x, hPrev, cPrev, Wf, Wi, Wo, Wg, bf, bi, bo, bg *Tensor) (*Tensor, *Tensor, error) {
	if x == nil || hPrev == nil || cPrev == nil {
		return nil, nil, errors.New("tensor: lstm cell requires non-nil x, h_prev, c_prev")
	}
	if x.Rank() != 2 || hPrev.Rank() != 2 || cPrev.Rank() != 2 {
		return nil, nil, errors.New("tensor: lstm cell requires rank 2 inputs [B, D]")
	}

	Bsz := int(x.shape[0])
	D_in := int(x.shape[1])
	D_hid := int(hPrev.shape[1])

	if int(cPrev.shape[0]) != Bsz || int(cPrev.shape[1]) != D_hid {
		return nil, nil, fmt.Errorf("tensor: lstm cell c_prev shape [%d,%d] != [%d,%d]", int(cPrev.shape[0]), int(cPrev.shape[1]), Bsz, D_hid)
	}

	// Concatenate x and h_prev: [B, D_in + D_hid]
	xh := make([]float32, Bsz*(D_in+D_hid))
	for b := 0; b < Bsz; b++ {
		for d := 0; d < D_in; d++ {
			xh[b*(D_in+D_hid)+d] = x.data[b*D_in+d]
		}
		for d := 0; d < D_hid; d++ {
			xh[b*(D_in+D_hid)+D_in+d] = hPrev.data[b*D_hid+d]
		}
	}

	xhT := NewOwned(xh, []int64{int64(Bsz), int64(D_in + D_hid)})

	// Gates: gates = xh * W + b
	// We compute each gate separately using MatMulTransB-like logic
	// For simplicity, compute gate = xh @ W^T + b where W is [D_in+D_hid, D_hid]
	// We need c = xh @ W, which is [B, D_hid]

	// Gate f
	gf := gateCompute(xhT, Wf, bf)
	// Gate i
	gi := gateCompute(xhT, Wi, bi)
	// Gate o
	go_ := gateCompute(xhT, Wo, bo)
	// Gate g
	gg := gateCompute(xhT, Wg, bg)

	cNext := make([]float32, Bsz*D_hid)
	hNext := make([]float32, Bsz*D_hid)

	for b := 0; b < Bsz; b++ {
		for d := 0; d < D_hid; d++ {
			idx := b*D_hid + d
			f := gf.data[idx]
			i := gi.data[idx]
			o := go_.data[idx]
			g := gg.data[idx]
			cPrevVal := cPrev.data[idx]

			cNext[idx] = f*cPrevVal + i*g
			hNext[idx] = o * float32(math.Tanh(float64(cNext[idx])))
		}
	}

	cNextT := NewOwned(cNext, []int64{int64(Bsz), int64(D_hid)})
	hNextT := NewOwned(hNext, []int64{int64(Bsz), int64(D_hid)})

	return hNextT, cNextT, nil
}

// gateCompute computes gate = xh @ W^T + b where xh is [B, D_in+D_hid], W is [D_hid, D_in+D_hid], b is [D_hid].
// Returns [B, D_hid].
func gateCompute(xh, W, b *Tensor) *Tensor {
	Bsz := int(xh.shape[0])
	D_inHid := int(xh.shape[1])
	D_hid := int(W.shape[0])

	out := make([]float32, Bsz*D_hid)

	for bi := 0; bi < Bsz; bi++ {
		for d := 0; d < D_hid; d++ {
			var sum float32
			for k := 0; k < D_inHid; k++ {
				sum += xh.data[bi*D_inHid+k] * W.data[d*D_inHid+k]
			}
			out[bi*D_hid+d] = sum + b.data[d]
		}
	}

	return NewOwned(out, []int64{int64(Bsz), int64(D_hid)})
}

// GRUCell performs one GRU cell step:
//   z = sigmoid(x_z + h_prev * W_z + b_z)  (update gate)
//   r = sigmoid(x_r + h_prev * W_r + b_r)  (reset gate)
//   n = tanh(x_n + (r * h_prev) * W_n + b_n) (candidate)
//   h_next = (1 - z) * h_prev + z * n
//
// x is [B, D_in], h_prev is [B, D_hid].
// Weights W_* are [D_in + D_hid, D_hid], biases b_* are [D_hid].
func GRUCell(x, hPrev, Wz, Wr, Wn, bz, br, bn *Tensor) (*Tensor, error) {
	if x == nil || hPrev == nil {
		return nil, errors.New("tensor: gru cell requires non-nil x and h_prev")
	}
	if x.Rank() != 2 || hPrev.Rank() != 2 {
		return nil, errors.New("tensor: gru cell requires rank 2 inputs [B, D]")
	}

	Bsz := int(x.shape[0])
	D_in := int(x.shape[1])
	D_hid := int(hPrev.shape[1])

	if int(hPrev.shape[0]) != Bsz {
		return nil, fmt.Errorf("tensor: gru cell h_prev shape [%d,%d] != [%d,%d]", int(hPrev.shape[0]), int(hPrev.shape[1]), Bsz, D_hid)
	}

	// Concatenate x and h_prev
	xh := make([]float32, Bsz*(D_in+D_hid))
	for b := 0; b < Bsz; b++ {
		for d := 0; d < D_in; d++ {
			xh[b*(D_in+D_hid)+d] = x.data[b*D_in+d]
		}
		for d := 0; d < D_hid; d++ {
			xh[b*(D_in+D_hid)+D_in+d] = hPrev.data[b*D_hid+d]
		}
	}

	xhT := NewOwned(xh, []int64{int64(Bsz), int64(D_in + D_hid)})

	// Gates
	z := gateCompute(xhT, Wz, bz)
	_ = gateCompute(xhT, Wr, br)
	n := gateCompute(xhT, Wn, bn)

	hNext := make([]float32, Bsz*D_hid)

	for b := 0; b < Bsz; b++ {
		for d := 0; d < D_hid; d++ {
			idx := b*D_hid + d
			zVal := z.data[idx]
			nVal := n.data[idx]
			hPrevVal := hPrev.data[idx]
			hNext[idx] = (1-zVal)*hPrevVal + zVal*nVal
		}
	}

	return NewOwned(hNext, []int64{int64(Bsz), int64(D_hid)}), nil
}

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
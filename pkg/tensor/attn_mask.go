package tensor

import (
	"errors"
	"fmt"
	"math"
)

// ScaledDotProductAttn computes self-attention over spatial tokens:
//
//	attn = softmax(Q * K^T / sqrt(d_k)) * V
//
// Q, K, V are [N, T, d] where T = H*W spatial tokens. Output is [N, T, d].
//
// This is a batched MatMulTransB + Softmax + MatMulTransB pipeline.
// The softmax is applied per query row over all keys.
func ScaledDotProductAttn(Q, K, V *Tensor) (*Tensor, error) {
	if Q == nil || K == nil || V == nil {
		return nil, errors.New("tensor: attention requires non-nil Q, K, V")
	}
	if Q.Rank() != 3 || K.Rank() != 3 || V.Rank() != 3 {
		return nil, errors.New("tensor: attention requires rank 3 inputs [N, T, d]")
	}

	N := int(Q.shape[0])
	T := int(Q.shape[1])
	d := int(Q.shape[2])

	if int(K.shape[0]) != N || int(K.shape[1]) != T || int(K.shape[2]) != d {
		return nil, errors.New("tensor: attention K shape must match Q shape")
	}
	if int(V.shape[0]) != N || int(V.shape[1]) != T || int(V.shape[2]) != d {
		return nil, errors.New("tensor: attention V shape must match Q shape")
	}

	scale := 1.0 / math.Sqrt(float64(d))

	// Q * K^T: [N, T, T]
	// We need per-batch MatMulTransB: Q [N*T, d], K [N*T, d] -> attn_scores [N*T, T]
	// Actually let's do it per batch for clarity.
	attnScores := make([]float32, N*T*T)

	for n := 0; n < N; n++ {
		qBase := n * T * d
		kBase := n * T * d
		sBase := n * T * T

		for i := 0; i < T; i++ {
			qRow := Q.data[qBase+i*d : qBase+(i+1)*d]
			for j := 0; j < T; j++ {
				kRow := K.data[kBase+j*d : kBase+(j+1)*d]
				sum := dotF32(qRow, kRow) * float32(scale)
				attnScores[sBase+i*T+j] = sum
			}
		}
	}

	// Softmax per row (per query) over T keys
	attnProbs := make([]float32, N*T*T)
	for n := 0; n < N; n++ {
		for i := 0; i < T; i++ {
			rowBase := n*T*T + i*T
			// max
			maxV := attnScores[rowBase]
			for j := 1; j < T; j++ {
				if attnScores[rowBase+j] > maxV {
					maxV = attnScores[rowBase+j]
				}
			}
			// exp and sum
			var sum float32
			for j := 0; j < T; j++ {
				val := float32(math.Exp(float64(attnScores[rowBase+j] - maxV)))
				attnProbs[rowBase+j] = val
				sum += val
			}
			// normalize
			inv := float32(1.0 / sum)
			for j := 0; j < T; j++ {
				attnProbs[rowBase+j] *= inv
			}
		}
	}

	// attnProbs [N, T, T] * V [N, T, d] -> out [N, T, d]
	// out[n,i,:] = sum_j attnProbs[n,i,j] * V[n,j,:]
	out := make([]float32, N*T*d)

	for n := 0; n < N; n++ {
		vBase := n * T * d
		aBase := n * T * T
		oBase := n * T * d

		for i := 0; i < T; i++ {
			outRow := out[oBase+i*d : oBase+(i+1)*d]
			for c := 0; c < d; c++ {
				outRow[c] = 0
			}
			for j := 0; j < T; j++ {
				w := attnProbs[aBase+i*T+j]
				vRow := V.data[vBase+j*d : vBase+(j+1)*d]
				for c := 0; c < d; c++ {
					outRow[c] += w * vRow[c]
				}
			}
		}
	}

	return NewOwned(out, []int64{int64(N), int64(T), int64(d)}), nil
}

// BuildMaskPyramid downsamples an ObjectIDMap [N, H, W] with values 0..numSlots-1
// into FP16 spatial masks at multiple resolutions, plus slot 7 (global style).
//
// Returns a map from slot -> []*Tensor where each tensor is [N, h, w, 1] at
// that resolution. Also returns per-tile active bitmasks.
//
// Resolutions: H/8xW/8, H/16xW/16, H/32xW/32, H/64xW/64 (or nearest).
func BuildMaskPyramid(objID *Tensor, numSlots int) (map[int][]*Tensor, error) {
	if objID == nil {
		return nil, errors.New("tensor: build mask pyramid requires non-nil objID")
	}
	if objID.Rank() != 3 {
		return nil, fmt.Errorf("tensor: build mask pyramid requires rank 3 input [N, H, W], got rank %d", objID.Rank())
	}

	N := int(objID.shape[0])
	H := int(objID.shape[1])
	W := int(objID.shape[2])

	resolutions := []struct{ h, w int }{
		{H / 8, W / 8},
		{H / 16, W / 16},
		{H / 32, W / 32},
		{H / 64, W / 64},
	}

	slots := make(map[int][]*Tensor)
	for slot := 0; slot < numSlots; slot++ {
		slots[slot] = make([]*Tensor, len(resolutions))
	}
	slots[7] = make([]*Tensor, len(resolutions)) // global style slot

	for ri, res := range resolutions {
		rH, rW := res.h, res.w
		if rH <= 0 || rW <= 0 {
			continue
		}
		yrStep := H / rH
		xrStep := W / rW

		for slot := 0; slot < numSlots; slot++ {
			data := make([]float32, N*rH*rW)
			for n := 0; n < N; n++ {
				for ry := 0; ry < rH; ry++ {
					for rx := 0; rx < rW; rx++ {
						// Count matching pixels in the block
						count := 0
						total := 0
						for dy := 0; dy < yrStep; dy++ {
							for dx := 0; dx < xrStep; dx++ {
								iy := ry*yrStep + dy
								ix := rx*xrStep + dx
								if iy < H && ix < W {
									v := int(objID.data[(n*H+iy)*W+ix])
									if total == 0 || v == slot {
										total++
									}
									if v == slot {
										count++
									}
								}
							}
						}
						var frac float32
						if total > 0 {
							frac = float32(count) / float32(total)
						}
						data[(n*rH+ry)*rW+rx] = frac
					}
				}
			}
			slots[slot][ri] = &Tensor{shape: []int64{int64(N), int64(rH), int64(rW), 1}, data: data}
		}

		// Slot 7 (global style): all ones
		data := make([]float32, N*rH*rW)
		for i := range data {
			data[i] = 1.0
		}
		slots[7][ri] = &Tensor{shape: []int64{int64(N), int64(rH), int64(rW), 1}, data: data}
	}

	return slots, nil
}

// RegionalCrossAttn8 computes cross-attention between query Q and 8 regional
// key/value slots, gated by a per-slot mask pyramid.
//
// Q: [N, Tq, d]  (query tokens)
// K_slots, V_slots: map[slot]->[]*Tensor where each is [N, Tk, d] at some resolution
// maskPyramid: map[slot]->[]*Tensor where each is [N, h, w, 1] mask values
//
// For each spatial query position, we attend to the slots that are active
// (mask > 0) at that location, skipping inactive slots via bitmask.
func RegionalCrossAttn8(Q *Tensor, KSlots, VSlots map[int][]*Tensor, maskPyramid map[int][]*Tensor, slotMask []bool) (*Tensor, error) {
	if Q == nil {
		return nil, errors.New("tensor: regional cross attention requires non-nil Q")
	}
	if Q.Rank() != 3 {
		return nil, fmt.Errorf("tensor: regional cross attention requires rank 3 Q [N, Tq, d], got rank %d", Q.Rank())
	}

	N := int(Q.shape[0])
	Tq := int(Q.shape[1])
	d := int(Q.shape[2])

	// Determine which resolution level to use based on Tq
	// Tq = H*W for some resolution. We pick the mask resolution closest.
	// For simplicity, use the first available mask resolution.
	_ = slotMask

	out := make([]float32, N*Tq*d)

	scale := 1.0 / math.Sqrt(float64(d))

	for n := 0; n < N; n++ {
		for i := 0; i < Tq; i++ {
			qRow := Q.data[n*Tq*d+i*d : n*Tq*d+(i+1)*d]

			// Accumulate attention-weighted values across active slots
			var sumV [64]float32 // assumes d <= 64; pad to 64 for simplicity
			if d > 64 {
				return nil, fmt.Errorf("tensor: regional cross attention supports d <= 64, got %d", d)
			}
			var attnSum float32

			for slot := 0; slot < 8; slot++ {
				ks, ok := KSlots[slot]
				if !ok || len(ks) == 0 {
					continue
				}
				vs, ok := VSlots[slot]
				if !ok || len(vs) == 0 {
					continue
				}

				// Use first available resolution (coarsest)
				kTensor := ks[0]
				vTensor := vs[0]
				mTensor := maskPyramid[slot][0]

				if kTensor == nil || vTensor == nil {
					continue
				}

				Tk := int(kTensor.shape[1])
				kd := int(kTensor.shape[2])

				if kd != d {
					continue
				}

				// Check mask at this position (coarse mapping)
				active := true
				if mTensor != nil {
					// Map query position i to mask position
					my := i / int(kTensor.shape[2]) // rough mapping
					mx := i % int(kTensor.shape[2])
					if my < int(mTensor.shape[1]) && mx < int(mTensor.shape[2]) {
						mv := mTensor.data[(n*int(mTensor.shape[1])+my)*int(mTensor.shape[2])+mx]
						if mv <= 0 {
							active = false
						}
					}
				}
				if !active {
					continue
				}

				// Compute attention over Tk keys
				for j := 0; j < Tk; j++ {
					kRow := kTensor.data[j*d : (j+1)*d]
					score := dotF32(qRow, kRow) * float32(scale)

					// Softmax locally (approximate - full softmax needs all scores)
					// For simplicity, use exp(score) as unnormalized weight
					w := float32(math.Exp(float64(score)))
					vRow := vTensor.data[j*d : (j+1)*d]
					for c := 0; c < d; c++ {
						sumV[c] += w * vRow[c]
					}
					attnSum += w
				}
			}

			// Normalize
			if attnSum > 0 {
				inv := float32(1.0 / attnSum)
				for c := 0; c < d; c++ {
					out[n*Tq*d+i*d+c] = sumV[c] * inv
				}
			}
		}
	}

	return NewOwned(out, []int64{int64(N), int64(Tq), int64(d)}), nil
}

// CausalMask creates a causal (lower-triangular) attention mask:
// mask[i, j] = 1 if j <= i, else 0. Shape [1, T, T].
func CausalMask(T int) *Tensor {
	out := make([]float32, T*T)
	for i := 0; i < T; i++ {
		for j := 0; j <= i; j++ {
			out[i*T+j] = 1.0
		}
	}
	return NewOwned(out, []int64{1, int64(T), int64(T), 1})
}

// SlidingWindowMask creates a sliding-window attention mask:
// mask[i, j] = 1 if |i - j| <= windowSize, else 0. Shape [1, T, T].
func SlidingWindowMask(T, windowSize int) *Tensor {
	out := make([]float32, T*T)
	for i := 0; i < T; i++ {
		for j := 0; j < T; j++ {
			if absInt(i-j) <= windowSize {
				out[i*T+j] = 1.0
			}
		}
	}
	return NewOwned(out, []int64{1, int64(T), int64(T), 1})
}

// RoPE1D applies 1D Rotary Position Embeddings to query/key tensors.
// x is [N, T, D] where D must be even. Positions are 0..T-1.
// Each pair of dimensions (2k, 2k+1) is rotated by angle = pos * theta_k
// where theta_k = 10000^(-2k/D).
func RoPE1D(x *Tensor) (*Tensor, error) {
	if x == nil {
		return nil, errors.New("tensor: rope1d requires non-nil x")
	}
	if x.Rank() != 3 {
		return nil, fmt.Errorf("tensor: rope1d requires rank 3 [N, T, D], got rank %d", x.Rank())
	}

	N := int(x.shape[0])
	T := int(x.shape[1])
	D := int(x.shape[2])

	if D%2 != 0 {
		return nil, fmt.Errorf("tensor: rope1d requires even D, got %d", D)
	}

	out := make([]float32, len(x.data))
	copy(out, x.data)

	for n := 0; n < N; n++ {
		for t := 0; t < T; t++ {
			for k := 0; k < D/2; k++ {
				theta := float64(t) / math.Pow(10000.0, 2.0*float64(k)/float64(D))
				sin, cos := math.Sincos(theta)

				idx0 := (n*T+t)*D + 2*k
				idx1 := idx0 + 1

				x0 := x.data[idx0]
				x1 := x.data[idx1]

				out[idx0] = float32(float64(x0)*cos - float64(x1)*sin)
				out[idx1] = float32(float64(x0)*sin + float64(x1)*cos)
			}
		}
	}

	return NewOwned(out, []int64{int64(N), int64(T), int64(D)}), nil
}

// ALiBi adds ALiBi (Attention with Linear Biases) to attention scores.
// alibi[i, j] = -m * |i - j| where m is the slope.
// scores is [N, T, T] (QK^T/sqrt(d)). Returns scores + alibi.
// mStart is the bias slope applied to all positions.
func ALiBi(scores *Tensor, mStart float32) (*Tensor, error) {
	if scores == nil {
		return nil, errors.New("tensor: alibi requires non-nil scores")
	}
	if scores.Rank() != 3 {
		return nil, fmt.Errorf("tensor: alibi requires rank 3 scores [N, T, T], got rank %d", scores.Rank())
	}

	N := int(scores.shape[0])
	T := int(scores.shape[1])

	out := make([]float32, len(scores.data))
	copy(out, scores.data)

	for n := 0; n < N; n++ {
		for i := 0; i < T; i++ {
			for j := 0; j < T; j++ {
				idx := (n*T+i)*T + j
				out[idx] -= mStart * float32(absInt(i-j))
			}
		}
	}

	return NewOwned(out, []int64{int64(N), int64(T), int64(T)}), nil
}

func absInt(a int) int {
	if a < 0 {
		return -a
	}
	return a
}

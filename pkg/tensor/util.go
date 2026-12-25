package tensor

import (
	"errors"
	"fmt"
	"math"
)

func ShapeElemCount(shape []int64) (int, error) {
	total := int64(1)

	for i, d := range shape {
		if d < 0 {
			return 0, fmt.Errorf("tensor: shape %v has negative dimension at %d", shape, i)
		}

		total *= d
		if total > math.MaxInt32 && total > math.MaxInt64/2 {
			return 0, fmt.Errorf("tensor: shape %v too large", shape)
		}
	}

	if total > int64(^uint(0)>>1) {
		return 0, fmt.Errorf("tensor: shape %v exceeds platform int size", shape)
	}

	return int(total), nil
}

func normalizeDim(dim, rank int) (int, error) {
	if rank < 0 {
		return 0, fmt.Errorf("invalid rank %d", rank)
	}

	if dim < 0 {
		dim += rank
	}

	if dim < 0 || dim >= rank {
		return 0, fmt.Errorf("dim %d out of range for rank %d", dim, rank)
	}

	return dim, nil
}

func computeStrides(shape []int64) []int64 {
	if len(shape) == 0 {
		return nil
	}

	strides := make([]int64, len(shape))

	stride := int64(1)
	for i := len(shape) - 1; i >= 0; i-- {
		strides[i] = stride
		stride *= shape[i]
	}

	return strides
}

func linearToCoord(linear int64, shape, strides, out []int64) {
	if len(shape) == 0 {
		return
	}

	for i := range shape {
		if shape[i] == 0 {
			out[i] = 0
			continue
		}

		out[i] = (linear / strides[i]) % shape[i]
	}
}

func coordToLinear(coord, strides []int64) int64 {
	var off int64
	for i, c := range coord {
		off += c * strides[i]
	}

	return off
}

// PhiloxRNG is a counter-based PRNG (Philox 4x32). It generates count
// 32-bit random values using the Philox counter-based PRNG algorithm.
// key is a 2-element uint32 key, counter is a 4-element uint32 counter.
// Returns count random float32 values in [0, 1).
func PhiloxRNG(key [2]uint32, counter [4]uint32, count int) []float32 {
	out := make([]float32, count)
	for i := 0; i < count; i++ {
		k0 := key[0]
		k1 := key[1]
		c0 := counter[0] + uint32(i)
		c1 := counter[1]
		c2 := counter[2]
		c3 := counter[3]

		for round := 0; round < 3; round++ {
			c0 = c0*0xD2511F + c2
			k0 = k0 + 0x9E3779B9
			c1 = c1*0xCD9E8D5 + c3
			k1 = k1 + 0xBB67AE85
			c0 = c0 ^ c1
			c0 = (c0 << 17) | (c0 >> 15)
			c2 = c2 ^ c3
			c2 = (c2 << 17) | (c2 >> 15)
			c3 = c3 ^ k0
			c3 = (c3 << 20) | (c3 >> 12)
			c0 = c0 ^ c1
			c0 = (c0 << 19) | (c0 >> 13)
			c2 = c2 ^ c3
			c2 = (c2 << 19) | (c2 >> 13)
			c3 = c3 ^ k1
			c3 = (c3 << 10) | (c3 >> 22)
		}

		c0 = c0*0xD2511F + c2
		k0 = k0 + 0x9E3779B9
		c1 = c1*0xCD9E8D5 + c3
		k1 = k1 + 0xBB67AE85
		c0 = c0 ^ c1
		c0 = (c0 << 17) | (c0 >> 15)
		c2 = c2 ^ c3
		c2 = (c2 << 17) | (c2 >> 15)
		c3 = c3 ^ k0
		c3 = (c3 << 20) | (c3 >> 12)

		out[i] = float32(c0) / 4294967296.0
	}
	return out
}

// DiffusionStep performs one step of a diffusion (DDPM/LDM) denoising update:
//   x_{t-1} = alpha_t * x_0_pred + sigma_t * eps
//
// x0Pred and eps are [B, D] tensors. alpha_t and sigma_t are scalars.
func DiffusionStep(x0Pred, eps *Tensor, alpha, sigma float32) (*Tensor, error) {
	if x0Pred == nil || eps == nil {
		return nil, errors.New("tensor: diffusion step requires non-nil x0_pred and eps")
	}
	if len(x0Pred.data) != len(eps.data) {
		return nil, errors.New("tensor: diffusion step x0_pred and eps must have same length")
	}

	out := make([]float32, len(x0Pred.data))
	for i := range x0Pred.data {
		out[i] = alpha*x0Pred.data[i] + sigma*eps.data[i]
	}

	outShape := make([]int64, x0Pred.Rank())
	copy(outShape, x0Pred.shape)
	return NewOwned(out, outShape), nil
}

// TopK returns the top-k values and their indices along the last dimension.
// x is [..., D] and k is the number of top values to return.
// Output values and indices are both [..., k].
func TopK(x *Tensor, k int) (*Tensor, *Tensor, error) {
	if x == nil {
		return nil, nil, errors.New("tensor: topk requires non-nil x")
	}
	if x.Rank() == 0 {
		return nil, nil, errors.New("tensor: topk requires rank >= 1")
	}

	D := int(x.shape[x.Rank()-1])
	if k <= 0 || k > D {
		return nil, nil, fmt.Errorf("tensor: topk k=%d must be in [1, %d]", k, D)
	}

	var N int64 = 1
	for i := 0; i < x.Rank()-1; i++ {
		N *= x.shape[i]
	}

	k64 := int64(k)
	outVals := make([]float32, N*k64)
	outIdxs := make([]float32, N*k64) // Store indices as float32 for simplicity

	for n := int64(0); n < N; n++ {
		start := n * int64(D)

		type pair struct {
			val float32
			idx int
		}
		pairs := make([]pair, D)
		for d := 0; d < D; d++ {
			pairs[d] = pair{val: x.data[start+int64(d)], idx: d}
		}

		// Sort descending
		for i := 0; i < D; i++ {
			for j := i + 1; j < D; j++ {
				if pairs[j].val > pairs[i].val {
					pairs[i], pairs[j] = pairs[j], pairs[i]
				}
			}
		}

		for kk := 0; kk < k; kk++ {
			outVals[n*k64+int64(kk)] = pairs[kk].val
			outIdxs[n*k64+int64(kk)] = float32(pairs[kk].idx)
		}
	}

	outValsShape := make([]int64, x.Rank())
	copy(outValsShape, x.shape)
	outValsShape[x.Rank()-1] = int64(k)

	outIdxsShape := make([]int64, x.Rank())
	copy(outIdxsShape, x.shape)
	outIdxsShape[x.Rank()-1] = int64(k)

	return NewOwned(outVals, outValsShape), NewOwned(outIdxs, outIdxsShape), nil
}

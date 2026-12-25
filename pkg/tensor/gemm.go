package tensor

import (
	"errors"
	"fmt"
)

// MatMulTransB computes the m×n product of a [m×k] and the transpose of
// b [n×k], both row-major with row stride k:
//
//	c[i*ldc+j] = dot(a[i*k:(i+1)*k], b[j*k:(j+1)*k])   for i < m, j < n
//
// Entries of c outside those positions are left untouched. Callers add bias
// or accumulate themselves.
//
// On arm64 a register-blocked NEON kernel computes 4×4 blocks of c, so each
// loaded vector feeds four FMAs instead of one. Elsewhere it is one
// DotProduct per output, the same arithmetic as before.
func MatMulTransB(c []float32, ldc int, a, b []float32, m, n, k int) {
	if m < 0 || n < 0 || k < 0 || ldc < n {
		panic(fmt.Sprintf("tensor: MatMulTransB bad dims m=%d n=%d k=%d ldc=%d", m, n, k, ldc))
	}

	if m == 0 || n == 0 {
		return
	}

	if len(a) < m*k || len(b) < n*k || len(c) < (m-1)*ldc+n {
		panic(fmt.Sprintf("tensor: MatMulTransB short slices: len(a)=%d len(b)=%d len(c)=%d for m=%d n=%d k=%d ldc=%d",
			len(a), len(b), len(c), m, n, k, ldc))
	}

	matMulTransB(c, ldc, a, b, m, n, k)
}

func matMulTransBGeneric(c []float32, ldc int, a, b []float32, m, n, k int) {
	for i := range m {
		aRow := a[i*k : (i+1)*k]
		cRow := c[i*ldc : i*ldc+n]

		for j := range cRow {
			cRow[j] = dotF32(aRow, b[j*k:(j+1)*k])
		}
	}
}

// OuterProduct computes the outer product u ⊗ v → M where M[i,j] = u[i] * v[j].
// u is [m], v is [n], output is [m, n] row-major.
func OuterProduct(u, v []float32, m, n int) []float32 {
	if len(u) < m || len(v) < n {
		panic(fmt.Sprintf("tensor: OuterProduct short slices: len(u)=%d len(v)=%d for m=%d n=%d", len(u), len(v), m, n))
	}

	out := make([]float32, m*n)
	for i := 0; i < m; i++ {
		ui := u[i]
		base := i * n
		for j := 0; j < n; j++ {
			out[base+j] = ui * v[j]
		}
	}
	return out
}

// Gemv performs batched matrix-vector multiply: y = x @ W^T + b.
// x is [B, D_in], W is [D_out, D_in], b is [D_out] or nil.
// Output y is [B, D_out].
// Support: batched via ParallelRange for large batches.
func Gemv(x, W, b *Tensor) (*Tensor, error) {
	if x == nil || W == nil {
		return nil, errors.New("tensor: gemv requires non-nil x and W")
	}
	if x.Rank() != 2 || W.Rank() != 2 {
		return nil, errors.New("tensor: gemv requires rank 2 inputs [B, D_in] and [D_out, D_in]")
	}

	Bsz := int(x.shape[0])
	D_in := int(x.shape[1])
	D_out := int(W.shape[0])

	if int(W.shape[1]) != D_in {
		return nil, fmt.Errorf("tensor: gemv W shape [%d,%d] D_in mismatch %d", int(W.shape[0]), int(W.shape[1]), D_in)
	}

	out := make([]float32, Bsz*D_out)

	runRow := func(lo, hi int) {
		for bIdx := lo; bIdx < hi; bIdx++ {
			xBase := bIdx * D_in
			oBase := bIdx * D_out
			for d := 0; d < D_out; d++ {
				var sum float32
				for k := 0; k < D_in; k++ {
					sum += x.data[xBase+k] * W.data[d*D_in+k]
				}
				if b != nil {
					sum += b.data[d]
				}
				out[oBase+d] = sum
			}
		}
	}

	const gemvParallelMinFMAs = int64(1 << 18)
	totalFMAs := int64(Bsz) * int64(D_out) * int64(D_in)

	workers := getWorkers()
	if workers > 1 && totalFMAs >= gemvParallelMinFMAs {
		ParallelRange(Bsz, workers, runRow)
	} else {
		runRow(0, Bsz)
	}

	outShape := []int64{int64(Bsz), int64(D_out)}
	return NewOwned(out, outShape), nil
}

// QuantizedMatMul performs quantized matrix multiplication: c = dequant(a) @ b^T.
// a is [m, k] quantized (INT8 or INT4 packed), b is [n, k] F32.
// scale_a is per-tensor or per-channel scale for a.
// Output c is [m, n] F32.
//
// Support: INT8 and INT4 packed (two signed [-8,7] values per byte, low nibble first).
// int4 values are biased by +8 during storage, dequantized as (nibble-8)*scale.
func QuantizedMatMul(a, b *Tensor, aDtype string, aScale float32) (*Tensor, error) {
	if a == nil || b == nil {
		return nil, errors.New("tensor: quantized matmul requires non-nil inputs")
	}
	if a.Rank() != 2 || b.Rank() != 2 {
		return nil, errors.New("tensor: quantized matmul requires rank 2 inputs [m, k] and [n, k]")
	}

	m := int(a.shape[0])
	k := int(a.shape[1])
	n := int(b.shape[0])

	if int(b.shape[1]) != k {
		return nil, fmt.Errorf("tensor: quantized matmul k mismatch: a k=%d b k=%d", k, int(b.shape[1]))
	}

	out := make([]float32, m*n)

	switch aDtype {
	case "INT8":
		if len(a.data) < m*k {
			return nil, fmt.Errorf("tensor: quantized matmul INT8 short slice: len=%d need %d", len(a.data), m*k)
		}
		for i := 0; i < m; i++ {
			for j := 0; j < n; j++ {
				var sum float32
				for kk := 0; kk < k; kk++ {
					sum += float32(int8(a.data[i*k+kk])) * b.data[j*k+kk] * aScale
				}
				out[i*n+j] = sum
			}
		}
	case "INT4":
		if len(a.data) < (m*k+1)/2 {
			return nil, fmt.Errorf("tensor: quantized matmul INT4 short slice: len=%d need %d", len(a.data), (m*k+1)/2)
		}
		for i := 0; i < m; i++ {
			for j := 0; j < n; j++ {
				var sum float32
				for kk := 0; kk < k; kk++ {
					ab := int8(a.data[(i*k+kk)/2])
					var nib byte
					if kk%2 == 0 {
						nib = byte(ab >> 4)
					} else {
						nib = byte(ab & 0x0f)
					}
					sum += float32(int(nib)-8) * b.data[j*k+kk] * aScale
				}
				out[i*n+j] = sum
			}
		}
	default:
		return nil, fmt.Errorf("tensor: quantized matmul unsupported dtype %q", aDtype)
	}

	return NewOwned(out, []int64{int64(m), int64(n)}), nil
}

// MatMulTernary performs matrix multiplication with ternary weights {-1, 0, +1}.
// c = x @ W^T where W is stored as ternary {-1, 0, +1} packed as int8.
// x is [m, k] F32, W is [n, k] int8 ternary.
// Output c is [m, n] F32.
// Uses addition/subtraction only (no multiplication).
func MatMulTernary(x, W *Tensor) (*Tensor, error) {
	if x == nil || W == nil {
		return nil, errors.New("tensor: ternary matmul requires non-nil inputs")
	}
	if x.Rank() != 2 || W.Rank() != 2 {
		return nil, errors.New("tensor: ternary matmul requires rank 2 inputs [m, k] and [n, k]")
	}

	m := int(x.shape[0])
	k := int(x.shape[1])
	n := int(W.shape[0])

	if int(W.shape[1]) != k {
		return nil, fmt.Errorf("tensor: ternary matmul k mismatch: x k=%d W k=%d", k, int(W.shape[1]))
	}

	out := make([]float32, m*n)

	for i := 0; i < m; i++ {
		for j := 0; j < n; j++ {
			var sum float32
			for kk := 0; kk < k; kk++ {
				w := W.data[j*k+kk]
				if w > 0 {
					sum += x.data[i*k+kk]
				} else if w < 0 {
					sum -= x.data[i*k+kk]
				}
				// w == 0: skip (addition only)
			}
			out[i*n+j] = sum
		}
	}

	return NewOwned(out, []int64{int64(m), int64(n)}), nil
}

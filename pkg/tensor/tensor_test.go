package tensor

import (
	"math"
	"math/rand"
	"testing"
)

func randF32s(n int, seed int64) []float32 {
	r := rand.New(rand.NewSource(seed))
	out := make([]float32, n)
	for i := range out {
		out[i] = r.Float32()*2 - 1
	}
	return out
}

func near(a, b float32, tol float32) bool {
	return math.Abs(float64(a-b)) <= float64(tol)
}

func TestDotProduct(t *testing.T) {
	for _, n := range []int{0, 1, 3, 7, 8, 9, 31, 32, 33, 64, 224, 1024, 4097} {
		a := randF32s(n, int64(n+1))
		b := randF32s(n, int64(n+1000))
		var want float32
		for i := range a {
			want += a[i] * b[i]
		}
		got := DotProduct(a, b)
		scale := float32(math.Max(1, math.Abs(float64(want))))
		if !near(got, want, 1e-3*scale) {
			t.Fatalf("n=%d: dot=%v want %v", n, got, want)
		}
	}
}

func TestMatMulTransB(t *testing.T) {
	cases := []struct{ m, n, k, ldc int }{
		{1, 1, 1, 1},
		{1, 4, 8, 4},
		{4, 4, 4, 4},
		{1, 1024, 1024, 1024}, // 100M QKV/proj shape, batch 1
		{1, 4096, 1024, 4096}, // 100M FFN up, batch 1
		{3, 7, 5, 9},          // odd dims + padded ldc
		{16, 512, 224, 512},   // prompt-prefill-like batch
	}
	for _, tc := range cases {
		a := randF32s(tc.m*tc.k, 42)
		b := randF32s(tc.n*tc.k, 43)
		c := make([]float32, tc.m*tc.ldc)
		for i := range c {
			c[i] = -999
		}
		MatMulTransB(c, tc.ldc, a, b, tc.m, tc.n, tc.k)
		for i := range tc.m {
			for j := range tc.n {
				var want float32
				for p := range tc.k {
					want += a[i*tc.k+p] * b[j*tc.k+p]
				}
				got := c[i*tc.ldc+j]
				scale := float32(math.Max(1, math.Abs(float64(want))))
				if !near(got, want, 1e-3*scale) {
					t.Fatalf("m=%d n=%d k=%d [%d,%d]=%v want %v", tc.m, tc.n, tc.k, i, j, got, want)
				}
			}
		}
	}
}

func BenchmarkDotProduct(b *testing.B) {
	a := randF32s(1024, 1)
	c := randF32s(1024, 2)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_ = DotProduct(a, c)
	}
}

func BenchmarkMatMulTransB_100M_QKV(b *testing.B)     { benchMatMul(b, 1, 1024, 1024) }
func BenchmarkMatMulTransB_100M_FFN(b *testing.B)     { benchMatMul(b, 1, 4096, 1024) }
func BenchmarkMatMulTransB_100M_Prefill(b *testing.B) { benchMatMul(b, 64, 1024, 1024) }
func BenchmarkMatMulTransB_7M_QKV(b *testing.B)       { benchMatMul(b, 1, 224, 224) }

func benchMatMul(b *testing.B, m, n, k int) {
	a := randF32s(m*k, 1)
	w := randF32s(n*k, 2)
	c := make([]float32, m*n)
	b.SetBytes(int64(m) * int64(n) * int64(k) * 8) // 2 flops per MAC
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		MatMulTransB(c, n, a, w, m, n, k)
	}
}

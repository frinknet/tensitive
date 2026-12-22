//go:build !arm64 && !amd64 && !nocpu

package tensor

func matMulTransB(c []float32, ldc int, a, b []float32, m, n, k int) {
	if err := matMulTransBGPU(c, ldc, a, b, m, n, k); err == nil {
		return
	}
	matMulTransBGeneric(c, ldc, a, b, m, n, k)
}
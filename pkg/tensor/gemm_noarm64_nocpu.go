//go:build !arm64 && !amd64 && nocpu

package tensor

// matMulTransB — GPU only; panics if no GPU device is available.
func matMulTransB(c []float32, ldc int, a, b []float32, m, n, k int) {
	if err := matMulTransBGPU(c, ldc, a, b, m, n, k); err != nil {
		panic("tensor: nocpu build but no GPU available for MatMulTransB")
	}
}

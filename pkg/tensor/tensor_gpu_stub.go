//go:build nogpu

package tensor

import "tensitive/pkg/gpu"

// initGPU stub: nogpu build disables GPU entirely.
func initGPU() (gpu.Device, error) {
	return nil, gpu.ErrGPUNotAvailable
}

// dotF32GPU stub: nogpu build disables GPU entirely.
func dotF32GPU(a, b []float32) (float32, error) {
	return 0, gpu.ErrGPUNotAvailable
}

// axpyF32GPU stub: nogpu build disables GPU entirely.
func axpyF32GPU(dst, src []float32, alpha float32) error {
	return gpu.ErrGPUNotAvailable
}

// matMulTransBGPU stub: nogpu build disables GPU entirely.
func matMulTransBGPU(c []float32, ldc int, a, b []float32, m, n, k int) error {
	return gpu.ErrGPUNotAvailable
}

//go:build nogpu

package tensor

import "github.com/frinknet/tensitive/pkg/gpu"

// initGPU stub: nogpu build disables GPU entirely.
func initGPU() (gpu.Device, error) {
	return nil, gpu.ErrGPUNotAvailable
}

// GPUAvailable stub: nogpu build disables GPU entirely.
func GPUAvailable() bool {
	return false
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

// pointwiseF32GPU stub: nogpu build disables GPU entirely.
func pointwiseF32GPU(x, out []float32, op int) error {
	return gpu.ErrGPUNotAvailable
}

// reduceSumRowsF32GPU stub: nogpu build disables GPU entirely.
func reduceSumRowsF32GPU(x []float32, rows, stride int) ([]float32, error) {
	return nil, gpu.ErrGPUNotAvailable
}

// reduceMaxRowsF32GPU stub: nogpu build disables GPU entirely.
func reduceMaxRowsF32GPU(x []float32, rows, stride int) ([]float32, error) {
	return nil, gpu.ErrGPUNotAvailable
}

// softmaxF32GPU stub: nogpu build disables GPU entirely.
func softmaxF32GPU(x, out []float32, rows, cols int) error {
	return gpu.ErrGPUNotAvailable
}

// layerNormF32GPU stub: nogpu build disables GPU entirely.
func layerNormF32GPU(x, out []float32, rows, cols int, eps float32) error {
	return gpu.ErrGPUNotAvailable
}

// rmsNormF32GPU stub: nogpu build disables GPU entirely.
func rmsNormF32GPU(x, out []float32, rows, cols int, eps float32) error {
	return gpu.ErrGPUNotAvailable
}

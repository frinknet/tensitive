//go:build !amd64 && !arm64 && nocpu

package tensor

// axpyF32 — GPU only; panics if no GPU device is available.
func axpyF32(dst []float32, alpha float32, src []float32) {
	if err := axpyF32GPU(dst, src, alpha); err != nil {
		panic("tensor: nocpu build but no GPU available for Axpy")
	}
}

//go:build !amd64 && !arm64 && nocpu

package tensor

// dotF32 — GPU only; panics if no GPU device is available.
func dotF32(a, b []float32) float32 {
	s, err := dotF32GPU(a, b)
	if err != nil {
		panic("tensor: nocpu build but no GPU available for DotProduct")
	}
	return s
}

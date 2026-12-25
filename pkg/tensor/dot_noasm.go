//go:build !amd64 && !arm64 && !nocpu

package tensor

func dotF32(a, b []float32) float32 {
	if s, err := dotF32GPU(a, b); err == nil {
		return s
	}

	return dotF32Generic(a, b)
}

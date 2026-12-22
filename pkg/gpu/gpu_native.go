//go:build !js

package gpu

// NewDevice returns ErrGPUNotAvailable on native platforms until a pure-Go
// WebGPU backend is wired in (gogpu/wgpu, cogentcore/webgpu, etc.). No CGO
// and no wgpu_native binary are required.
func NewDevice() (Device, error) {
	return nil, ErrGPUNotAvailable
}

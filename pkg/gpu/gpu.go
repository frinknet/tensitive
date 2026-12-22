// Package gpu provides GPU compute access for tensitive tensors.
//
// Two backends are supported, selected by build tags:
//
//	//go:build js      -> wasm, uses the js(p, l, ...args) jailbreak import
//	                  //   exposed by www/loadWASM.js to reach navigator.gpu
//	//go:build !js     -> native desktop/mobile, stubbed until a pure-Go
//	                  //   WebGPU binding (gogpu/wgpu, cogentcore/webgpu)
//	                  //   is wired in. No CGO, no wgpu_native binary.
//
// The Device interface is intentionaly small: create buffers, move data,
// run a WGSL compute shader, read results back. Higher-level tensor ops
// (matmul, axpy, dot) are built on top of this in pkg/tensor.
package gpu

import "errors"

// ErrGPUNotAvailable is returned when no GPU backend is compiled in.
var ErrGPUNotAvailable = errors.New("gpu: no GPU backend compiled in")

// Device is a GPU compute device.
type Device interface {
	// CreateBuffer allocates GPU memory for n float32 values.
	CreateBuffer(n int) (Buffer, error)

	// WriteBuffer copies src into dst on the GPU.
	WriteBuffer(dst Buffer, src []float32) error

	// ReadBuffer copies src from the GPU into dst.
	ReadBuffer(src Buffer, dst []float32) error

	// RunCompute executes a WGSL compute shader. bindings maps shader
	// binding indices to Buffer objects. wgX/Y/Z are workgroup dimensions.
	RunCompute(wgsl string, bindings map[int]Buffer, wgX, wgY, wgZ uint32) error

	// Destroy releases all GPU resources owned by this device.
	Destroy() error
}

// Buffer is a handle to GPU memory.
type Buffer interface {
	// Size returns the buffer capacity in float32 elements.
	Size() int

	// Release frees the GPU memory.
	Release() error
}

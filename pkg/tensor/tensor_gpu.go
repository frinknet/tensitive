// Package tensor provides GPU-accelerated tensor operations when a GPU device
// is available. The GPU is probed once (lazily, on first use) and cached; all
// public ops fall back to CPU when no GPU device is set or when the GPU call
// fails — callers never need to check.
//
// Build with -tags nogpu to disable GPU entirely.
// Build with -tags nocpu to disable CPU fallbacks (GPU required).
//
//go:build !nogpu

package tensor

import (
	"sync"

	"tensitive/pkg/gpu"
)

var (
	gpuDevice     gpu.Device
	gpuDeviceErr  error
	gpuDeviceOnce sync.Once
)

// initGPU lazily probes for a GPU device exactly once. Subsequent calls
// return the cached result. Returns ErrGPUNotAvailable when no device is
// available so callers fall back to CPU.
func initGPU() (gpu.Device, error) {
	gpuDeviceOnce.Do(func() {
		gpuDevice, gpuDeviceErr = gpu.NewDevice()
	})
	return gpuDevice, gpuDeviceErr
}

// dotF32GPU computes the dot product on GPU when a device is available.
// Returns gpu.ErrGPUNotAvailable when no device is set so callers fall back to CPU.
func dotF32GPU(a, b []float32) (float32, error) {
	dev, err := initGPU()
	if err != nil {
		return 0, err
	}
	_ = dev

	if len(a) == 0 {
		return 0, nil
	}
	if len(a) != len(b) {
		return 0, gpu.ErrGPUNotAvailable
	}

	bufA, err := gpuDevice.CreateBuffer(len(a))
	if err != nil {
		return 0, err
	}
	defer bufA.Release()

	bufB, err := gpuDevice.CreateBuffer(len(b))
	if err != nil {
		return 0, err
	}
	defer bufB.Release()

	bufOut, err := gpuDevice.CreateBuffer(len(a))
	if err != nil {
		return 0, err
	}
	defer bufOut.Release()

	if err := gpuDevice.WriteBuffer(bufA, a); err != nil {
		return 0, err
	}
	if err := gpuDevice.WriteBuffer(bufB, b); err != nil {
		return 0, err
	}

	const dotWGSL = `
[[group(0), binding(0)]] var<storage_read_only> a: array<f32>;
[[group(0), binding(1)]] var<storage_read_only> b: array<f32>;
[[group(0), binding(2)]] var<storage> out: array<f32>;

[[stage(compute), workgroup_size(256)]]
fn main([[global_invocation_id]] id: vec3<u32>) {
  let i = id.x;
  if (i >= arrayLength(&out)) { return; }
  out[i] = a[i] * b[i];
}
`

	if err := gpuDevice.RunCompute(dotWGSL, map[int]gpu.Buffer{
		0: bufA,
		1: bufB,
		2: bufOut,
	}, uint32((len(a)+255)/256), 1, 1); err != nil {
		return 0, err
	}

	out := make([]float32, len(a))
	if err := gpuDevice.ReadBuffer(bufOut, out); err != nil {
		return 0, err
	}
	var s float32
	for i := range out {
		s += out[i]
	}
	return s, nil
}

// axpyF32GPU computes dst += alpha * src on GPU.
// Returns gpu.ErrGPUNotAvailable when no device is set so callers fall back.
func axpyF32GPU(dst, src []float32, alpha float32) error {
	dev, err := initGPU()
	if err != nil {
		return err
	}
	_ = dev

	n := len(dst)
	if len(src) < n {
		n = len(src)
	}
	if n == 0 {
		return nil
	}

	bufDst, err := gpuDevice.CreateBuffer(len(dst))
	if err != nil {
		return err
	}
	defer bufDst.Release()

	bufSrc, err := gpuDevice.CreateBuffer(len(src))
	if err != nil {
		return err
	}
	defer bufSrc.Release()

	if err := gpuDevice.WriteBuffer(bufDst, dst); err != nil {
		return err
	}
	if err := gpuDevice.WriteBuffer(bufSrc, src); err != nil {
		return err
	}

	const axpyWGSL = `
[[block]] struct Params { n: i32; alpha: f32; };
[[group(0), binding(0)]] var<storage_read_only> params: Params;
[[group(0), binding(1)]] var<storage> dst: array<f32>;
[[group(0), binding(2)]] var<storage_read_only> src: array<f32>;

[[stage(compute), workgroup_size(256)]]
fn main([[global_invocation_id]] id: vec3<u32>) {
  let i = id.x;
  if (i >= u32(params.n)) { return; }
  dst[i] = dst[i] + params.alpha * src[i];
}
`

	if err := gpuDevice.RunCompute(axpyWGSL, map[int]gpu.Buffer{
		0: bufDst,
		1: bufSrc,
		2: bufDst,
	}, uint32((n+255)/256), 1, 1); err != nil {
		return err
	}

	return gpuDevice.ReadBuffer(bufDst, dst)
}

// matMulTransBGPU computes c[i*ldc+j] = dot(a[i*k:], b[j*k:]) on GPU.
// Returns gpu.ErrGPUNotAvailable when no device is set so callers fall back.
func matMulTransBGPU(c []float32, ldc int, a, b []float32, m, n, k int) error {
	_, err := initGPU()
	if err != nil {
		return err
	}
	return gpu.ErrGPUNotAvailable // not yet implemented
}

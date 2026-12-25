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
	"fmt"
	"sync"

	"github.com/frinknet/tensitive/pkg/gpu"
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

// GPUAvailable reports whether a GPU device is available. The probe happens
// exactly once (lazily, on first call) and is cached; subsequent calls are a
// single bit test.
func GPUAvailable() bool {
	_, err := initGPU()
	return err == nil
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
	dev, err := initGPU()
	if err != nil {
		return err
	}

	bufA, err := dev.CreateBuffer(len(a))
	if err != nil {
		return err
	}
	defer bufA.Release()

	bufB, err := dev.CreateBuffer(len(b))
	if err != nil {
		return err
	}
	defer bufB.Release()

	bufC, err := dev.CreateBuffer(len(c))
	if err != nil {
		return err
	}
	defer bufC.Release()

	params := []float32{float32(m), float32(n), float32(k), float32(ldc)}
	bufParams, err := dev.CreateBuffer(4)
	if err != nil {
		return err
	}
	defer bufParams.Release()
	if err := dev.WriteBuffer(bufParams, params); err != nil {
		return err
	}

	if err := dev.WriteBuffer(bufA, a); err != nil {
		return err
	}
	if err := dev.WriteBuffer(bufB, b); err != nil {
		return err
	}

	const matMulWGSL = `
[[block]] struct Params { m: f32; n: f32; k: f32; ldc: f32; };
[[group(0), binding(0)]] var<storage_read_only> params: Params;
[[group(0), binding(1)]] var<storage_read_only> a: array<f32>;
[[group(0), binding(2)]] var<storage_read_only> b: array<f32>;
[[group(0), binding(3)]] var<storage> c: array<f32>;

[[stage(compute), workgroup_size(16, 16)]]
fn main([[global_invocation_id]] id: vec3<u32>) {
  let ii = i32(id.x);
  let jj = i32(id.y);
  if (ii >= i32(params.m) || jj >= i32(params.n)) { return; }
  var acc: f32 = 0.0;
  for (var kk: i32 = 0; kk < i32(params.k); kk = kk + 1) {
    acc = acc + a[ii * i32(params.k) + kk] * b[jj * i32(params.k) + kk];
  }
  c[ii * i32(params.ldc) + jj] = acc;
}
`

	if err := dev.RunCompute(matMulWGSL, map[int]gpu.Buffer{
		0: bufParams,
		1: bufA,
		2: bufB,
		3: bufC,
	}, uint32((m+15)/16), uint32((n+15)/16), 1); err != nil {
		return err
	}

	return dev.ReadBuffer(bufC, c)
}

// pointwiseF32GPU applies a unary element-wise op to every element of x, writing results into out.
// op codes: 0=relu, 1=gelu, 2=silu, 3=exp, 4=neg, 5=identity.
func pointwiseF32GPU(x, out []float32, op int) error {
	dev, err := initGPU()
	if err != nil {
		return err
	}

	if len(x) != len(out) {
		return fmt.Errorf("tensor: pointwiseF32GPU len mismatch: x=%d out=%d", len(x), len(out))
	}

	bufX, err := dev.CreateBuffer(len(x))
	if err != nil {
		return err
	}
	defer bufX.Release()

	bufOut, err := dev.CreateBuffer(len(out))
	if err != nil {
		return err
	}
	defer bufOut.Release()

	params := []float32{float32(len(x)), float32(op)}
	bufParams, err := dev.CreateBuffer(2)
	if err != nil {
		return err
	}
	defer bufParams.Release()
	if err := dev.WriteBuffer(bufParams, params); err != nil {
		return err
	}
	if err := dev.WriteBuffer(bufX, x); err != nil {
		return err
	}

	const pointwiseWGSL = `
[[block]] struct Params { n: f32; op: f32; };
[[group(0), binding(0)]] var<storage_read_only> params: Params;
[[group(0), binding(1)]] var<storage_read_only> x: array<f32>;
[[group(0), binding(2)]] var<storage> out: array<f32>;

[[stage(compute), workgroup_size(256)]]
fn main([[global_invocation_id]] id: vec3<u32>) {
  let i = i32(id.x);
  if (i >= i32(params.n)) { return; }
  let v = x[i];
  let r = if i32(params.op) == 0 { max(v, 0.0) }
          else if i32(params.op) == 1 { 0.5 * v * (1.0 + erf(v * 0.7071067811865475)) }
          else if i32(params.op) == 2 { v / (1.0 + exp(-v)) }
          else if i32(params.op) == 3 { exp(v) }
          else if i32(params.op) == 4 { -v }
          else { v };
  out[i] = r;
}
`

	if err := dev.RunCompute(pointwiseWGSL, map[int]gpu.Buffer{
		0: bufParams,
		1: bufX,
		2: bufOut,
	}, uint32((len(x)+255)/256), 1, 1); err != nil {
		return err
	}

	return dev.ReadBuffer(bufOut, out)
}

// reduceSumRowsF32GPU computes row-wise sum: out[i] = sum(x[i*stride:(i+1)*stride]).
func reduceSumRowsF32GPU(x []float32, rows, stride int) ([]float32, error) {
	dev, err := initGPU()
	if err != nil {
		return nil, err
	}

	out := make([]float32, rows)
	bufX, err := dev.CreateBuffer(len(x))
	if err != nil {
		return nil, err
	}
	defer bufX.Release()

	bufOut, err := dev.CreateBuffer(len(out))
	if err != nil {
		return nil, err
	}
	defer bufOut.Release()

	params := []float32{float32(rows), float32(stride)}
	bufParams, err := dev.CreateBuffer(2)
	if err != nil {
		return nil, err
	}
	defer bufParams.Release()
	if err := dev.WriteBuffer(bufParams, params); err != nil {
		return nil, err
	}
	if err := dev.WriteBuffer(bufX, x); err != nil {
		return nil, err
	}

	const reduceSumWGSL = `
[[block]] struct Params { rows: f32; stride: f32; };
[[group(0), binding(0)]] var<storage_read_only> params: Params;
[[group(0), binding(1)]] var<storage_read_only> x: array<f32>;
[[group(0), binding(2)]] var<storage> out: array<f32>;
[[group(0), binding(3)]] var<workgroup> scratch: array<f32, 256>;

[[stage(compute), workgroup_size(256)]]
fn main([[global_invocation_id]] gid: vec3<u32>, [[workgroup_id]] wid: vec3<u32>, [[local_invocation_id]] lid: vec3<u32>) {
  let row = i32(wid.x);
  if (row >= i32(params.rows)) { return; }
  let tid = i32(lid.x);
  let base = row * i32(params.stride);
  var acc: f32 = 0.0;
  for (var i: i32 = tid; i < i32(params.stride); i = i + 256) {
    acc = acc + x[base + i];
  }
  scratch[tid] = acc;
  workgroupBarrier();
  for (var s: i32 = 128; s > 0; s = s / 2) {
    if (tid < s) {
      scratch[tid] = scratch[tid] + scratch[tid + s];
    }
    workgroupBarrier();
  }
  if (tid == 0) {
    out[row] = scratch[0];
  }
}
`

	if err := dev.RunCompute(reduceSumWGSL, map[int]gpu.Buffer{
		0: bufParams,
		1: bufX,
		2: bufOut,
	}, uint32(rows), 1, 1); err != nil {
		return nil, err
	}

	if err := dev.ReadBuffer(bufOut, out); err != nil {
		return nil, err
	}

	return out, nil
}

// reduceMaxRowsF32GPU computes row-wise max: out[i] = max(x[i*stride:(i+1)*stride]).
func reduceMaxRowsF32GPU(x []float32, rows, stride int) ([]float32, error) {
	dev, err := initGPU()
	if err != nil {
		return nil, err
	}

	out := make([]float32, rows)
	bufX, err := dev.CreateBuffer(len(x))
	if err != nil {
		return nil, err
	}
	defer bufX.Release()

	bufOut, err := dev.CreateBuffer(len(out))
	if err != nil {
		return nil, err
	}
	defer bufOut.Release()

	params := []float32{float32(rows), float32(stride)}
	bufParams, err := dev.CreateBuffer(2)
	if err != nil {
		return nil, err
	}
	defer bufParams.Release()
	if err := dev.WriteBuffer(bufParams, params); err != nil {
		return nil, err
	}
	if err := dev.WriteBuffer(bufX, x); err != nil {
		return nil, err
	}

	const reduceMaxWGSL = `
[[block]] struct Params { rows: f32; stride: f32; };
[[group(0), binding(0)]] var<storage_read_only> params: Params;
[[group(0), binding(1)]] var<storage_read_only> x: array<f32>;
[[group(0), binding(2)]] var<storage> out: array<f32>;
[[group(0), binding(3)]] var<workgroup> scratch: array<f32, 256>;

[[stage(compute), workgroup_size(256)]]
fn main([[global_invocation_id]] gid: vec3<u32>, [[workgroup_id]] wid: vec3<u32>, [[local_invocation_id]] lid: vec3<u32>) {
  let row = i32(wid.x);
  if (row >= i32(params.rows)) { return; }
  let tid = i32(lid.x);
  let base = row * i32(params.stride);
  var acc: f32 = -65504.0;
  for (var i: i32 = tid; i < i32(params.stride); i = i + 256) {
    let v = x[base + i];
    acc = max(acc, v);
  }
  scratch[tid] = acc;
  workgroupBarrier();
  for (var s: i32 = 128; s > 0; s = s / 2) {
    if (tid < s) {
      scratch[tid] = max(scratch[tid], scratch[tid + s]);
    }
    workgroupBarrier();
  }
  if (tid == 0) {
    out[row] = scratch[0];
  }
}
`

	if err := dev.RunCompute(reduceMaxWGSL, map[int]gpu.Buffer{
		0: bufParams,
		1: bufX,
		2: bufOut,
	}, uint32(rows), 1, 1); err != nil {
		return nil, err
	}

	if err := dev.ReadBuffer(bufOut, out); err != nil {
		return nil, err
	}

	return out, nil
}

// softmaxF32GPU computes row-wise softmax: out[i, j] = exp(x[i, j] - max_i) / sum_k exp(x[i, k] - max_i).
func softmaxF32GPU(x, out []float32, rows, cols int) error {
	dev, err := initGPU()
	if err != nil {
		return err
	}

	if len(x) != rows*cols || len(out) != rows*cols {
		return fmt.Errorf("tensor: softmaxF32GPU size mismatch: len(x)=%d len(out)=%d rows*cols=%d", len(x), len(out), rows*cols)
	}

	bufX, err := dev.CreateBuffer(len(x))
	if err != nil {
		return err
	}
	defer bufX.Release()

	bufOut, err := dev.CreateBuffer(len(out))
	if err != nil {
		return err
	}
	defer bufOut.Release()

	params := []float32{float32(rows), float32(cols)}
	bufParams, err := dev.CreateBuffer(2)
	if err != nil {
		return err
	}
	defer bufParams.Release()
	if err := dev.WriteBuffer(bufParams, params); err != nil {
		return err
	}
	if err := dev.WriteBuffer(bufX, x); err != nil {
		return err
	}

	const softmaxWGSL = `
[[block]] struct Params { rows: f32; cols: f32; };
[[group(0), binding(0)]] var<storage_read_only> params: Params;
[[group(0), binding(1)]] var<storage_read_only> x: array<f32>;
[[group(0), binding(2)]] var<storage> out: array<f32>;
[[group(0), binding(3)]] var<workgroup> scratch: array<f32, 256>;

[[stage(compute), workgroup_size(256)]]
fn main([[global_invocation_id]] gid: vec3<u32>, [[workgroup_id]] wid: vec3<u32>, [[local_invocation_id]] lid: vec3<u32>) {
  let row = i32(wid.x);
  if (row >= i32(params.rows)) { return; }
  let tid = i32(lid.x);
  let base = row * i32(params.cols);

  var maxV: f32 = -65504.0;
  for (var i: i32 = tid; i < i32(params.cols); i = i + 256) {
    maxV = max(maxV, x[base + i]);
  }
  scratch[tid] = maxV;
  workgroupBarrier();
  for (var s: i32 = 128; s > 0; s = s / 2) {
    if (tid < s) {
      scratch[tid] = max(scratch[tid], scratch[tid + s]);
    }
    workgroupBarrier();
  }
  maxV = scratch[0];
  workgroupBarrier();

  var sumV: f32 = 0.0;
  for (var i: i32 = tid; i < i32(params.cols); i = i + 256) {
    let e = exp(x[base + i] - maxV);
    scratch[tid] = e;
    out[base + i] = e;
    sumV = sumV + e;
  }
  scratch[tid] = sumV;
  workgroupBarrier();
  for (var s: i32 = 128; s > 0; s = s / 2) {
    if (tid < s) {
      scratch[tid] = scratch[tid] + scratch[tid + s];
    }
    workgroupBarrier();
  }
  sumV = scratch[0];

  for (var i: i32 = tid; i < i32(params.cols); i = i + 256) {
    out[base + i] = out[base + i] / sumV;
  }
}
`

	if err := dev.RunCompute(softmaxWGSL, map[int]gpu.Buffer{
		0: bufParams,
		1: bufX,
		2: bufOut,
	}, uint32(rows), 1, 1); err != nil {
		return err
	}

	return dev.ReadBuffer(bufOut, out)
}

// layerNormF32GPU normalizes each row: out = (x - mean) / sqrt(var + eps).
// Callers apply weight/bias on CPU afterward.
func layerNormF32GPU(x, out []float32, rows, cols int, eps float32) error {
	dev, err := initGPU()
	if err != nil {
		return err
	}

	if len(x) != rows*cols || len(out) != rows*cols {
		return fmt.Errorf("tensor: layerNormF32GPU size mismatch: len(x)=%d len(out)=%d rows*cols=%d", len(x), len(out), rows*cols)
	}

	bufX, err := dev.CreateBuffer(len(x))
	if err != nil {
		return err
	}
	defer bufX.Release()

	bufOut, err := dev.CreateBuffer(len(out))
	if err != nil {
		return err
	}
	defer bufOut.Release()

	params := []float32{float32(rows), float32(cols), eps}
	bufParams, err := dev.CreateBuffer(3)
	if err != nil {
		return err
	}
	defer bufParams.Release()
	if err := dev.WriteBuffer(bufParams, params); err != nil {
		return err
	}
	if err := dev.WriteBuffer(bufX, x); err != nil {
		return err
	}

	const layerNormWGSL = `
[[block]] struct Params { rows: f32; cols: f32; eps: f32; };
[[group(0), binding(0)]] var<storage_read_only> params: Params;
[[group(0), binding(1)]] var<storage_read_only> x: array<f32>;
[[group(0), binding(2)]] var<storage> out: array<f32>;
[[group(0), binding(3)]] var<workgroup> scratch: array<f32, 256>;

[[stage(compute), workgroup_size(256)]]
fn main([[global_invocation_id]] gid: vec3<u32>, [[workgroup_id]] wid: vec3<u32>, [[local_invocation_id]] lid: vec3<u32>) {
  let row = i32(wid.x);
  if (row >= i32(params.rows)) { return; }
  let tid = i32(lid.x);
  let base = row * i32(params.cols);

  var sumV: f32 = 0.0;
  for (var i: i32 = tid; i < i32(params.cols); i = i + 256) {
    sumV = sumV + x[base + i];
  }
  scratch[tid] = sumV;
  workgroupBarrier();
  for (var s: i32 = 128; s > 0; s = s / 2) {
    if (tid < s) {
      scratch[tid] = scratch[tid] + scratch[tid + s];
    }
    workgroupBarrier();
  }
  let mean = scratch[0] / i32(params.cols);
  workgroupBarrier();

  var varSum: f32 = 0.0;
  for (var i: i32 = tid; i < i32(params.cols); i = i + 256) {
    let d = x[base + i] - mean;
    varSum = varSum + d * d;
  }
  scratch[tid] = varSum;
  workgroupBarrier();
  for (var s: i32 = 128; s > 0; s = s / 2) {
    if (tid < s) {
      scratch[tid] = scratch[tid] + scratch[tid + s];
    }
    workgroupBarrier();
  }
  let variance = scratch[0] / i32(params.cols);
  let invStd = 1.0 / sqrt(variance + params.eps);
  workgroupBarrier();

  for (var i: i32 = tid; i < i32(params.cols); i = i + 256) {
    out[base + i] = (x[base + i] - mean) * invStd;
  }
}
`

	if err := dev.RunCompute(layerNormWGSL, map[int]gpu.Buffer{
		0: bufParams,
		1: bufX,
		2: bufOut,
	}, uint32(rows), 1, 1); err != nil {
		return err
	}

	return dev.ReadBuffer(bufOut, out)
}

// rmsNormF32GPU computes RMS normalization: out = x / sqrt(mean(x^2) + eps).
// Callers apply weight on CPU afterward.
func rmsNormF32GPU(x, out []float32, rows, cols int, eps float32) error {
	dev, err := initGPU()
	if err != nil {
		return err
	}

	if len(x) != rows*cols || len(out) != rows*cols {
		return fmt.Errorf("tensor: rmsNormF32GPU size mismatch: len(x)=%d len(out)=%d rows*cols=%d", len(x), len(out), rows*cols)
	}

	bufX, err := dev.CreateBuffer(len(x))
	if err != nil {
		return err
	}
	defer bufX.Release()

	bufOut, err := dev.CreateBuffer(len(out))
	if err != nil {
		return err
	}
	defer bufOut.Release()

	params := []float32{float32(rows), float32(cols), eps}
	bufParams, err := dev.CreateBuffer(3)
	if err != nil {
		return err
	}
	defer bufParams.Release()
	if err := dev.WriteBuffer(bufParams, params); err != nil {
		return err
	}
	if err := dev.WriteBuffer(bufX, x); err != nil {
		return err
	}

	const rmsNormWGSL = `
[[block]] struct Params { rows: f32; cols: f32; eps: f32; };
[[group(0), binding(0)]] var<storage_read_only> params: Params;
[[group(0), binding(1)]] var<storage_read_only> x: array<f32>;
[[group(0), binding(2)]] var<storage> out: array<f32>;
[[group(0), binding(3)]] var<workgroup> scratch: array<f32, 256>;

[[stage(compute), workgroup_size(256)]]
fn main([[global_invocation_id]] gid: vec3<u32>, [[workgroup_id]] wid: vec3<u32>, [[local_invocation_id]] lid: vec3<u32>) {
  let row = i32(wid.x);
  if (row >= i32(params.rows)) { return; }
  let tid = i32(lid.x);
  let base = row * i32(params.cols);

  var sumSq: f32 = 0.0;
  for (var i: i32 = tid; i < i32(params.cols); i = i + 256) {
    let v = x[base + i];
    sumSq = sumSq + v * v;
  }
  scratch[tid] = sumSq;
  workgroupBarrier();
  for (var s: i32 = 128; s > 0; s = s / 2) {
    if (tid < s) {
      scratch[tid] = scratch[tid] + scratch[tid + s];
    }
    workgroupBarrier();
  }
  let meanSq = scratch[0] / i32(params.cols);
  let invStd = 1.0 / sqrt(meanSq + params.eps);
  workgroupBarrier();

  for (var i: i32 = tid; i < i32(params.cols); i = i + 256) {
    out[base + i] = x[base + i] * invStd;
  }
}
`

	if err := dev.RunCompute(rmsNormWGSL, map[int]gpu.Buffer{
		0: bufParams,
		1: bufX,
		2: bufOut,
	}, uint32(rows), 1, 1); err != nil {
		return err
	}

	return dev.ReadBuffer(bufOut, out)
}

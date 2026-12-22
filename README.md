# tensitive

CPU tensor host library with SIMD kernels for amd64 (AVX2+FMA) and arm64
(NEON), plus portable Go fallbacks for wasm and other platforms. Zero-conf:
the right kernel is selected by build tags and runtime CPU detection, with no
caller-facing flags.

Used by fastSD, SDXS, PocketTTS, kNN-VC, Moonshine-STT, RWKV, and remagen
for shared tensor math across mobile, desktop, and WASM.

## Layout

```
tensitive/
├── tensible.go          # Root facade package — re-exports tensor API
├── go.mod               # module tensitive (go 1.22, golang.org/x/sys/cpu)
├── pkg/tensor/          # Tensor math library
│   ├── tensor.go        # Tensor struct (shape + data), constructors
│   ├── tensor_runtime.go# ParallelRange worker pool
│   ├── tensor_util.go   # ShapeElemCount, normalizeDim, computeStrides, PhiloxRNG, DiffusionStep, TopK
│   ├── tensor_axpy.go   # Axpy
│   ├── tensor_dot.go    # DotProduct
│   ├── tensor_gemm.go   # MatMulTransB, OuterProduct, Gemv, QuantizedMatMul, MatMulTernary
│   ├── tensor_nn_ops.go # Softmax, LayerNorm, MatMul (batched)
│   ├── tensor_nn_ext.go # GroupNorm, GEGLU, ParamFreeSigmoidAttn, LCMStep, ReLU, LeakyReLU, Silu, Mish, Sigmoid, Tanh, Softplus, SquaredReLU
│   ├── tensor_shape_ops.go # Narrow, Gather, Transpose, Concat, Pad, Roll, Shift, Flip, Reverse, OneHot
│   ├── tensor_conv2d.go # Conv2D_NHWC, UpsampleNearest2x, PixelShuffle2x
│   ├── tensor_conv1d.go # Conv1D, ConvTranspose1D
│   ├── tensor_pool.go   # MaxPool1D/3D, AvgPool1D/3D, AdaptiveAvgPool1D/2D, AdaptiveMaxPool2D, LpPool2D
│   ├── tensor_rwkv.go   # TokenShift, WKVDecay, WKV6, WKV7, HeadGroupNorm, SquaredReLU, SelectiveScan, LSTMCell, GRUCell
│   ├── tensor_axpy_amd64.go   //go:build amd64
│   ├── tensor_dot_amd64.go  //go:build amd64
│   ├── tensor_gemm_amd64.go //go:build amd64
│   ├── tensor_axpy_amd64.s  # AVX2 axpyF32AVX2 kernel
│   ├── tensor_dot_amd64.s   # AVX2 dotF32AVX2 kernel
│   ├── tensor_gemm_amd64.s  # AVX2 gemm4x4AVX2, gemm1x4AVX2 kernels
│   ├── tensor_axpy_arm64.go //go:build arm64
│   ├── tensor_dot_arm64.go  //go:build arm64
│   ├── tensor_gemm_arm64.go //go:build arm64
│   ├── tensor_axpy_arm64.s  # NEON axpyF32NEON kernel
│   ├── tensor_dot_arm64.s   # NEON dotF32NEON kernel
│   └── tensor_gemm_arm64.s  # NEON gemm4x4NEON, gemm1x4NEON kernels
├── pkg/safetensors/          # Read/write .safetensors checkpoints
├── pkg/binmap/               # mmap-friendly tensor archive (text header + binary blob)
├── pkg/gpu/                  # GPU compute interface (Device/Buffer) + wasm jailbreak + native stub
│   ├── gpu.go                # Device/Buffer interfaces
│   ├── gpu_js.go             //go:build js — wasm jailbreak via js(p, l, ...)
│   └── gpu_native.go         //go:build !js — native stub
├── pkg/unjail/               # WASM jailbreak helper (Go-side Jailbreak helper calling js import)
├── cmd/tensitive/            # `tensitive pack` CLI — safetensors → .binmap (int8/int4/f32)
├── www/                      # Caddyfile, app.html, loadWASM.js (verbatim jaclibc loader)
├── test/unit.sh              # Unit test harness
├── test/e2e.sh               # End-to-end test harness
├── spec.md                   # Aspirational target
├── BACKLOG.md                # Open gaps; stale entries are bugs
├── AGENTS.md                 # Local working rules
├── LICENSE                   # MIT
├── NOTICE                    # License notice
└── Dockerfile                # Multi-stage build (caddy builder, scratch output)
```

## Build

Requires Docker (per AGENTS.md: never pollute host Go caches).

```sh
# amd64 (host)
docker run --rm -v "$PWD":/src -w /src golang:1.22-alpine go build ./...

# arm64 cross-compile
docker run --rm -v "$PWD":/src -w /src golang:1.22-alpine \
  sh -c 'GOOS=linux GOARCH=arm64 go build ./...'

# wasm cross-compile
docker run --rm -v "$PWD":/src -w /src golang:1.22-alpine \
  sh -c 'GOOS=js GOARCH=wasm go build ./...'

# wasm via tinygo
docker run --rm -v "$PWD":/src -w /src --entrypoint tinygo \
  tinygo/tinygo:0.35.0 build -target=wasm ./pkg/tensor/

# test
docker run --rm -v "$PWD":/src -w /src golang:1.22-alpine go test ./...
```

### GPU / CPU build tags

| Tag | Meaning |
|-----|---------|
| (none) | Zero-conf: GPU probed lazily, CPU fallback |
| `nogpu` | CPU only — GPU probing returns `ErrGPUNotAvailable` |
| `nocpu` | GPU required — panics if no GPU device available |

```sh
# CPU only
docker run --rm -v "$PWD":/src -w /src golang:1.22-alpine \
  go build -tags nogpu ./...

# GPU required (no CPU fallback)
docker run --rm -v "$PWD":/src -w /src golang:1.22-alpine \
  go build -tags nocpu ./...
```

GPU acceleration on wasm uses the `unjail` jailbreak pattern (verbatim
`www/loadWASM.js`) to reach `navigator.gpu`. Native desktop/mobile GPU
requires a pure-Go WebGPU binding (gogpu/wgpu, cogentcore/webgpu) wired
behind a `//go:build !js` file — no CGO, no `wgpu_native` binary.

## Pack a checkpoint

```sh
go run ./cmd/tensitive pack model.safetensors model.binmap      # int8 (default)
go run ./cmd/tensitive pack model.safetensors model.binmap f32  # float32
go run ./cmd/tensitive pack model.safetensors model.binmap int4 # int4 packed
```

Load back in Go:

```go
f, err := binmap.OpenFile("model.binmap")
// f.Float32("layer1.weight") — dequantizes via per-channel scales
```

## WASM

Serving uses the verbatim `jaclibc/web/loadWASM.js` jailbreak loader: it
exposes `js(p, l, ...args)` which reads JS source from WASM linear memory and
evals it with the WASM instance as `this`. Go code reaches WebGPU/fetch/DOM
via `unjail.Jailbreak("navigator.gpu...")` — no `wasm_exec.js`, no
`globalThis` access from inside WASM.

```html
<script src="/wasm_exec.js"></script>
<script src="/wasm"></script> <!-- loadWASM.js -->
```

See `www/Caddyfile`, `www/app.html`, `www/loadWASM.js`.

## Platforms

| Target | Build tag | Kernels |
|---|---|---|
| amd64 | `amd64` | AVX2+FMA assembly (axpy, dot, gemm) |
| arm64 | `arm64` | NEON assembly (axpy, dot, gemm) |
| wasm / other | `!amd64 && !arm64` | portable Go loops |

tinygo builds wasm too (no `.s` assembly support, uses Go fallbacks).

## License

MIT. See LICENSE and NOTICE.

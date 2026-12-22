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
├── tensitive.go          # root facade package
├── go.mod                # module tensitive (go 1.22, golang.org/x/sys/cpu)
├── pkg/tensor/           # tensor math: Axpy, DotProduct, MatMulTransB,
│                         # Softmax, LayerNorm, MatMul, layout ops, Conv2D,
│                         # attention masking, RWKV ops, GroupNorm, GEGLU
│                         │   ├── tensor_conv2d.go   (Conv2D_NHWC, UpsampleNearest2x, PixelShuffle2x)
│                         │   ├── tensor_attn_mask.go (BuildMaskPyramid, ScaledDotProductAttn, RegionalCrossAttn8)
│                         │   ├── tensor_nn_ext.go    (GroupNorm, GEGLU, ParamFreeSigmoidAttn, LCMStep)
│                         │   └── tensor_rwkv.go      (TokenShift, WKVDecay, WKV6/WKV7, HeadGroupNorm, SquaredReLU)
├── pkg/safetensors/      # read/write .safetensors checkpoints
├── pkg/binmap/           # mmap-friendly tensor archive (text header + blob)
├── pkg/unjail/           # WASM jailbreak: js(ptr, len) import for WebGPU
├── cmd/tensitive/        # `tensitive pack` CLI: safetensors -> .binmap
├── www/                  # Caddyfile, app.html, loadWASM.js (verbatim jaclibc)
├── spec.md               # aspirational target
├── BACKLOG.md            # open gaps
└── AGENTS.md             # local working rules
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

```sh
# CPU only
docker run --rm -v "$PWD":/src -w /src golang:1.22-alpine \
  go build -tags nogpu ./...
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
|--------|-----------|---------|
| amd64 | `amd64` | AVX2+FMA assembly (axpy, dot, gemm) |
| arm64 | `arm64` | NEON assembly (axpy, dot, gemm) |
| wasm / other | `!amd64 && !arm64` | portable Go loops |

tinygo builds wasm too (no `.s` assembly support, uses Go fallbacks).

## License

MIT. See LICENSE and NOTICE.

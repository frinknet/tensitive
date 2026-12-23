# tensitive

Unified tensor math library for hosting AI in golang. many primatives.

## Layout

```
tensitive/
├── tensitive.go          # Root facade package — re-exports tensor API
├── go.mod               # module tensitive (go 1.22, golang.org/x/sys/cpu)
├── build.sh             # build helper
├── pkg/tensor/          # Tensor math library
│   ├── tensor_tensor.go   # Tensor struct (shape + data), constructors
│   ├── tensor_runtime.go  # ParallelRange worker pool
│   ├── tensor_util.go     # ShapeElemCount, normalizeDim, computeStrides, PhiloxRNG, DiffusionStep, TopK
│   ├── tensor_axpy.go     # Axpy
│   ├── tensor_dot.go      # DotProduct
│   ├── tensor_gemm.go     # MatMulTransB, OuterProduct, Gemv, QuantizedMatMul, MatMulTernary
│   ├── tensor_nn_ops.go   # Softmax, LayerNorm, MatMul (batched)
│   ├── tensor_nn_ext.go   # GroupNorm, GEGLU, ParamFreeSigmoidAttn, LCMStep, ReLU, LeakyReLU, Silu, Mish, Sigmoid, Tanh, Softplus, SquaredReLU
│   ├── tensor_shape_ops.go # Narrow, Gather, Transpose, Concat, Pad, Roll, Shift, Flip, Reverse, OneHot
│   ├── tensor_conv2d.go   # Conv2D_NHWC, UpsampleNearest2x, PixelShuffle2x, DepthwiseConv2D, ConvTranspose2D, AvgPool2D, MaxPool2D, InterpolateBilinear
│   ├── tensor_conv1d.go   # Conv1D, ConvTranspose1D
│   ├── tensor_pool.go     # MaxPool1D/3D, AvgPool1D/3D, AdaptiveAvgPool1D/2D, AdaptiveMaxPool2D, LpPool2D
│   ├── tensor_recurrent.go # TokenShift, WKVDecay, WKV6, WKV7, HeadGroupNorm, SquaredReLU, SelectiveScan, LSTMCell, GRUCell
│   ├── tensor_quant.go    # QuantizeSymmetric/Affine, DequantizeSymmetric/Affine, Requantize (INT8), QuantizeSymmetricINT4/DequantizeINT4 (INT4 block-packed), Encode/Decode (FP8 E4M3/E5M2, FP16, BF16), IsFiniteScale
│   ├── tensor_signal.go   # FFT/IFFT (radix-2 Cooley-Tukey), STFT/ISTFT, HannWindow, HzToMel/MelToHz, MelFilterbank, LogMelSpectrogram, ResamplePolyphase, PreEmphasis/DeEmphasis
│   ├── tensor_interp.go   # InterpolateNearest1D/Linear1D/Bilinear2D/Bicubic2D, AreaInterpolation1D, GridSample2D, ROIAlign2D
│   ├── tensor_decoding.go # MultinomialSample, TopP, CTCGreedyDecode, BeamSearchStep, BeamCandidate
│   ├── tensor_cv.go       # ColorConvert (RGB/BGR/HSV/YCbCr/Grayscale), NMS (Non-Maximum Suppression), Detection, Argsort, RadixSort, QuaternionToRotMat, Covariance3D, OpticalFlowWarp
│   ├── tensor_conv3d.go   # Conv3D, CausalConv3D, ConvTranspose3D, DeformableConv2D (NDHWC)
│   ├── tensor_activations.go # ReLU6, PReLU, ELU, CELU, SELU, SwiGLU, ReGLU, BilinearGLU, Snake, SnakeBeta
│   ├── tensor_norms.go    # RMSNorm, InstanceNorm, BatchNorm, AdaLN, AdaGN, L2Norm, LpNorm, WeightNorm
│   ├── tensor_posemb.go   # SinusoidalPosEmbed/Tensor, FourierFeatures, RoPE2DAxial, RoPE3D
│   ├── tensor_reduce.go   # Sum, Prod, Mean, Var, Std, Max, Min, ArgMax, ArgMin, All, Any, CountNonZero, LogSumExp, CumSum, CumProd, Diff
│   ├── tensor_shape.go    # View, Flatten, Squeeze, Unsqueeze, Permute, BroadcastTo, Expand, Repeat, Tile, Slice, GatherND, IndexSelect, Scatter, ScatterAdd, ScatterMax, MaskedFill, MaskedSelect, NonZero, Diag, Triu, Tril, Eye, Trace
│   ├── tensor_broadcast.go # BroadcastAdd, BroadcastMul
│   ├── tensor_concat.go   # Concat
│   ├── tensor_attn_mask.go # attention masks
│   ├── tensor_gpu.go      # GPU tensor ops
│   ├── tensor_gpu_stub.go # GPU stub
│   ├── tensor_dot_noasm.go  //go:build !amd64 && !arm64
│   ├── tensor_gemm_noarm64.go //go:build !arm64
│   ├── tensor_axpy_noamd64.go //go:build !amd64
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
│   ├── tensor_gemm_arm64.s  # NEON gemm4x4NEON, gemm1x4NEON kernels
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

---

# Tensor API Reference

All functions below live in package `tensor` (`pkg/tensor/`). The `Tensor`
type holds `shape []int64` and `data []float32`. Most ops return `(*Tensor,
error)` and never mutate their inputs.

## Tensor construction & metadata

```go
type Tensor struct {
    shape []int64
    data  []float32
}

func NewTensor(data []float32, shape []int64) (*Tensor, error)
func NewOwned(data []float32, shape []int64) *Tensor  // no copy, caller retains ownership
func Zeros(shape []int64) (*Tensor, error)
func Full(shape []int64, value float32) (*Tensor, error)

func (t *Tensor) Shape() []int64        // copy of shape
func (t *Tensor) Data() []float32       // copy of data
func (t *Tensor) RawData() []float32    // underlying slice (read-only)
func (t *Tensor) ElemCount() int
func (t *Tensor) Rank() int
func (t *Tensor) Clone() *Tensor        // deep copy
func (t *Tensor) Reshape(shape []int64) (*Tensor, error)  // shares backing data
```

## Quantization (`tensor_quant.go`)

Symmetric and affine INT8 quantization, block-packed INT4 (Q4_0), and FP8/FP16/BF16 codecs.

```go
// INT8 symmetric: q = clamp(round(x / (maxAbs/127)), -127, 127)
func QuantizeSymmetric(data []float32) (q []int8, scale float32, err error)
func DequantizeSymmetric(q []int8, scale float32) []float32

// INT8 affine: scale=(max-min)/255, zeroPoint so min maps to -128
func QuantizeAffine(data []float32) (q []int8, scale float32, zeroPoint int32, err error)
func DequantizeAffine(q []int8, scale float32, zeroPoint int32) []float32

// Re-scale int8 from one scale to another
func Requantize(q []int8, fromScale, toScale float32) []int8

// INT4 block-packed (Q4_0): blockSize elements per block, one FP16 scale per block
// Two 4-bit values packed per byte. Tail padded to block boundary decodes to 0.
func QuantizeSymmetricINT4(data []float32, blockSize int) (blocks []byte, scales []uint16, err error)
func DequantizeINT4(blocks []byte, scales []uint16, blockSize int) ([]float32, error)

// IEEE binary16 / bfloat16 codecs
func EncodeFP16(data []float32) []uint16
func DecodeFP16(b []uint16) []float32
func EncodeBF16(data []float32) []uint16
func DecodeBF16(b []uint16) []float32

// FP8 E4M3 / E5M2 codecs
func EncodeFP8E4M3(data []float32) []byte
func DecodeFP8E4M3(b []byte) []float32
func EncodeFP8E5M2(data []float32) []byte
func DecodeFP8E5M2(b []byte) []float32

// Guard against NaN/Inf/non-positive scales
func IsFiniteScale(scale float32) error
```

Constants: `Q4BlockSize = 32`.

## Signal processing (`tensor_signal.go`)

Radix-2 Cooley-Tukey FFT (zero-padded to next power of two), STFT/ISTFT with
Hann windowing, mel filterbank, log-mel spectrogram, polyphase resampling, and
pre-emphasis filters.

```go
// FFT / IFFT
func FFT(x []float32) []complex64          // zero-padded to next pow2
func IFFT(X []complex64) []float32         // inverse with 1/n normalization
func FFTMag(x []float32) []float32         // magnitude spectrum

// Window
func HannWindow(n int) []float32

// STFT / ISTFT
func STFT(x []float32, frame, hop, nfft int) ([][]complex64, error)   // one-sided spectrum
func STFTMag(x []float32, frame, hop, nfft int) ([][]float32, error)  // magnitude spectrogram
func ISTFT(stft [][]complex64, hop int) []float32                      // overlap-add reconstruction

// Mel scale
func HzToMel(f float32) float32
func MelToHz(m float32) float32
func MelFilterbank(nMels int, nFFT, sampleRate int, fmin, fmax float32) ([][]float32, error)

// Log-mel spectrogram: STFT -> power -> mel -> log(max(S, floor))
func LogMelSpectrogram(x []float32, sampleRate, nFFT, hop, nMels int, fmin, fmax, floor float32) ([][]float32, error)

// Polyphase rational resampling (windowed-sinc FIR)
func ResamplePolyphase(x []float32, up, down int) ([]float32, error)

// First-order pre-emphasis / de-emphasis
func PreEmphasis(x []float32, coeff float32) []float32   // y[n] = x[n] - coeff*x[n-1]
func DeEmphasis(x []float32, coeff float32) []float32    // y[n] = x[n] + coeff*y[n-1]
```

## Interpolation & sampling (`tensor_interp.go`)

```go
// 1D interpolation
func InterpolateNearest1D(x *Tensor, pos []float32) ([]float32, error)
func InterpolateLinear1D(x *Tensor, pos []float32) ([]float32, error)
func AreaInterpolation1D(x *Tensor, pos []float32, window int) ([]float32, error)  // odd window

// 2D bilinear on NHWC tensor. pos is [N, num_pts, 2] with (y, x) coords, clamped.
func InterpolateBilinear2D(x *Tensor, pos []float32) ([][]float32, error)
func InterpolateBicubic2D(x *Tensor, pos []float32) ([][]float32, error)  // falls back to bilinear

// Grid sample: grid in [-1, 1] normalized coords, bilinear sampling
func GridSample2D(x *Tensor, grid []float32) ([][]float32, error)

// ROI align: rois is [num_rois, 4] with (y1, x1, y2, x2); sample_mode "avg" or "max"
func ROIAlign2D(x *Tensor, rois [][]float32, pooledH, pooledW int, sampleMode string) ([][]float32, error)
```

## Decoding (`tensor_decoding.go`)

```go
// Multinomial sampling from a categorical distribution (CDF + binary search)
func MultinomialSample(probs []float32, numSamples int) ([]int, error)

// Nucleus (top-p) sampling mask + renormalize
func TopP(probs []float32, topP float32) []float32

// CTC greedy decode: argmax per timestep, remove blanks, collapse repeats
func CTCGreedyDecode(logits *Tensor, blank int) ([]int, error)

// Beam search step: extend candidates, keep top `beams`
type BeamCandidate struct {
    prefix []int
    score  float32
}
func BeamSearchStep(probs *Tensor, beams int, prev []BeamCandidate) ([]BeamCandidate, error)
```

## Computer vision (`tensor_cv.go`)

```go
// Color spaces: RGB, BGR, HSV, YCbCr, Grayscale
type ColorSpace int
const (RGB; BGR; HSV; YCbCr; Grayscale)
func ColorConvert(x *Tensor, src, dst ColorSpace) (*Tensor, error)

// Non-maximum suppression. dets[i] = {X1,Y1,X2,Y2,Score,Class}.
// Suppresses boxes with IoU > threshold within the same class.
type Detection struct{ X1, Y1, X2, Y2, Score float32; Class int }
func NMS(dets []Detection, iouThresh float32) []int

// Sorting
func Argsort(vals []float32) []int                          // stable argsort (indices)
func RadixSort(vals []float32)                               // in-place LSD radix sort, handles negatives

// 3D geometry
func QuaternionToRotMat(q []float32) ([]float32, error)   // [w,x,y,z] -> 3x3 row-major
func Covariance3D(pts []float32) ([]float32, error)        // [N,3] -> 3x3 row-major

// Optical flow warp: bilinear sample img at (y+dy, x+dx) per pixel
func OpticalFlowWarp(img, flow *Tensor) (*Tensor, error)   // flow is [N,H,W,2]
```

## 3D convolution (`tensor_conv3d.go`)

NDHWC layout.

```go
func Conv3D(x, weight, bias *Tensor, sd, sh, sw, pd, ph, pw int) (*Tensor, error)
func CausalConv3D(x, weight, bias *Tensor, sd, sh, sw, pd, ph, pw int) (*Tensor, error)  // causal depth padding
func ConvTranspose3D(x, weight, bias *Tensor, sd, sh, sw, pd, ph, pw int) (*Tensor, error)
func DeformableConv2D(x, offset, weight, bias *Tensor, kh, kw, sh, sw, ph, pw int) (*Tensor, error)
```

## Activations (`tensor_activations.go`)

All operate element-wise along the last dimension unless noted. Return `(*Tensor, error)`.

```go
func ReLU6(x *Tensor) (*Tensor, error)                  // min(max(0,x), 6)
func PReLU(x, alpha *Tensor) (*Tensor, error)           // max(0,x) + alpha*min(0,x); alpha scalar or per-channel
func ELU(x *Tensor, alpha float32) (*Tensor, error)     // x if x>0 else alpha*(exp(x)-1)
func CELU(x *Tensor, alpha float32) (*Tensor, error)    // max(0,x) + alpha*(exp(x/alpha)-1)
func SELU(x *Tensor) (*Tensor, error)                   // scale*(x if x>0 else alpha*(exp(x)-1))
func SwiGLU(x *Tensor) (*Tensor, error)                 // SiLU(gate)*value, last dim split in half
func ReGLU(x *Tensor) (*Tensor, error)                  // ReLU(gate)*value, last dim split in half
func BilinearGLU(x *Tensor) (*Tensor, error)            // gate*value, last dim split in half
func Snake(x *Tensor, a float32) (*Tensor, error)       // x + (1/a)*sin^2(a*x)
func SnakeBeta(x *Tensor, a, b float32) (*Tensor, error)// x + (1/a)*sin^2(a*x+b)
```

## Normalization (`tensor_norms.go`)

```go
func RMSNorm(x, weight *Tensor, eps float32) (*Tensor, error)        // x * w / sqrt(mean(x^2)+eps)
func InstanceNorm(x, weight, bias *Tensor, eps float32) (*Tensor, error)  // per-instance per-channel
func BatchNorm(x, weight, bias *Tensor, eps float32) (*Tensor, error) // per-channel over batch+spatial
func AdaLN(x, gamma, beta *Tensor, eps float32) (*Tensor, error)     // (1+gamma)*LN(x) + beta
func AdaGN(x, gamma, beta *Tensor, numGroups int, eps float32) (*Tensor, error)  // adaptive group norm
func L2Norm(x *Tensor, eps float32) (*Tensor, error)                 // x / max(||x||_2, eps)
func LpNorm(x *Tensor, p float32, eps float32) (*Tensor, error)      // x / max(||x||_p, eps)
func WeightNorm(x, scale *Tensor) (*Tensor, error)                   // (x/||x||) * scale
```

## Positional embeddings (`tensor_posemb.go`)

```go
// 1D sinusoidal: PE[pos, 2i]=sin(pos/10000^(2i/d)), PE[pos, 2i+1]=cos(...)
func SinusoidalPosEmbed(positions []int, dim int) ([][]float32, error)
func SinusoidalPosEmbedTensor(positions []int, dim int) (*Tensor, error)

// Random Fourier features: cos(2*pi*(W@x + b))
func FourierFeatures(x *Tensor, weight, bias *Tensor) (*Tensor, error)

// RoPE 2D axial: separate RoPE on H and W dims, C split in half
func RoPE2DAxial(x *Tensor, hPos, wPos []float32, theta float32) (*Tensor, error)

// RoPE 3D: RoPE on D, H, W dims, C split in thirds (C divisible by 6)
func RoPE3D(x *Tensor, dPos, hPos, wPos []float32, theta float32) (*Tensor, error)
```

## Reductions (`tensor_reduce.go`)

All reduce along the last dimension; output shape drops that dim (except CumSum/CumProd which keep shape, Diff which reduces last dim by 1).

```go
func Sum(x *Tensor) (*Tensor, error)
func Prod(x *Tensor) (*Tensor, error)
func Mean(x *Tensor) (*Tensor, error)
func Var(x *Tensor) (*Tensor, error)
func Std(x *Tensor) (*Tensor, error)
func Max(x *Tensor) (*Tensor, error)
func Min(x *Tensor) (*Tensor, error)
func ArgMax(x *Tensor) (*Tensor, error)   // index as float32
func ArgMin(x *Tensor) (*Tensor, error)   // index as float32
func All(x *Tensor) (*Tensor, error)      // 1 if all non-zero along last dim
func Any(x *Tensor) (*Tensor, error)      // 1 if any non-zero along last dim
func CountNonZero(x *Tensor) (*Tensor, error)
func LogSumExp(x *Tensor) (*Tensor, error)  // numerically stable
func CumSum(x *Tensor) (*Tensor, error)     // keeps shape
func CumProd(x *Tensor) (*Tensor, error)    // keeps shape
func Diff(x *Tensor) (*Tensor, error)       // x[i+1]-x[i]; last dim must be >= 2
```

## Shape manipulation (`tensor_shape.go`)

```go
// View: same data, new shape (element count must match)
func View(t *Tensor, shape []int64) (*Tensor, error)

// Flatten: collapse all dims to one
func Flatten(t *Tensor) (*Tensor, error)

// Squeeze: remove size-1 dims (all if dims==nil, else listed dims)
func Squeeze(t *Tensor, dims []int) (*Tensor, error)

// Unsqueeze: insert size-1 dim at position
func Unsqueeze(t *Tensor, dim int) (*Tensor, error)

// Permute: reorder dims
func Permute(t *Tensor, dims []int) (*Tensor, error)

// BroadcastTo: right-aligned broadcast to target shape
func BroadcastTo(x *Tensor, shape []int64) (*Tensor, error)
func Expand(x *Tensor, shape []int64) (*Tensor, error)   // alias

// Repeat / Tile: repeat each dim by the given multiples
func Repeat(x *Tensor, repeats []int64) (*Tensor, error)
func Tile(x *Tensor, multiples []int64) (*Tensor, error)

// Slice: start/end/step per dim (negative indices clamp, negative steps supported)
func Slice(x *Tensor, starts, ends, steps []int64) (*Tensor, error)

// GatherND: n-dimensional indices [..., n] -> gather slices
func GatherND(x *Tensor, indices *Tensor) (*Tensor, error)

// IndexSelect: select indices along dim
func IndexSelect(x *Tensor, dim int, indices []int64) (*Tensor, error)

// Scatter / ScatterAdd / ScatterMax: write/add/max values at indices along dim
func Scatter(x *Tensor, dim int, indices []int64, values []float32) (*Tensor, error)
func ScatterAdd(x *Tensor, dim int, indices []int64, values []float32) (*Tensor, error)
func ScatterMax(x *Tensor, dim int, indices []int64, values []float32) (*Tensor, error)

// MaskedFill: fill where mask != 0 with value
func MaskedFill(x *Tensor, mask *Tensor, value float32) (*Tensor, error)

// MaskedSelect: return flattened values where mask != 0
func MaskedSelect(x *Tensor, mask *Tensor) ([]float32, error)

// NonZero: indices of non-zero elements as [numNonZero, rank]
func NonZero(x *Tensor) (*Tensor, error)

// Diag: 1D->2D diagonal matrix, or 2D->1D diagonal extraction
func Diag(x *Tensor) (*Tensor, error)

// Triu / Tril: upper/lower triangular part (2D), k=0 keeps main diagonal
func Triu(x *Tensor, k int64) (*Tensor, error)
func Tril(x *Tensor, k int64) (*Tensor, error)

// Eye: n x m identity
func Eye(n, m int64) *Tensor

// Trace: sum of diagonal (2D square)
func Trace(x *Tensor) (float32, error)
```

## Testing

```sh
# Full harness (default, nogpu, nocpu builds)
sh test/unit.sh

# Direct
docker run --rm -v "$PWD":/src -w /src -v caddy-sf-mod:/mod -e GOCACHE=/mod/gocache \
  golang:1.22-alpine go test ./... -count=1
```

## License

MIT. See LICENSE and NOTICE.

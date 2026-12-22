# `tensitive` Specification (`SPEC.md`)

**Position:** Build `tensitive` as a single-package, zero-dependency (except `golang.org/x/sys/cpu` on `amd64`/`arm64`) CPU tensor host library with a flat `Backend` function-table dispatch, explicit arena/view contracts, canonical 64-byte-aligned layouts, and block-packed `INT4` hooks so RWKV, Pocket-TTS, Moonshine-STT, kNN-VC, and `remagen` share one core across mobile, desktop, and WASM.

* **Migration rule:** Prune the 12 per-op fallback/hook files from `pkg/tensor` immediately; keep the existing `.s` leaves as initial `f32` implementations behind one `activeBackend` value.
* **Memory & quant contract:** Keep `INT4` out of `View.DType` as a block-packed `[]byte` payload (`Q4Block`) with explicit `LittleEndian` scales/offsets; unpack or dot inside short arena panels rather than multiplying ISA-native `int4` GEMM paths.

---

## 1. Target Matrix & Build Tags

| Target | Build Tag | Runtime Detection | Leaf Kernels |
| --- | --- | --- | --- |
| Desktop / Server x86-64 | `//go:build amd64` | `cpu.X86.HasAVX2 && cpu.X86.HasFMA` (plus optional AVX-VNNI hook) | AVX2+FMA `f32`; panel unpack/dot for `q4`; scalar/generic fallback when false |
| Mobile / Apple Silicon | `//go:build arm64` | NEON baseline; optional dot-prod/SDOT hook | NEON `f32`; panel unpack/dot for `q4`; generic fallback on small/unaligned tails |
| WASM / Other CPUs | `//go:build !amd64 && !arm64` | None | Unrolled Go loops (BCE-guarded) |

* Eliminate `noamd64`, `noasm`, and `noarm64` per-op files completely.
* Every `//go:noescape` assembly symbol must have bounds/non-empty guards in its Go wrapper before taking `&slice[0]`.

---

## 2. Package Layout

```text
tensitive/
├── SPEC.md
├── tensor.go              # DType, Strided view, Arena/Into helpers, shape/stride math
├── quant_q4.go            # Q4Block layout, LittleEndian header/scale codec, panel unpackers
├── backend.go             # Backend struct, activeBackend, init() CPU selection
├── backend_amd64.go       # //go:build amd64 dispatch wiring
├── backend_arm64.go       # //go:build arm64 dispatch wiring
├── backend_generic.go     # //go:build !amd64 && !arm64 dispatch wiring
├── kernels_amd64.s        # ABI0 stubs (axpy, dot, gemm4x4, gemm1x4; later conv/int8/q4)
├── kernels_arm64.s        # ABI0 stubs (axpy, dot, gemm4x4, gemm1x4; later conv/int8/q4)
├── ops_blas.go            # AxpyInto, Dot, GemmTransBInto, GemvInto
├── ops_nn.go              # SoftmaxInto, LayerNormInto, LinearInto, MatMulInto
├── ops_layout.go          # NarrowView, TransposeInto, ConcatInto, BroadcastBinaryInto
├── ops_conv_quant.go      # Canonical 64B NHWC Conv2d/Conv1d + FP16/INT8/INT4 hooks
├── parallel.go            # Optional worker range helper (disabled/bypassed for small/batch-1)
└── tensor_test.go         # Parity tests (amd64/arm64/generic), fuzzing, edge/empty slices

```

---

## 3. Data Model, Alignment, & Endianness

* **Views over copies:** `View` holds `DType` (`F32`, `F16`, `I8`), `Shape []int64`, `Strides []int64`, and a typed slice (`[]float32`, `[]uint16`, `[]int8`) backed by heap or mmap/arena memory.
* **Canonical packing (`remagen` / `.binpack`):** Store weights in flat, 64-byte-aligned NHWC (`[OutC, KH, KW, InC]`) without ISA-specific tile swizzling; serialize headers/scales/vectors with `encoding/binary.LittleEndian`.
* **Overflow safety:** Compute element counts and byte offsets with division-before-multiply guards (`int64` / `uint64`) so malformed shapes error instead of wrapping.

---

## 4. Packed `INT4` Block Layout & Metadata

* **Block granularity:** Fixed `BlockSize = 32` (or `64` for large `InC` channels) elements per block; tail elements pad to block boundaries with zeroed nibbles and are masked out at dot/unpack time.
* **Nibble packing:** Two signed/offset 4-bit values per byte (`lo = b & 0x0F`, `hi = b >> 4`, symmetric `[-8, 7]` or asymmetric `[0, 15]` minus zero-point), stored contiguously in row/channel order so `InC` panel reads stay sequential.
* **Endian-safe block metadata (`encoding/binary.LittleEndian`):**
* **Symmetric (`Q4_0`):** `scale uint16` (IEEE FP16 bits, little-endian) + `qs [BlockSize/2]byte` (18 bytes at block 32; pad table rows to 64-byte boundaries in `.binpack` when DMA/mmap alignment matters).
* **Asymmetric (`Q4_1`):** `scale uint16` (FP16 LE) + `minOrZero uint16` (FP16 LE) + `qs [BlockSize/2]byte`.
* **Table header (`.binpack` / `.rcast`):** `magic[8]` (`"TENSQ4\x00\x00"`), `version uint32`, `blockSize uint32`, `mode uint32` (`0=sym`, `1=asym`), `blockCount uint64`, `dataOffset uint64`—all explicit `LittleEndian`.



---

## 5. Primitive & Backend Contract

Keep ISA dispatch on leaf math, panel unpack, and block-dot primitives; compose model-level ops in Go:

* **Vector / BLAS:** `AxpyF32(dst, src []float32, alpha float32)`, `DotF32(a, b []float32) float32`, `GemmTransBF32(c []float32, ldc int, a, b []float32, m, n, k int)`.
* **Quantized `INT4` / `Backend` hooks:**
* `UnpackQ4ToI8(dst []int8, blocks []byte, blockSize int, sym bool)` — widens packed nibbles into a 64-byte-aligned scratch panel for `INT8` dot/GEMM reuse.
* `UnpackQ4ToF32(dst []float32, blocks []byte, blockSize int, sym bool)` — dequantizes a block slice into a caller arena panel for `DotF32` / `GemmTransBF32` or WASM fallback.
* `DotQ4F32(qBlocks []byte, blockSize int, sym bool, x []float32) float32` — fused block-scale + dot path for batch-1 RWKV/Pocket-TTS/Moonshine-STT weight streaming without materializing a full `f32` tensor.


* **Reductions & norms:** `ReduceMaxSumF32(x []float32) (maxVal, sumExp float32)` and squared-norm helpers for kNN-VC cosine/L2 scoring.
* **Layout & broadcast:** Fast-path contiguous copies for last-dim `Narrow` and `[B,T,H,D] <-> [B,H,T,D]` transposes; odometer/stride-aware binary loops without per-element closure allocations.
* **Engine hooks (staged):**
* **RWKV / Pocket-TTS / Moonshine-STT:** `DotQ4F32` / batch-1 `Gemv`, causal conv1d windows, `LayerNormInto`, `SoftmaxInto`.
* **kNN-VC:** Normed dot/distance kernels and index `GatherInto`.
* **`remagen`:** 64B-aligned NHWC `Conv2d` (`INT8`/`FP16` primary; `Q4` panel unpack for cold weights) and tiled upscale/mask helpers.



---

## 6. Execution & Verification Rules

* **Zero-copy invariants:** `Into` variants write strictly into caller-provided slices and document aliasing rules; allocating wrappers (`Zeros`, `Clone`, `Softmax`, `Linear`) delegate directly to `Into`.
* **Parallelism gate:** Keep `ParallelRange` opt-in with explicit FMA/row thresholds; autoregressive batch-1 and tiny `remagen` tiles stay single-threaded.
* **Parity suite:** Every architecture build must pass differential tests against the generic reference within tolerances for `f32`, `f16` round-trips, `int8` scales, `q4` sym/asym blocks (including non-multiple-of-block-size tails and `NaN`/`Inf` scale guards), and empty/zero-length views.

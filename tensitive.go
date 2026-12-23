// Package tensitive is a CPU tensor host library with SIMD kernels for
// amd64 (AVX2+FMA) and arm64 (NEON), plus portable Go fallbacks for wasm
// and other platforms. It is zero-config: the right kernel is selected by
// build tags and runtime CPU detection, with no caller-facing flags.
package tensitive

import "github.com/frinknet/tensitive/pkg/tensor"

// Tensor is a dense, row-major float32 tensor.
type Tensor = tensor.Tensor

// NewTensor creates a tensor from data and shape, validating the length.
func NewTensor(data []float32, shape []int64) (*Tensor, error) {
	return tensor.NewTensor(data, shape)
}

// NewOwned creates a tensor taking ownership of data and shape (no copy).
func NewOwned(data []float32, shape []int64) *Tensor {
	return tensor.NewOwned(data, shape)
}

// Zeros creates a zero-initialized tensor.
func Zeros(shape []int64) (*Tensor, error) {
	return tensor.Zeros(shape)
}

// Full creates a tensor filled with value.
func Full(shape []int64, value float32) (*Tensor, error) {
	return tensor.Full(shape, value)
}

// Axpy computes dst += alpha * src element-wise (shorter length wins).
func Axpy(dst []float32, alpha float32, src []float32) {
	tensor.Axpy(dst, alpha, src)
}

// DotProduct returns the dot product of a and b (equal length).
func DotProduct(a, b []float32) float32 {
	return tensor.DotProduct(a, b)
}

// MatMulTransB computes c[i*ldc+j] = dot(a[i*k:], b[j*k:]) row-major.
func MatMulTransB(c []float32, ldc int, a, b []float32, m, n, k int) {
	tensor.MatMulTransB(c, ldc, a, b, m, n, k)
}

// MatMul performs batched matrix multiplication with broadcasting.
func MatMul(a, b *Tensor) (*Tensor, error) {
	return tensor.MatMul(a, b)
}

// Softmax applies softmax along dim.
func Softmax(x *Tensor, dim int) (*Tensor, error) {
	return tensor.Softmax(x, dim)
}

// LayerNorm normalizes the last dimension with optional weight/bias.
func LayerNorm(x, weight, bias *Tensor, eps float32) (*Tensor, error) {
	return tensor.LayerNorm(x, weight, bias, eps)
}

// BroadcastAdd performs element-wise add with NumPy-style broadcasting.
func BroadcastAdd(a, b *Tensor) (*Tensor, error) {
	return tensor.BroadcastAdd(a, b)
}

// BroadcastMul performs element-wise multiply with NumPy-style broadcasting.
func BroadcastMul(a, b *Tensor) (*Tensor, error) {
	return tensor.BroadcastMul(a, b)
}

// Concat concatenates tensors along dim.
func Concat(tensors []*Tensor, dim int) (*Tensor, error) {
	return tensor.Concat(tensors, dim)
}

// Narrow slices the tensor along a single dimension.
func Narrow(t *Tensor, dim int, start, length int64) (*Tensor, error) {
	return t.Narrow(dim, start, length)
}

// Gather gathers indices along dim.
func Gather(t *Tensor, dim int, indices []int64) (*Tensor, error) {
	return t.Gather(dim, indices)
}

// Transpose swaps dim1 and dim2.
func Transpose(t *Tensor, dim1, dim2 int) (*Tensor, error) {
	return t.Transpose(dim1, dim2)
}

// SetTensorWorkers sets the max goroutine count for tensor kernels.
func SetTensorWorkers(n int) {
	tensor.SetTensorWorkers(n)
}

// TensorWorkersCount returns the configured worker count.
func TensorWorkersCount() int {
	return tensor.TensorWorkersCount()
}

// ParallelRange splits [0,n) into concurrent chunks (sequential if workers<=1).
func ParallelRange(n, workers int, fn func(lo, hi int)) {
	tensor.ParallelRange(n, workers, fn)
}

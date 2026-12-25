// Package ops provides neural-network operators (MLP, Attention, RoPE,
// Conv1D, ConvTranspose1D) composed on top of tensor primitives.
//
// Weight tensors may be stored as F32, INT8, or INT4 packed values. The
// WeightDType field on each weight tells the operator how to interpret the
// []float32 data and what dequantization scale to apply. INT8 stores one
// signed int8 per byte; INT4 packs two signed [-8,7] values per byte (low
// nibble first, biased by +8 during storage).
//
// The F32 path is bit-identical to echowitz/pkg/ops. INT8 and INT4 paths use
// the same operator structure but dequantize weights on the fly during
// matmul/conv accumulation.
package operator

import (
	"github.com/frinknet/tensitive/pkg/tensor"
)

// WeightDType describes how a weight tensor's []float32 data is interpreted.
type WeightDType string

const (
	WeightF32  WeightDType = "F32"  // data is []float32 values
	WeightINT8 WeightDType = "INT8" // data is packed int8 bytes
	WeightINT4 WeightDType = "INT4" // data is packed int4 nibbles (low nibble first, biased by +8)
)

// WeightTensor pairs a *tensor.Tensor with its storage format and
// dequantization scale. Scale is ignored when DType is WeightF32.
type WeightTensor struct {
	Tensor *tensor.Tensor
	DType  WeightDType
	Scale  float32
}

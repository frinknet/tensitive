package operator

import (
	"fmt"
	"math"

	"github.com/frinknet/tensitive/pkg/tensor"
)

// MLP computes linear(silu(linear(x))) with quantized weight support.
// w1 is [hidden, in], w2 is [out, hidden]. Biases are F32.
// w1/w2 may be F32, INT8, or INT4 packed.
func MLP(x *tensor.Tensor, w1 WeightTensor, b1 *tensor.Tensor, w2 WeightTensor, b2 *tensor.Tensor) (*tensor.Tensor, error) {
	h, err := tensor.QuantizedLinear(x, w1.Tensor, string(w1.DType), w1.Scale, b1)
	if err != nil {
		return nil, fmt.Errorf("operator: mlp first linear: %w", err)
	}

	hAct := h.Clone()
	for i, v := range hAct.RawData() {
		hAct.RawData()[i] = silu(v)
	}

	out, err := tensor.QuantizedLinear(hAct, w2.Tensor, string(w2.DType), w2.Scale, b2)
	if err != nil {
		return nil, fmt.Errorf("operator: mlp second linear: %w", err)
	}

	return out, nil
}

func silu(x float32) float32 {
	return x / (1 + float32(math.Exp(float64(-x))))
}

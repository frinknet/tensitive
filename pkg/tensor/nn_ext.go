package tensor

import (
	"errors"
	"fmt"
	"math"
)

// GroupNorm normalizes over groups of channels:
//	y = gamma * (x - mean) / sqrt(var + eps) + beta
//
// x is [N, H, W, C] (NHWC) or [N, T, d] (any rank >= 1 where last dim is C).
// gamma and beta are [C] or nil. numGroups must divide C.
func GroupNorm(x, gamma, beta *Tensor, numGroups int, eps float32) (*Tensor, error) {
	if x == nil {
		return nil, errors.New("tensor: groupnorm requires non-nil x")
	}
	if x.Rank() < 1 {
		return nil, errors.New("tensor: groupnorm requires rank >= 1")
	}

	C := int(x.shape[x.Rank()-1])
	if C%numGroups != 0 {
		return nil, fmt.Errorf("tensor: groupnorm channels %d not divisible by groups %d", C, numGroups)
	}

	channelsPerGroup := C / numGroups

	nonChannelElems := int64(1)
	for i := 0; i < x.Rank()-1; i++ {
		nonChannelElems *= x.shape[i]
	}

	out := make([]float32, len(x.data))

	// Iterate over all non-channel positions and groups
	totalNonChan := int(nonChannelElems)
	for nc := 0; nc < totalNonChan; nc++ {
		// Compute base offset into x.data for this non-channel position
		base := nc * C

		for g := 0; g < numGroups; g++ {
			groupBase := base + g*channelsPerGroup

			// Compute mean
			var mean float64
			for c := 0; c < channelsPerGroup; c++ {
				mean += float64(x.data[groupBase+c])
			}
			mean /= float64(channelsPerGroup)

			// Compute variance
			var variance float64
			for c := 0; c < channelsPerGroup; c++ {
				d := float64(x.data[groupBase+c]) - mean
				variance += d * d
			}
			variance /= float64(channelsPerGroup)

			invStd := float32(1.0 / math.Sqrt(variance+float64(eps)))

			// Normalize and apply gamma/beta
			for c := 0; c < channelsPerGroup; c++ {
				v := (x.data[groupBase+c] - float32(mean)) * invStd
				if gamma != nil {
					v *= gamma.data[g*channelsPerGroup+c]
				}
				if beta != nil {
					v += beta.data[g*channelsPerGroup+c]
				}
				out[groupBase+c] = v
			}
		}
	}

	// Copy shape
	outShape := make([]int64, x.Rank())
	copy(outShape, x.shape)
	return NewOwned(out, outShape), nil
}

// GEGLU (Gated Linear Unit): splits input [N, ..., 2D] into two halves,
// applies GELU to the first half, multiplies element-wise by the second.
//	out = GELU(x[..., :D]) * x[..., D:]
func GEGLU(x *Tensor) (*Tensor, error) {
	if x == nil {
		return nil, errors.New("tensor: geglu requires non-nil x")
	}
	if x.Rank() < 1 {
		return nil, errors.New("tensor: geglu requires rank >= 1")
	}

	C := int(x.shape[x.Rank()-1])
	if C%2 != 0 {
		return nil, fmt.Errorf("tensor: geglu requires last dim even, got %d", C)
	}
	D := C / 2

	// Total non-channel elements
	nonChan := int64(1)
	for i := 0; i < x.Rank()-1; i++ {
		nonChan *= x.shape[i]
	}

	out := make([]float32, int(nonChan)*D)

	baseOut := 0
	for nc := int64(0); nc < nonChan; nc++ {
		base := nc * int64(C)
		for c := 0; c < D; c++ {
			a := x.data[base+int64(c)]
			b := x.data[base+int64(D+c)]
			// GELU approximation: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
			x3 := a * a * a
			af := float64(a)
			x3f := float64(x3)
			inner := 0.7978845608028654 * (af + 0.044715*x3f)
			geluF := 0.5 * af * (1.0 + math.Tanh(inner))
			gelu := float32(geluF)
			out[baseOut+c] = gelu * b
		}
		baseOut += D
	}

	outShape := make([]int64, x.Rank())
	copy(outShape, x.shape)
	outShape[x.Rank()-1] = int64(D)
	return NewOwned(out, outShape), nil
}

// ParamFreeSigmoidAttn applies x * sigmoid(x) spatial gating with no
// learnable parameters. Used in SPAN 2x blocks.
func ParamFreeSigmoidAttn(x *Tensor) (*Tensor, error) {
	if x == nil {
		return nil, errors.New("tensor: paramfreesigmoidattn requires non-nil x")
	}

	out := make([]float32, len(x.data))
	for i, v := range x.data {
		vf := float64(v)
		out[i] = float32(vf / (1.0 + math.Exp(-vf)))
	}

	outShape := make([]int64, x.Rank())
	copy(outShape, x.shape)
	return NewOwned(out, outShape), nil
}

// LCMStep performs one step of the LCM/Turbo denoising update:
//	x_{t-1} = alpha * x_0_pred + sigma * eps
//
// x0Pred and eps are [N, ...] same shape. alpha and sigma are scalars.
func LCMStep(x0Pred, eps *Tensor, alpha, sigma float32) (*Tensor, error) {
	if x0Pred == nil || eps == nil {
		return nil, errors.New("tensor: lcm step requires non-nil x0_pred and eps")
	}
	if len(x0Pred.data) != len(eps.data) {
		return nil, errors.New("tensor: lcm step x0_pred and eps must have same length")
	}

	out := make([]float32, len(x0Pred.data))
	for i := range x0Pred.data {
		out[i] = alpha*x0Pred.data[i] + sigma*eps.data[i]
	}

	outShape := make([]int64, x0Pred.Rank())
	copy(outShape, x0Pred.shape)
	return NewOwned(out, outShape), nil
}

// ReLU applies the rectified linear unit: max(0, x) element-wise.
func ReLU(x *Tensor) (*Tensor, error) {
	if x == nil {
		return nil, errors.New("tensor: relu requires non-nil x")
	}

	if !GPUAvailable() {
		return reluCPU(x)
	}

	out := make([]float32, len(x.data))
	if err := pointwiseF32GPU(x.data, out, 0); err == nil {
		outShape := make([]int64, x.Rank())
		copy(outShape, x.shape)
		return NewOwned(out, outShape), nil
	}

	return reluCPU(x)
}

func reluCPU(x *Tensor) (*Tensor, error) {
	out := make([]float32, len(x.data))
	for i, v := range x.data {
		if v > 0 {
			out[i] = v
		}
	}

	outShape := make([]int64, x.Rank())
	copy(outShape, x.shape)
	return NewOwned(out, outShape), nil
}

// LeakyReLU applies max(0, x) + alpha * min(0, x) element-wise.
func LeakyReLU(x *Tensor, alpha float32) (*Tensor, error) {
	if x == nil {
		return nil, errors.New("tensor: leaky relu requires non-nil x")
	}

	out := make([]float32, len(x.data))
	for i, v := range x.data {
		if v > 0 {
			out[i] = v
		} else {
			out[i] = alpha * v
		}
	}

	outShape := make([]int64, x.Rank())
	copy(outShape, x.shape)
	return NewOwned(out, outShape), nil
}

// GELU applies the Gaussian Error Linear Unit element-wise (tanh approximation).
func GELU(x *Tensor) (*Tensor, error) {
	if x == nil {
		return nil, errors.New("tensor: gelu requires non-nil x")
	}

	if !GPUAvailable() {
		return geluCPU(x)
	}

	out := make([]float32, len(x.data))
	if err := pointwiseF32GPU(x.data, out, 1); err == nil {
		outShape := make([]int64, x.Rank())
		copy(outShape, x.shape)
		return NewOwned(out, outShape), nil
	}

	return geluCPU(x)
}

func geluCPU(x *Tensor) (*Tensor, error) {
	out := make([]float32, len(x.data))
	for i, v := range x.data {
		af := float64(v)
		inner := 0.7978845608028654 * (af + 0.044715*af*af*af)
		out[i] = float32(0.5 * af * (1.0 + math.Tanh(inner)))
	}

	outShape := make([]int64, x.Rank())
	copy(outShape, x.shape)
	return NewOwned(out, outShape), nil
}

// SiLU (Swish) applies x * sigmoid(x) element-wise.
func SiLU(x *Tensor) (*Tensor, error) {
	if x == nil {
		return nil, errors.New("tensor: silu requires non-nil x")
	}

	if !GPUAvailable() {
		return siluCPU(x)
	}

	out := make([]float32, len(x.data))
	if err := pointwiseF32GPU(x.data, out, 2); err == nil {
		outShape := make([]int64, x.Rank())
		copy(outShape, x.shape)
		return NewOwned(out, outShape), nil
	}

	return siluCPU(x)
}

func siluCPU(x *Tensor) (*Tensor, error) {
	out := make([]float32, len(x.data))
	for i, v := range x.data {
		vf := float64(v)
		out[i] = float32(vf / (1.0 + math.Exp(-vf)))
	}

	outShape := make([]int64, x.Rank())
	copy(outShape, x.shape)
	return NewOwned(out, outShape), nil
}

// Mish applies x * tanh(softplus(x)) element-wise.
func Mish(x *Tensor) (*Tensor, error) {
	if x == nil {
		return nil, errors.New("tensor: mish requires non-nil x")
	}

	out := make([]float32, len(x.data))
	for i, v := range x.data {
		vf := float64(v)
		softplus := math.Log(1.0 + math.Exp(vf))
		out[i] = float32(vf * math.Tanh(softplus))
	}

	outShape := make([]int64, x.Rank())
	copy(outShape, x.shape)
	return NewOwned(out, outShape), nil
}

// Sigmoid applies the logistic sigmoid: 1 / (1 + exp(-x)) element-wise.
func Sigmoid(x *Tensor) (*Tensor, error) {
	if x == nil {
		return nil, errors.New("tensor: sigmoid requires non-nil x")
	}

	out := make([]float32, len(x.data))
	for i, v := range x.data {
		vf := float64(v)
		out[i] = float32(1.0 / (1.0 + math.Exp(-vf)))
	}

	outShape := make([]int64, x.Rank())
	copy(outShape, x.shape)
	return NewOwned(out, outShape), nil
}

// Tanh applies the hyperbolic tangent element-wise.
func Tanh(x *Tensor) (*Tensor, error) {
	if x == nil {
		return nil, errors.New("tensor: tanh requires non-nil x")
	}

	out := make([]float32, len(x.data))
	for i, v := range x.data {
		out[i] = float32(math.Tanh(float64(v)))
	}

	outShape := make([]int64, x.Rank())
	copy(outShape, x.shape)
	return NewOwned(out, outShape), nil
}

// Softplus applies log(1 + exp(x)) element-wise.
func Softplus(x *Tensor) (*Tensor, error) {
	if x == nil {
		return nil, errors.New("tensor: softplus requires non-nil x")
	}

	out := make([]float32, len(x.data))
	for i, v := range x.data {
		vf := float64(v)
		out[i] = float32(math.Log(1.0 + math.Exp(vf)))
	}

	outShape := make([]int64, x.Rank())
	copy(outShape, x.shape)
	return NewOwned(out, outShape), nil
}

// SquaredReLU applies ReLU(x)^2 element-wise.
func SquaredReLU(x *Tensor) (*Tensor, error) {
	if x == nil {
		return nil, errors.New("tensor: squared relu requires non-nil x")
	}

	out := make([]float32, len(x.data))
	for i, v := range x.data {
		if v > 0 {
			out[i] = v * v
		} else {
			out[i] = 0
		}
	}

	outShape := make([]int64, x.Rank())
	copy(outShape, x.shape)
	return NewOwned(out, outShape), nil
}

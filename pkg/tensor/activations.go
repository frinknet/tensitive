package tensor

import (
	"errors"
	"fmt"
	"math"
)

// ---------- ReLU6 ----------
// ReLU6 applies min(max(0, x), 6) element-wise.
func ReLU6(x *Tensor) (*Tensor, error) {
	if x == nil {
		return nil, errors.New("tensor: relu6 requires non-nil x")
	}

	out := make([]float32, len(x.RawData()))
	for i, v := range x.RawData() {
		if v < 0 {
			out[i] = 0
		} else if v > 6 {
			out[i] = 6
		} else {
			out[i] = v
		}
	}

	outShape := make([]int64, x.Rank())
	copy(outShape, x.shape)
	return NewOwned(out, outShape), nil
}

// ---------- PReLU ----------
// PReLU applies max(0, x) + alpha * min(0, x) element-wise, where alpha is
// a learnable parameter (scalar or per-channel).
func PReLU(x *Tensor, alpha *Tensor) (*Tensor, error) {
	if x == nil {
		return nil, errors.New("tensor: prelu requires non-nil x")
	}
	if alpha == nil {
		return nil, errors.New("tensor: prelu requires non-nil alpha")
	}

	out := make([]float32, len(x.RawData()))
	xData := x.RawData()
	aData := alpha.RawData()
	perChannel := len(aData) == int(x.shape[x.Rank()-1])

	for i, v := range xData {
		if v > 0 {
			out[i] = v
		} else {
			if perChannel {
				out[i] = aData[i%len(aData)] * v
			} else {
				out[i] = aData[0] * v
			}
		}
	}

	outShape := make([]int64, x.Rank())
	copy(outShape, x.shape)
	return NewOwned(out, outShape), nil
}

// ---------- ELU ----------
// ELU applies x if x > 0, else alpha * (exp(x) - 1) element-wise.
func ELU(x *Tensor, alpha float32) (*Tensor, error) {
	if x == nil {
		return nil, errors.New("tensor: elu requires non-nil x")
	}
	if alpha <= 0 {
		return nil, fmt.Errorf("tensor: elu alpha must be positive, got %v", alpha)
	}

	out := make([]float32, len(x.RawData()))
	for i, v := range x.RawData() {
		if v > 0 {
			out[i] = v
		} else {
			out[i] = alpha * float32(math.Exp(float64(v))-1.0)
		}
	}

	outShape := make([]int64, x.Rank())
	copy(outShape, x.shape)
	return NewOwned(out, outShape), nil
}

// ---------- CELU ----------
// CELU applies max(0, x) + min(0, alpha * (exp(x/alpha) - 1)) element-wise.
func CELU(x *Tensor, alpha float32) (*Tensor, error) {
	if x == nil {
		return nil, errors.New("tensor: celu requires non-nil x")
	}
	if alpha <= 0 {
		return nil, fmt.Errorf("tensor: celu alpha must be positive, got %v", alpha)
	}

	out := make([]float32, len(x.RawData()))
	for i, v := range x.RawData() {
		if v > 0 {
			out[i] = v
		} else {
			out[i] = alpha * float32(math.Exp(float64(v)/float64(alpha))-1.0)
		}
	}

	outShape := make([]int64, x.Rank())
	copy(outShape, x.shape)
	return NewOwned(out, outShape), nil
}

// ---------- SELU ----------
// SELU applies scale * (x if x > 0 else alpha * (exp(x) - 1)) element-wise
// with SELU-specific constants (alpha=1.67326, scale=1.0507).
func SELU(x *Tensor) (*Tensor, error) {
	const (
		seluAlpha = 1.6732632423543772848170429916717
		seluScale = 1.0507009873554804934193349852946
	)

	out := make([]float32, len(x.RawData()))
	for i, v := range x.RawData() {
		if v > 0 {
			out[i] = seluScale * v
		} else {
			out[i] = seluScale * seluAlpha * float32(math.Exp(float64(v))-1.0)
		}
	}

	outShape := make([]int64, x.Rank())
	copy(outShape, x.shape)
	return NewOwned(out, outShape), nil
}

// ---------- SwiGLU ----------
// SwiGLU splits x along the last dim into two halves [gate, x], applies
// SiLU(gate) * x element-wise. Last dim must be even.
func SwiGLU(x *Tensor) (*Tensor, error) {
	if x == nil {
		return nil, errors.New("tensor: swiglu requires non-nil x")
	}
	if x.Rank() < 1 {
		return nil, errors.New("tensor: swiglu requires rank >= 1")
	}

	C := int(x.shape[x.Rank()-1])
	if C%2 != 0 {
		return nil, fmt.Errorf("tensor: swiglu requires last dim even, got %d", C)
	}
	D := C / 2

	nonChan := int64(1)
	for i := 0; i < x.Rank()-1; i++ {
		nonChan *= x.shape[i]
	}

	out := make([]float32, int(nonChan)*D)
	xData := x.RawData()
	baseOut := 0
	for nc := int64(0); nc < nonChan; nc++ {
		base := nc * int64(C)
		for c := 0; c < D; c++ {
			g := xData[base+int64(c)]
			v := xData[base+int64(D+c)]
			// SiLU(g) = g * sigmoid(g)
			gf := float64(g)
			silu := gf / (1.0 + math.Exp(-gf))
			out[baseOut+c] = float32(silu) * v
		}
		baseOut += D
	}

	outShape := make([]int64, x.Rank())
	copy(outShape, x.shape)
	outShape[x.Rank()-1] = int64(D)
	return NewOwned(out, outShape), nil
}

// ---------- ReGLU ----------
// ReGLU splits x along the last dim into two halves [gate, x], applies
// ReLU(gate) * x element-wise. Last dim must be even.
func ReGLU(x *Tensor) (*Tensor, error) {
	if x == nil {
		return nil, errors.New("tensor: reglu requires non-nil x")
	}
	if x.Rank() < 1 {
		return nil, errors.New("tensor: reglu requires rank >= 1")
	}

	C := int(x.shape[x.Rank()-1])
	if C%2 != 0 {
		return nil, fmt.Errorf("tensor: reglu requires last dim even, got %d", C)
	}
	D := C / 2

	nonChan := int64(1)
	for i := 0; i < x.Rank()-1; i++ {
		nonChan *= x.shape[i]
	}

	out := make([]float32, int(nonChan)*D)
	xData := x.RawData()
	baseOut := 0
	for nc := int64(0); nc < nonChan; nc++ {
		base := nc * int64(C)
		for c := 0; c < D; c++ {
			g := xData[base+int64(c)]
			v := xData[base+int64(D+c)]
			if g < 0 {
				g = 0
			}
			out[baseOut+c] = g * v
		}
		baseOut += D
	}

	outShape := make([]int64, x.Rank())
	copy(outShape, x.shape)
	outShape[x.Rank()-1] = int64(D)
	return NewOwned(out, outShape), nil
}

// ---------- BilinearGLU ----------
// BilinearGLU splits x along the last dim into two halves [gate, x], applies
// gate * x element-wise (no activation on gate). Last dim must be even.
func BilinearGLU(x *Tensor) (*Tensor, error) {
	if x == nil {
		return nil, errors.New("tensor: bilinearglu requires non-nil x")
	}
	if x.Rank() < 1 {
		return nil, errors.New("tensor: bilinearglu requires rank >= 1")
	}

	C := int(x.shape[x.Rank()-1])
	if C%2 != 0 {
		return nil, fmt.Errorf("tensor: bilinearglu requires last dim even, got %d", C)
	}
	D := C / 2

	nonChan := int64(1)
	for i := 0; i < x.Rank()-1; i++ {
		nonChan *= x.shape[i]
	}

	out := make([]float32, int(nonChan)*D)
	xData := x.RawData()
	baseOut := 0
	for nc := int64(0); nc < nonChan; nc++ {
		base := nc * int64(C)
		for c := 0; c < D; c++ {
			g := xData[base+int64(c)]
			v := xData[base+int64(D+c)]
			out[baseOut+c] = g * v
		}
		baseOut += D
	}

	outShape := make([]int64, x.Rank())
	copy(outShape, x.shape)
	outShape[x.Rank()-1] = int64(D)
	return NewOwned(out, outShape), nil
}

// ---------- Snake ----------
// Snake applies x + (1/a) * sin^2(a * x) element-wise, where a is a
// learnable frequency parameter (scalar or per-channel).
func Snake(x *Tensor, a float32) (*Tensor, error) {
	if x == nil {
		return nil, errors.New("tensor: snake requires non-nil x")
	}
	if a == 0 {
		return nil, errors.New("tensor: snake a must be non-zero")
	}

	invA := 1 / a
	out := make([]float32, len(x.RawData()))
	for i, v := range x.RawData() {
		av := float64(a * v)
		out[i] = v + invA*float32(math.Sin(av)*math.Sin(av))
	}

	outShape := make([]int64, x.Rank())
	copy(outShape, x.shape)
	return NewOwned(out, outShape), nil
}

// ---------- SnakeBeta ----------
// SnakeBeta applies x + (1/a) * sin^2(a * x + b) element-wise, where a and b
// are learnable parameters.
func SnakeBeta(x *Tensor, a, b float32) (*Tensor, error) {
	if x == nil {
		return nil, errors.New("tensor: snakebeta requires non-nil x")
	}
	if a == 0 {
		return nil, errors.New("tensor: snakebeta a must be non-zero")
	}

	invA := 1 / a
	out := make([]float32, len(x.RawData()))
	for i, v := range x.RawData() {
		av := float64(a*v + b)
		out[i] = v + invA*float32(math.Sin(av)*math.Sin(av))
	}

	outShape := make([]int64, x.Rank())
	copy(outShape, x.shape)
	return NewOwned(out, outShape), nil
}

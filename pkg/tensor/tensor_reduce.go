package tensor

import (
	"errors"
	"fmt"
	"math"
)

// ---------- Sum ----------
// Sum reduces x along the last dimension: out[i] = sum(x[i, :]).
// x must have rank >= 1. Output has shape x.shape[:-1].
func Sum(x *Tensor) (*Tensor, error) {
	if x == nil {
		return nil, errors.New("tensor: sum requires non-nil x")
	}
	if x.Rank() < 1 {
		return nil, errors.New("tensor: sum requires rank >= 1")
	}

	C := int(x.shape[x.Rank()-1])
	nonChan := int64(1)
	for i := 0; i < x.Rank()-1; i++ {
		nonChan *= x.shape[i]
	}

	out := make([]float32, nonChan)
	xData := x.RawData()
	for nc := int64(0); nc < nonChan; nc++ {
		base := nc * int64(C)
		var s float32
		for c := 0; c < C; c++ {
			s += xData[base+int64(c)]
		}
		out[nc] = s
	}

	outShape := make([]int64, x.Rank()-1)
	copy(outShape, x.shape[:x.Rank()-1])
	return NewOwned(out, outShape), nil
}

// ---------- Prod ----------
// Prod reduces x along the last dimension: out[i] = prod(x[i, :]).
func Prod(x *Tensor) (*Tensor, error) {
	if x == nil {
		return nil, errors.New("tensor: prod requires non-nil x")
	}
	if x.Rank() < 1 {
		return nil, errors.New("tensor: prod requires rank >= 1")
	}

	C := int(x.shape[x.Rank()-1])
	nonChan := int64(1)
	for i := 0; i < x.Rank()-1; i++ {
		nonChan *= x.shape[i]
	}

	out := make([]float32, nonChan)
	xData := x.RawData()
	for nc := int64(0); nc < nonChan; nc++ {
		base := nc * int64(C)
		var p float32 = 1
		for c := 0; c < C; c++ {
			p *= xData[base+int64(c)]
		}
		out[nc] = p
	}

	outShape := make([]int64, x.Rank()-1)
	copy(outShape, x.shape[:x.Rank()-1])
	return NewOwned(out, outShape), nil
}

// ---------- Mean ----------
// Mean reduces x along the last dimension: out[i] = mean(x[i, :]).
func Mean(x *Tensor) (*Tensor, error) {
	if x == nil {
		return nil, errors.New("tensor: mean requires non-nil x")
	}
	if x.Rank() < 1 {
		return nil, errors.New("tensor: mean requires rank >= 1")
	}

	C := int(x.shape[x.Rank()-1])
	nonChan := int64(1)
	for i := 0; i < x.Rank()-1; i++ {
		nonChan *= x.shape[i]
	}

	out := make([]float32, nonChan)
	xData := x.RawData()
	invC := 1.0 / float64(C)
	for nc := int64(0); nc < nonChan; nc++ {
		base := nc * int64(C)
		var s float64
		for c := 0; c < C; c++ {
			s += float64(xData[base+int64(c)])
		}
		out[nc] = float32(s * invC)
	}

	outShape := make([]int64, x.Rank()-1)
	copy(outShape, x.shape[:x.Rank()-1])
	return NewOwned(out, outShape), nil
}

// ---------- Var ----------
// Var reduces x along the last dimension: out[i] = var(x[i, :]).
func Var(x *Tensor) (*Tensor, error) {
	if x == nil {
		return nil, errors.New("tensor: var requires non-nil x")
	}
	if x.Rank() < 1 {
		return nil, errors.New("tensor: var requires rank >= 1")
	}

	C := int(x.shape[x.Rank()-1])
	nonChan := int64(1)
	for i := 0; i < x.Rank()-1; i++ {
		nonChan *= x.shape[i]
	}

	out := make([]float32, nonChan)
	xData := x.RawData()
	invC := 1.0 / float64(C)
	for nc := int64(0); nc < nonChan; nc++ {
		base := nc * int64(C)
		var mean float64
		for c := 0; c < C; c++ {
			mean += float64(xData[base+int64(c)])
		}
		mean *= invC
		var varS float64
		for c := 0; c < C; c++ {
			d := float64(xData[base+int64(c)]) - mean
			varS += d * d
		}
		out[nc] = float32(varS * invC)
	}

	outShape := make([]int64, x.Rank()-1)
	copy(outShape, x.shape[:x.Rank()-1])
	return NewOwned(out, outShape), nil
}

// ---------- Std ----------
// Std reduces x along the last dimension: out[i] = std(x[i, :]).
func Std(x *Tensor) (*Tensor, error) {
	v, err := Var(x)
	if err != nil {
		return nil, err
	}
	out := make([]float32, len(v.RawData()))
	for i, vv := range v.RawData() {
		out[i] = float32(math.Sqrt(float64(vv)))
	}
	outShape := make([]int64, v.Rank())
	copy(outShape, v.shape)
	return NewOwned(out, outShape), nil
}

// ---------- Max ----------
// Max reduces x along the last dimension: out[i] = max(x[i, :]).
func Max(x *Tensor) (*Tensor, error) {
	if x == nil {
		return nil, errors.New("tensor: max requires non-nil x")
	}
	if x.Rank() < 1 {
		return nil, errors.New("tensor: max requires rank >= 1")
	}

	C := int(x.shape[x.Rank()-1])
	nonChan := int64(1)
	for i := 0; i < x.Rank()-1; i++ {
		nonChan *= x.shape[i]
	}

	out := make([]float32, nonChan)
	xData := x.RawData()
	for nc := int64(0); nc < nonChan; nc++ {
		base := nc * int64(C)
		m := xData[base]
		for c := 1; c < C; c++ {
			if v := xData[base+int64(c)]; v > m {
				m = v
			}
		}
		out[nc] = m
	}

	outShape := make([]int64, x.Rank()-1)
	copy(outShape, x.shape[:x.Rank()-1])
	return NewOwned(out, outShape), nil
}

// ---------- Min ----------
// Min reduces x along the last dimension: out[i] = min(x[i, :]).
func Min(x *Tensor) (*Tensor, error) {
	if x == nil {
		return nil, errors.New("tensor: min requires non-nil x")
	}
	if x.Rank() < 1 {
		return nil, errors.New("tensor: min requires rank >= 1")
	}

	C := int(x.shape[x.Rank()-1])
	nonChan := int64(1)
	for i := 0; i < x.Rank()-1; i++ {
		nonChan *= x.shape[i]
	}

	out := make([]float32, nonChan)
	xData := x.RawData()
	for nc := int64(0); nc < nonChan; nc++ {
		base := nc * int64(C)
		m := xData[base]
		for c := 1; c < C; c++ {
			if v := xData[base+int64(c)]; v < m {
				m = v
			}
		}
		out[nc] = m
	}

	outShape := make([]int64, x.Rank()-1)
	copy(outShape, x.shape[:x.Rank()-1])
	return NewOwned(out, outShape), nil
}

// ---------- ArgMax ----------
// ArgMax returns the index of the max value along the last dimension.
func ArgMax(x *Tensor) (*Tensor, error) {
	if x == nil {
		return nil, errors.New("tensor: argmax requires non-nil x")
	}
	if x.Rank() < 1 {
		return nil, errors.New("tensor: argmax requires rank >= 1")
	}

	C := int(x.shape[x.Rank()-1])
	nonChan := int64(1)
	for i := 0; i < x.Rank()-1; i++ {
		nonChan *= x.shape[i]
	}

	out := make([]float32, nonChan)
	xData := x.RawData()
	for nc := int64(0); nc < nonChan; nc++ {
		base := nc * int64(C)
		mi := 0
		m := xData[base]
		for c := 1; c < C; c++ {
			if v := xData[base+int64(c)]; v > m {
				m = v
				mi = c
			}
		}
		out[nc] = float32(mi)
	}

	outShape := make([]int64, x.Rank()-1)
	copy(outShape, x.shape[:x.Rank()-1])
	return NewOwned(out, outShape), nil
}

// ---------- ArgMin ----------
// ArgMin returns the index of the min value along the last dimension.
func ArgMin(x *Tensor) (*Tensor, error) {
	if x == nil {
		return nil, errors.New("tensor: argmin requires non-nil x")
	}
	if x.Rank() < 1 {
		return nil, errors.New("tensor: argmin requires rank >= 1")
	}

	C := int(x.shape[x.Rank()-1])
	nonChan := int64(1)
	for i := 0; i < x.Rank()-1; i++ {
		nonChan *= x.shape[i]
	}

	out := make([]float32, nonChan)
	xData := x.RawData()
	for nc := int64(0); nc < nonChan; nc++ {
		base := nc * int64(C)
		mi := 0
		m := xData[base]
		for c := 1; c < C; c++ {
			if v := xData[base+int64(c)]; v < m {
				m = v
				mi = c
			}
		}
		out[nc] = float32(mi)
	}

	outShape := make([]int64, x.Rank()-1)
	copy(outShape, x.shape[:x.Rank()-1])
	return NewOwned(out, outShape), nil
}

// ---------- All ----------
// All returns true if all values along the last dimension are non-zero.
func All(x *Tensor) (*Tensor, error) {
	if x == nil {
		return nil, errors.New("tensor: all requires non-nil x")
	}
	if x.Rank() < 1 {
		return nil, errors.New("tensor: all requires rank >= 1")
	}

	C := int(x.shape[x.Rank()-1])
	nonChan := int64(1)
	for i := 0; i < x.Rank()-1; i++ {
		nonChan *= x.shape[i]
	}

	out := make([]float32, nonChan)
	xData := x.RawData()
	for nc := int64(0); nc < nonChan; nc++ {
		base := nc * int64(C)
		all := true
		for c := 0; c < C; c++ {
			if xData[base+int64(c)] == 0 {
				all = false
				break
			}
		}
		if all {
			out[nc] = 1
		}
	}

	outShape := make([]int64, x.Rank()-1)
	copy(outShape, x.shape[:x.Rank()-1])
	return NewOwned(out, outShape), nil
}

// ---------- Any ----------
// Any returns true if any value along the last dimension is non-zero.
func Any(x *Tensor) (*Tensor, error) {
	if x == nil {
		return nil, errors.New("tensor: any requires non-nil x")
	}
	if x.Rank() < 1 {
		return nil, errors.New("tensor: any requires rank >= 1")
	}

	C := int(x.shape[x.Rank()-1])
	nonChan := int64(1)
	for i := 0; i < x.Rank()-1; i++ {
		nonChan *= x.shape[i]
	}

	out := make([]float32, nonChan)
	xData := x.RawData()
	for nc := int64(0); nc < nonChan; nc++ {
		base := nc * int64(C)
		any := false
		for c := 0; c < C; c++ {
			if xData[base+int64(c)] != 0 {
				any = true
				break
			}
		}
		if any {
			out[nc] = 1
		}
	}

	outShape := make([]int64, x.Rank()-1)
	copy(outShape, x.shape[:x.Rank()-1])
	return NewOwned(out, outShape), nil
}

// ---------- CountNonZero ----------
// CountNonZero counts non-zero values along the last dimension.
func CountNonZero(x *Tensor) (*Tensor, error) {
	if x == nil {
		return nil, errors.New("tensor: count_nonzero requires non-nil x")
	}
	if x.Rank() < 1 {
		return nil, errors.New("tensor: count_nonzero requires rank >= 1")
	}

	C := int(x.shape[x.Rank()-1])
	nonChan := int64(1)
	for i := 0; i < x.Rank()-1; i++ {
		nonChan *= x.shape[i]
	}

	out := make([]float32, nonChan)
	xData := x.RawData()
	for nc := int64(0); nc < nonChan; nc++ {
		base := nc * int64(C)
		var cnt int
		for c := 0; c < C; c++ {
			if xData[base+int64(c)] != 0 {
				cnt++
			}
		}
		out[nc] = float32(cnt)
	}

	outShape := make([]int64, x.Rank()-1)
	copy(outShape, x.shape[:x.Rank()-1])
	return NewOwned(out, outShape), nil
}

// ---------- LogSumExp ----------
// LogSumExp computes log(sum(exp(x))) along the last dimension with numerical stability.
func LogSumExp(x *Tensor) (*Tensor, error) {
	if x == nil {
		return nil, errors.New("tensor: logsumexp requires non-nil x")
	}
	if x.Rank() < 1 {
		return nil, errors.New("tensor: logsumexp requires rank >= 1")
	}

	C := int(x.shape[x.Rank()-1])
	nonChan := int64(1)
	for i := 0; i < x.Rank()-1; i++ {
		nonChan *= x.shape[i]
	}

	out := make([]float32, nonChan)
	xData := x.RawData()
	for nc := int64(0); nc < nonChan; nc++ {
		base := nc * int64(C)
		// Find max for numerical stability
		m := xData[base]
		for c := 1; c < C; c++ {
			if v := xData[base+int64(c)]; v > m {
				m = v
			}
		}
		var sumExp float64
		for c := 0; c < C; c++ {
			sumExp += math.Exp(float64(xData[base+int64(c)]) - float64(m))
		}
		out[nc] = float32(math.Log(sumExp) + float64(m))
	}

	outShape := make([]int64, x.Rank()-1)
	copy(outShape, x.shape[:x.Rank()-1])
	return NewOwned(out, outShape), nil
}

// ---------- CumSum ----------
// CumSum computes the cumulative sum along the last dimension.
func CumSum(x *Tensor) (*Tensor, error) {
	if x == nil {
		return nil, errors.New("tensor: cumsum requires non-nil x")
	}
	if x.Rank() < 1 {
		return nil, errors.New("tensor: cumsum requires rank >= 1")
	}

	C := int(x.shape[x.Rank()-1])
	nonChan := int64(1)
	for i := 0; i < x.Rank()-1; i++ {
		nonChan *= x.shape[i]
	}

	out := make([]float32, len(x.RawData()))
	xData := x.RawData()
	for nc := int64(0); nc < nonChan; nc++ {
		base := nc * int64(C)
		var s float32
		for c := 0; c < C; c++ {
			s += xData[base+int64(c)]
			out[base+int64(c)] = s
		}
	}

	outShape := make([]int64, x.Rank())
	copy(outShape, x.shape)
	return NewOwned(out, outShape), nil
}

// ---------- CumProd ----------
// CumProd computes the cumulative product along the last dimension.
func CumProd(x *Tensor) (*Tensor, error) {
	if x == nil {
		return nil, errors.New("tensor: cumprod requires non-nil x")
	}
	if x.Rank() < 1 {
		return nil, errors.New("tensor: cumprod requires rank >= 1")
	}

	C := int(x.shape[x.Rank()-1])
	nonChan := int64(1)
	for i := 0; i < x.Rank()-1; i++ {
		nonChan *= x.shape[i]
	}

	out := make([]float32, len(x.RawData()))
	xData := x.RawData()
	for nc := int64(0); nc < nonChan; nc++ {
		base := nc * int64(C)
		var p float32 = 1
		for c := 0; c < C; c++ {
			p *= xData[base+int64(c)]
			out[base+int64(c)] = p
		}
	}

	outShape := make([]int64, x.Rank())
	copy(outShape, x.shape)
	return NewOwned(out, outShape), nil
}

// ---------- Diff ----------
// Diff computes the first difference along the last dimension:
//
//	out[i] = x[i+1] - x[i]
//
// Output last dim is C-1.
func Diff(x *Tensor) (*Tensor, error) {
	if x == nil {
		return nil, errors.New("tensor: diff requires non-nil x")
	}
	if x.Rank() < 1 {
		return nil, errors.New("tensor: diff requires rank >= 1")
	}

	C := int(x.shape[x.Rank()-1])
	if C < 2 {
		return nil, fmt.Errorf("tensor: diff requires last dim >= 2, got %d", C)
	}
	nonChan := int64(1)
	for i := 0; i < x.Rank()-1; i++ {
		nonChan *= x.shape[i]
	}

	out := make([]float32, int(nonChan)*(C-1))
	xData := x.RawData()
	for nc := int64(0); nc < nonChan; nc++ {
		base := nc * int64(C)
		outBase := nc * int64(C-1)
		for c := 0; c < C-1; c++ {
			out[outBase+int64(c)] = xData[base+int64(c+1)] - xData[base+int64(c)]
		}
	}

	outShape := make([]int64, x.Rank())
	copy(outShape, x.shape)
	outShape[x.Rank()-1] = int64(C - 1)
	return NewOwned(out, outShape), nil
}

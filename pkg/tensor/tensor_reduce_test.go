package tensor

import (
	"math"
	"testing"
)

func TestSum(t *testing.T) {
	x := NewOwned([]float32{1, 2, 3, 4, 5, 6}, []int64{2, 3})
	out, err := Sum(x)
	if err != nil {
		t.Fatalf("Sum: %v", err)
	}
	data := out.RawData()
	// [1+2+3, 4+5+6] = [6, 15]
	if len(data) != 2 || data[0] != 6 || data[1] != 15 {
		t.Fatalf("data=%v, want [6 15]", data)
	}
}

func TestSumErrors(t *testing.T) {
	if _, err := Sum(nil); err == nil {
		t.Fatal("expected error for nil x")
	}
	x := NewOwned([]float32{1}, []int64{1})
	if _, err := Sum(x); err != nil {
		t.Fatalf("Sum on rank 1: %v", err)
	}
}

func TestProd(t *testing.T) {
	x := NewOwned([]float32{1, 2, 3, 4}, []int64{2, 2})
	out, err := Prod(x)
	if err != nil {
		t.Fatalf("Prod: %v", err)
	}
	data := out.RawData()
	// [1*2, 3*4] = [2, 12]
	if len(data) != 2 || data[0] != 2 || data[1] != 12 {
		t.Fatalf("data=%v, want [2 12]", data)
	}
}

func TestMean(t *testing.T) {
	x := NewOwned([]float32{1, 2, 3, 4}, []int64{2, 2})
	out, err := Mean(x)
	if err != nil {
		t.Fatalf("Mean: %v", err)
	}
	data := out.RawData()
	// [(1+2)/2, (3+4)/2] = [1.5, 3.5]
	if len(data) != 2 || math.Abs(float64(data[0]-1.5)) > 1e-4 || math.Abs(float64(data[1]-3.5)) > 1e-4 {
		t.Fatalf("data=%v, want [1.5 3.5]", data)
	}
}

func TestVar(t *testing.T) {
	x := NewOwned([]float32{1, 3}, []int64{2})
	out, err := Var(x)
	if err != nil {
		t.Fatalf("Var: %v", err)
	}
	data := out.RawData()
	// mean=2, var=((1-2)^2+(3-2)^2)/2 = (1+1)/2 = 1
	if len(data) != 1 || math.Abs(float64(data[0]-1)) > 1e-4 {
		t.Fatalf("data=%v, want [1]", data)
	}
}

func TestStd(t *testing.T) {
	x := NewOwned([]float32{1, 3}, []int64{2})
	out, err := Std(x)
	if err != nil {
		t.Fatalf("Std: %v", err)
	}
	data := out.RawData()
	// std = sqrt(1) = 1
	if len(data) != 1 || math.Abs(float64(data[0]-1)) > 1e-4 {
		t.Fatalf("data=%v, want [1]", data)
	}
}

func TestMax(t *testing.T) {
	x := NewOwned([]float32{1, 5, 3, 2, 8, 4}, []int64{2, 3})
	out, err := Max(x)
	if err != nil {
		t.Fatalf("Max: %v", err)
	}
	data := out.RawData()
	// [max(1,5,3), max(2,8,4)] = [5, 8]
	if len(data) != 2 || data[0] != 5 || data[1] != 8 {
		t.Fatalf("data=%v, want [5 8]", data)
	}
}

func TestMin(t *testing.T) {
	x := NewOwned([]float32{1, 5, 3, 2, 8, 4}, []int64{2, 3})
	out, err := Min(x)
	if err != nil {
		t.Fatalf("Min: %v", err)
	}
	data := out.RawData()
	// [min(1,5,3), min(2,8,4)] = [1, 2]
	if len(data) != 2 || data[0] != 1 || data[1] != 2 {
		t.Fatalf("data=%v, want [1 2]", data)
	}
}

func TestArgMax(t *testing.T) {
	x := NewOwned([]float32{1, 5, 3, 2, 8, 4}, []int64{2, 3})
	out, err := ArgMax(x)
	if err != nil {
		t.Fatalf("ArgMax: %v", err)
	}
	data := out.RawData()
	// [argmax(1,5,3)=1, argmax(2,8,4)=1]
	if len(data) != 2 || data[0] != 1 || data[1] != 1 {
		t.Fatalf("data=%v, want [1 1]", data)
	}
}

func TestArgMin(t *testing.T) {
	x := NewOwned([]float32{1, 5, 3, 2, 8, 4}, []int64{2, 3})
	out, err := ArgMin(x)
	if err != nil {
		t.Fatalf("ArgMin: %v", err)
	}
	data := out.RawData()
	// [argmin(1,5,3)=0, argmin(2,8,4)=0]
	if len(data) != 2 || data[0] != 0 || data[1] != 0 {
		t.Fatalf("data=%v, want [0 0]", data)
	}
}

func TestAll(t *testing.T) {
	x := NewOwned([]float32{1, 2, 0, 4}, []int64{2, 2})
	out, err := All(x)
	if err != nil {
		t.Fatalf("All: %v", err)
	}
	data := out.RawData()
	// [all(1,2)=1, all(0,4)=0]
	if len(data) != 2 || data[0] != 1 || data[1] != 0 {
		t.Fatalf("data=%v, want [1 0]", data)
	}
}

func TestAny(t *testing.T) {
	x := NewOwned([]float32{0, 0, 0, 4}, []int64{2, 2})
	out, err := Any(x)
	if err != nil {
		t.Fatalf("Any: %v", err)
	}
	data := out.RawData()
	// [any(0,0)=0, any(0,4)=1]
	if len(data) != 2 || data[0] != 0 || data[1] != 1 {
		t.Fatalf("data=%v, want [0 1]", data)
	}
}

func TestCountNonZero(t *testing.T) {
	x := NewOwned([]float32{1, 0, 3, 0, 5}, []int64{5})
	out, err := CountNonZero(x)
	if err != nil {
		t.Fatalf("CountNonZero: %v", err)
	}
	data := out.RawData()
	// count(1,0,3,0,5) = 3
	if len(data) != 1 || data[0] != 3 {
		t.Fatalf("data=%v, want [3]", data)
	}
}

func TestLogSumExp(t *testing.T) {
	x := NewOwned([]float32{0, 0}, []int64{2})
	out, err := LogSumExp(x)
	if err != nil {
		t.Fatalf("LogSumExp: %v", err)
	}
	data := out.RawData()
	// log(exp(0)+exp(0)) = log(2) ≈ 0.693
	if len(data) != 1 || math.Abs(float64(data[0])-math.Log(2)) > 1e-4 {
		t.Fatalf("data=%v, want [log(2)]", data)
	}
}

func TestCumSum(t *testing.T) {
	x := NewOwned([]float32{1, 2, 3, 4}, []int64{4})
	out, err := CumSum(x)
	if err != nil {
		t.Fatalf("CumSum: %v", err)
	}
	data := out.RawData()
	// [1, 3, 6, 10]
	exp := []float32{1, 3, 6, 10}
	for i := range exp {
		if data[i] != exp[i] {
			t.Fatalf("data[%d]=%v, want %v", i, data[i], exp[i])
		}
	}
}

func TestCumProd(t *testing.T) {
	x := NewOwned([]float32{1, 2, 3, 4}, []int64{4})
	out, err := CumProd(x)
	if err != nil {
		t.Fatalf("CumProd: %v", err)
	}
	data := out.RawData()
	// [1, 2, 6, 24]
	exp := []float32{1, 2, 6, 24}
	for i := range exp {
		if data[i] != exp[i] {
			t.Fatalf("data[%d]=%v, want %v", i, data[i], exp[i])
		}
	}
}

func TestDiff(t *testing.T) {
	x := NewOwned([]float32{1, 3, 6, 10}, []int64{4})
	out, err := Diff(x)
	if err != nil {
		t.Fatalf("Diff: %v", err)
	}
	data := out.RawData()
	// [3-1, 6-3, 10-6] = [2, 3, 4]
	exp := []float32{2, 3, 4}
	for i := range exp {
		if data[i] != exp[i] {
			t.Fatalf("data[%d]=%v, want %v", i, data[i], exp[i])
		}
	}
}

func TestDiffErrors(t *testing.T) {
	if _, err := Diff(nil); err == nil {
		t.Fatal("expected error for nil x")
	}
	x := NewOwned([]float32{1}, []int64{1})
	if _, err := Diff(x); err == nil {
		t.Fatal("expected error for last dim < 2")
	}
}

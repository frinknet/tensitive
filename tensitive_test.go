package tensitive

import (
	"math"
	"testing"
)

func TestNewTensor(t *testing.T) {
	tensor, err := NewTensor([]float32{1, 2, 3, 4}, []int64{2, 2})
	if err != nil {
		t.Fatalf("NewTensor: %v", err)
	}
	if len(tensor.Shape()) != 2 || tensor.Shape()[0] != 2 || tensor.Shape()[1] != 2 {
		t.Fatalf("shape=%v, want [2 2]", tensor.Shape())
	}
	data := tensor.Data()
	if len(data) != 4 || data[0] != 1 || data[3] != 4 {
		t.Fatalf("data=%v, want [1 2 3 4]", data)
	}
}

func TestNewTensorMismatch(t *testing.T) {
	if _, err := NewTensor([]float32{1, 2}, []int64{3}); err == nil {
		t.Fatal("expected error for data/shape mismatch")
	}
}

func TestNewOwned(t *testing.T) {
	data := []float32{1, 2, 3}
	tensor := NewOwned(data, []int64{3})
	if tensor.ElemCount() != 3 {
		t.Fatalf("ElemCount=%d, want 3", tensor.ElemCount())
	}
	if tensor.Rank() != 1 {
		t.Fatalf("Rank=%d, want 1", tensor.Rank())
	}
}

func TestZeros(t *testing.T) {
	tensor, err := Zeros([]int64{2, 3})
	if err != nil {
		t.Fatalf("Zeros: %v", err)
	}
	data := tensor.Data()
	if len(data) != 6 {
		t.Fatalf("len(data)=%d, want 6", len(data))
	}
	for _, v := range data {
		if v != 0 {
			t.Fatalf("data=%v, want all zeros", data)
		}
	}
}

func TestFull(t *testing.T) {
	tensor, err := Full([]int64{2, 2}, 7.0)
	if err != nil {
		t.Fatalf("Full: %v", err)
	}
	data := tensor.Data()
	for _, v := range data {
		if v != 7.0 {
			t.Fatalf("data=%v, want all 7", data)
		}
	}
}

func TestClone(t *testing.T) {
	orig, err := NewTensor([]float32{1, 2, 3}, []int64{3})
	if err != nil {
		t.Fatalf("NewTensor: %v", err)
	}
	clone := orig.Clone()
	clone.Data()[0] = 99
	if orig.Data()[0] != 1 {
		t.Fatal("clone should not share data with original")
	}
}

func TestAxpy(t *testing.T) {
	dst := []float32{1, 2, 3}
	src := []float32{10, 20, 30}
	Axpy(dst, 2.0, src)
	exp := []float32{21, 42, 63}
	for i := range exp {
		if dst[i] != exp[i] {
			t.Fatalf("dst[%d]=%v, want %v", i, dst[i], exp[i])
		}
	}
}

func TestDotProduct(t *testing.T) {
	a := []float32{1, 2, 3}
	b := []float32{4, 5, 6}
	got := DotProduct(a, b)
	if got != 32 {
		t.Fatalf("dot=%v, want 32", got)
	}
}

func TestMatMulTransB(t *testing.T) {
	c := make([]float32, 4)
	MatMulTransB(c, 2, a2x2(), b2x2(), 2, 2, 2)
	exp := []float32{17, 23, 39, 53}
	for i := range exp {
		if c[i] != exp[i] {
			t.Fatalf("c[%d]=%v, want %v", i, c[i], exp[i])
		}
	}
}

func a2x2() []float32 { return []float32{1, 2, 3, 4} }
func b2x2() []float32 { return []float32{5, 6, 7, 8} }

func TestSoftmax(t *testing.T) {
	x, err := NewTensor([]float32{1, 2, 3}, []int64{3})
	if err != nil {
		t.Fatalf("NewTensor: %v", err)
	}
	out, err := Softmax(x, 0)
	if err != nil {
		t.Fatalf("Softmax: %v", err)
	}
	data := out.Data()
	var sum float32
	for _, v := range data {
		sum += v
	}
	if math.Abs(float64(sum-1.0)) > 1e-4 {
		t.Fatalf("softmax sum=%v, want 1", sum)
	}
	if data[0] >= data[1] || data[1] >= data[2] {
		t.Fatalf("softmax output not monotonic: %v", data)
	}
}

func TestLayerNorm(t *testing.T) {
	x, err := NewTensor([]float32{1, 2, 3, 4}, []int64{2, 2})
	if err != nil {
		t.Fatalf("NewTensor: %v", err)
	}
	out, err := LayerNorm(x, nil, nil, 1e-5)
	if err != nil {
		t.Fatalf("LayerNorm: %v", err)
	}
	data := out.Data()
	exp := []float32{-1, 1, -1, 1}
	for i := range exp {
		if math.Abs(float64(data[i]-exp[i])) > 1e-4 {
			t.Fatalf("data[%d]=%v, want %v", i, data[i], exp[i])
		}
	}
}

func TestBroadcastAdd(t *testing.T) {
	a, _ := NewTensor([]float32{1, 2, 3}, []int64{3})
	b, _ := NewTensor([]float32{10}, []int64{1})
	out, err := BroadcastAdd(a, b)
	if err != nil {
		t.Fatalf("BroadcastAdd: %v", err)
	}
	data := out.Data()
	exp := []float32{11, 12, 13}
	for i := range exp {
		if data[i] != exp[i] {
			t.Fatalf("data[%d]=%v, want %v", i, data[i], exp[i])
		}
	}
}

func TestBroadcastMul(t *testing.T) {
	a, _ := NewTensor([]float32{1, 2, 3}, []int64{3})
	b, _ := NewTensor([]float32{2}, []int64{1})
	out, err := BroadcastMul(a, b)
	if err != nil {
		t.Fatalf("BroadcastMul: %v", err)
	}
	data := out.Data()
	exp := []float32{2, 4, 6}
	for i := range exp {
		if data[i] != exp[i] {
			t.Fatalf("data[%d]=%v, want %v", i, data[i], exp[i])
		}
	}
}

func TestConcat(t *testing.T) {
	a, _ := NewTensor([]float32{1, 2}, []int64{2})
	b, _ := NewTensor([]float32{3, 4}, []int64{2})
	out, err := Concat([]*Tensor{a, b}, 0)
	if err != nil {
		t.Fatalf("Concat: %v", err)
	}
	data := out.Data()
	exp := []float32{1, 2, 3, 4}
	for i := range exp {
		if data[i] != exp[i] {
			t.Fatalf("data[%d]=%v, want %v", i, data[i], exp[i])
		}
	}
}

func TestNarrow(t *testing.T) {
	x, _ := NewTensor([]float32{1, 2, 3, 4, 5, 6}, []int64{2, 3})
	out, err := Narrow(x, 1, 1, 2)
	if err != nil {
		t.Fatalf("Narrow: %v", err)
	}
	data := out.Data()
	exp := []float32{2, 3, 5, 6}
	for i := range exp {
		if data[i] != exp[i] {
			t.Fatalf("data[%d]=%v, want %v", i, data[i], exp[i])
		}
	}
}

func TestGather(t *testing.T) {
	x, _ := NewTensor([]float32{10, 20, 30, 40}, []int64{2, 2})
	out, err := Gather(x, 1, []int64{1, 0})
	if err != nil {
		t.Fatalf("Gather: %v", err)
	}
	data := out.Data()
	exp := []float32{20, 10, 40, 30}
	for i := range exp {
		if data[i] != exp[i] {
			t.Fatalf("data[%d]=%v, want %v", i, data[i], exp[i])
		}
	}
}

func TestTranspose(t *testing.T) {
	x, _ := NewTensor([]float32{1, 2, 3, 4}, []int64{2, 2})
	out, err := Transpose(x, 0, 1)
	if err != nil {
		t.Fatalf("Transpose: %v", err)
	}
	data := out.Data()
	exp := []float32{1, 3, 2, 4}
	for i := range exp {
		if data[i] != exp[i] {
			t.Fatalf("data[%d]=%v, want %v", i, data[i], exp[i])
		}
	}
}

func TestTensorWorkers(t *testing.T) {
	SetTensorWorkers(4)
	if got := TensorWorkersCount(); got != 4 {
		t.Fatalf("TensorWorkersCount=%d, want 4", got)
	}
	SetTensorWorkers(1)
}

func TestParallelRange(t *testing.T) {
	var sum int
	ParallelRange(100, 4, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			sum += i
		}
	})
	if sum != 4950 {
		t.Fatalf("sum=%d, want 4950", sum)
	}
}

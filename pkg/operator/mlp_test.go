package operator

import (
	"testing"

	"github.com/frinknet/tensitive/pkg/tensor"
)

func TestMLP_F32(t *testing.T) {
	x := mustTensor(t, []float32{1, 2, 3, 4}, []int64{2, 2})
	w1 := mustTensor(t, []float32{0.5, 0.5, 0.5, 0.5}, []int64{2, 2})
	b1 := mustTensor(t, []float32{0.1, 0.2}, []int64{2})
	w2 := mustTensor(t, []float32{1, -1, 1, -1}, []int64{2, 2})
	b2 := mustTensor(t, []float32{0.05, -0.05}, []int64{2})

	out, err := MLP(x, WeightTensor{Tensor: w1, DType: WeightF32}, b1, WeightTensor{Tensor: w2, DType: WeightF32}, b2)
	if err != nil {
		t.Fatalf("MLP: %v", err)
	}
	if len(out.RawData()) != 4 {
		t.Fatalf("expected 4 outputs, got %d", len(out.RawData()))
	}
}

func TestMLP_INT8(t *testing.T) {
	x := mustTensor(t, []float32{1, 2, 3, 4}, []int64{2, 2})
	w1 := mustTensor(t, []float32{1, 1, 1, 1}, []int64{2, 2})
	b1 := mustTensor(t, []float32{0, 0}, []int64{2})
	w2 := mustTensor(t, []float32{1, -1, 1, -1}, []int64{2, 2})
	b2 := mustTensor(t, []float32{0, 0}, []int64{2})

	out, err := MLP(x, WeightTensor{Tensor: w1, DType: WeightINT8, Scale: 0.5}, b1, WeightTensor{Tensor: w2, DType: WeightINT8, Scale: 0.5}, b2)
	if err != nil {
		t.Fatalf("MLP INT8: %v", err)
	}
	if len(out.RawData()) != 4 {
		t.Fatalf("expected 4 outputs, got %d", len(out.RawData()))
	}
}

func TestMLP_INT4(t *testing.T) {
	x := mustTensor(t, []float32{1, 2}, []int64{1, 2})
	w1 := mustTensor(t, []float32{8, 8, 8, 8}, []int64{2, 2})
	b1 := mustTensor(t, []float32{1, 2}, []int64{2})
	w2 := mustTensor(t, []float32{1, 1, 1, 1}, []int64{2, 2})
	b2 := mustTensor(t, []float32{0, 0}, []int64{2})

	out, err := MLP(x, WeightTensor{Tensor: w1, DType: WeightINT4, Scale: 0.5}, b1, WeightTensor{Tensor: w2, DType: WeightINT4, Scale: 0.5}, b2)
	if err != nil {
		t.Fatalf("MLP INT4: %v", err)
	}
	if len(out.RawData()) != 2 {
		t.Fatalf("expected 2 outputs, got %d", len(out.RawData()))
	}
}

func TestWeightTensor_INT8_Scale(t *testing.T) {
	x := mustTensor(t, []float32{1}, []int64{1, 1})
	w := mustTensor(t, []float32{2}, []int64{1, 1})
	b := mustTensor(t, []float32{0}, []int64{1})

	out, err := tensor.QuantizedLinear(x, w, string(WeightINT8), 0.5, b)
	if err != nil {
		t.Fatalf("QuantizedLinear INT8: %v", err)
	}
	if !closeEnough(out.RawData()[0], 1.0, 1e-6) {
		t.Fatalf("expected output 1.0, got %v", out.RawData()[0])
	}
}

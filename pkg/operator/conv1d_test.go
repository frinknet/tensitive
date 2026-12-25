package operator

import (
	"testing"
)

func TestConv1D_F32(t *testing.T) {
	in := mustTensor(t, []float32{1, 2, 3, 4, 5, 6}, []int64{1, 2, 3})
	kernel := mustTensor(t, []float32{1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0}, []int64{2, 2, 3})
	bias := mustTensor(t, []float32{0, 0}, []int64{2})

	out, err := Conv1D(in, WeightTensor{Tensor: kernel, DType: WeightF32}, bias, 1, 0, 1, 1)
	if err != nil {
		t.Fatalf("Conv1D F32: %v", err)
	}
	if len(out.RawData()) != 2 {
		t.Fatalf("expected 2 outputs, got %d", len(out.RawData()))
	}
}

func TestConv1D_INT8(t *testing.T) {
	in := mustTensor(t, []float32{1, 2, 3, 4, 5, 6}, []int64{1, 2, 3})
	kernel := mustTensor(t, []float32{1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0}, []int64{2, 2, 3})
	bias := mustTensor(t, []float32{0, 0}, []int64{2})

	out, err := Conv1D(in, WeightTensor{Tensor: kernel, DType: WeightINT8, Scale: 1.0}, bias, 1, 0, 1, 1)
	if err != nil {
		t.Fatalf("Conv1D INT8: %v", err)
	}
	if len(out.RawData()) != 2 {
		t.Fatalf("expected 2 outputs, got %d", len(out.RawData()))
	}
}

func TestConv1D_INT4(t *testing.T) {
	in := mustTensor(t, []float32{1, 2, 3, 4, 5, 6}, []int64{1, 2, 3})
	kernel := mustTensor(t, []float32{1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0}, []int64{2, 2, 3})
	bias := mustTensor(t, []float32{0, 0}, []int64{2})

	out, err := Conv1D(in, WeightTensor{Tensor: kernel, DType: WeightINT4, Scale: 1.0}, bias, 1, 0, 1, 1)
	if err != nil {
		t.Fatalf("Conv1D INT4: %v", err)
	}
	if len(out.RawData()) != 2 {
		t.Fatalf("expected 2 outputs, got %d", len(out.RawData()))
	}
}

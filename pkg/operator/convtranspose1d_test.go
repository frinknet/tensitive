package operator

import (
	"testing"
)

func TestConvTranspose1D_F32(t *testing.T) {
	in := mustTensor(t, []float32{1, 2}, []int64{1, 2, 1})
	kernel := mustTensor(t, []float32{1, 0}, []int64{2, 1, 1})
	bias := mustTensor(t, []float32{0}, []int64{1})

	out, err := ConvTranspose1D(in, WeightTensor{Tensor: kernel, DType: WeightF32}, bias, 1, 0, 0, 1, 1)
	if err != nil {
		t.Fatalf("ConvTranspose1D F32: %v", err)
	}
	if len(out.RawData()) != 1 {
		t.Fatalf("expected 1 output, got %d", len(out.RawData()))
	}
}

func TestConvTranspose1D_INT8(t *testing.T) {
	in := mustTensor(t, []float32{1, 2}, []int64{1, 2, 1})
	kernel := mustTensor(t, []float32{1, 0}, []int64{2, 1, 1})
	bias := mustTensor(t, []float32{0}, []int64{1})

	out, err := ConvTranspose1D(in, WeightTensor{Tensor: kernel, DType: WeightINT8, Scale: 1.0}, bias, 1, 0, 0, 1, 1)
	if err != nil {
		t.Fatalf("ConvTranspose1D INT8: %v", err)
	}
	if len(out.RawData()) != 1 {
		t.Fatalf("expected 1 output, got %d", len(out.RawData()))
	}
}

func TestConvTranspose1D_INT4(t *testing.T) {
	in := mustTensor(t, []float32{1, 2}, []int64{1, 2, 1})
	kernel := mustTensor(t, []float32{1, 0}, []int64{2, 1, 1})
	bias := mustTensor(t, []float32{0}, []int64{1})

	out, err := ConvTranspose1D(in, WeightTensor{Tensor: kernel, DType: WeightINT4, Scale: 1.0}, bias, 1, 0, 0, 1, 1)
	if err != nil {
		t.Fatalf("ConvTranspose1D INT4: %v", err)
	}
	if len(out.RawData()) != 1 {
		t.Fatalf("expected 1 output, got %d", len(out.RawData()))
	}
}

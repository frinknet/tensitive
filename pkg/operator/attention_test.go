package operator

import (
	"testing"
)

func TestAttention_F32(t *testing.T) {
	q := mustTensor(t, []float32{1, 0, 0, 1}, []int64{1, 1, 2, 2})
	k := mustTensor(t, []float32{1, 0, 0, 1}, []int64{1, 1, 2, 2})
	v := mustTensor(t, []float32{10, 20, 30, 40}, []int64{1, 1, 2, 2})

	out, err := Attention(q, k, v, false, 0)
	if err != nil {
		t.Fatalf("Attention: %v", err)
	}
	if len(out.RawData()) != 4 {
		t.Fatalf("expected 4 outputs, got %d", len(out.RawData()))
	}
}

func TestCausalMask(t *testing.T) {
	scores := mustTensor(t, []float32{1, 2, 3, 4}, []int64{1, 2, 2})

	out, err := CausalMask(scores, 0)
	if err != nil {
		t.Fatalf("CausalMask: %v", err)
	}
	if len(out.RawData()) != 4 {
		t.Fatalf("expected 4 outputs, got %d", len(out.RawData()))
	}
}

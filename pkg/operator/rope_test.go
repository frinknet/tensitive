package operator

import (
	"testing"
)

func TestRoPE(t *testing.T) {
	x := mustTensor(t, []float32{1, 0, 0, 1}, []int64{1, 2, 2})
	cos := mustTensor(t, []float32{1, 0}, []int64{2, 1})
	sin := mustTensor(t, []float32{0, 1}, []int64{2, 1})

	out, err := RoPE(x, cos, sin, 0)
	if err != nil {
		t.Fatalf("RoPE: %v", err)
	}
	if len(out.RawData()) != 4 {
		t.Fatalf("expected 4 outputs, got %d", len(out.RawData()))
	}
}

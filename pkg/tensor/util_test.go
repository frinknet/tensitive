package tensor

import (
	"math"
	"testing"
)

func TestPhiloxRNG(t *testing.T) {
	key := [2]uint32{0x12345678, 0x9ABCDEF0}
	counter := [4]uint32{0, 0, 0, 0}

	out := PhiloxRNG(key, counter, 10)

	if len(out) != 10 {
		t.Fatalf("expected 10 values, got %d", len(out))
	}

	for i, v := range out {
		if v < 0 || v >= 1 {
			t.Fatalf("out[%d]=%v, expected in [0, 1)", i, v)
		}
	}

	out2 := PhiloxRNG(key, counter, 10)
	for i := 0; i < 10; i++ {
		if out[i] != out2[i] {
			t.Fatalf("determinism failed at index %d: %v != %v", i, out[i], out2[i])
		}
	}
}

func TestDiffusionStep(t *testing.T) {
	x0Pred := []float32{1, 2, 3}
	eps := []float32{0.1, 0.2, 0.3}
	x0PredT := NewOwned(x0Pred, []int64{3})
	epsT := NewOwned(eps, []int64{3})

	out, err := DiffusionStep(x0PredT, epsT, 0.5, 0.1)
	if err != nil {
		t.Fatalf("DiffusionStep: %v", err)
	}

	exp := []float32{0.51, 1.02, 1.53}
	for i, v := range exp {
		if math.Abs(float64(out.data[i]-v)) > 1e-5 {
			t.Fatalf("out[%d]=%v, want %v", i, out.data[i], v)
		}
	}
}

func TestDiffusionStep_Mismatch(t *testing.T) {
	x0Pred := NewOwned([]float32{1, 2}, []int64{2})
	eps := NewOwned([]float32{1, 2, 3}, []int64{3})

	_, err := DiffusionStep(x0Pred, eps, 0.5, 0.1)
	if err == nil {
		t.Fatal("expected error for mismatched lengths")
	}
}

func TestTopK(t *testing.T) {
	x := []float32{3, 1, 4, 1, 5, 9, 2, 6}
	xT := NewOwned(x, []int64{8})

	vals, idxs, err := TopK(xT, 3)
	if err != nil {
		t.Fatalf("TopK: %v", err)
	}

	if len(vals.shape) != 1 || vals.shape[0] != 3 {
		t.Fatalf("expected [3], got %v", vals.shape)
	}

	expVals := []float32{9, 6, 5}
	for i, v := range expVals {
		if math.Abs(float64(vals.data[i]-v)) > 1e-5 {
			t.Fatalf("vals[%d]=%v, want %v", i, vals.data[i], v)
		}
	}

	expIdxs := []float32{5, 7, 4}
	for i, v := range expIdxs {
		if math.Abs(float64(idxs.data[i]-v)) > 1e-5 {
			t.Fatalf("idxs[%d]=%v, want %v", i, idxs.data[i], v)
		}
	}
}

func TestTopK_k1(t *testing.T) {
	x := []float32{3, 1, 4, 1, 5, 9, 2, 6}
	xT := NewOwned(x, []int64{8})

	out, _, err := TopK(xT, 1)
	if err != nil {
		t.Fatalf("TopK k=1: %v", err)
	}

	if math.Abs(float64(out.data[0]-9)) > 1e-5 {
		t.Fatalf("out[0]=%v, want 9", out.data[0])
	}
}

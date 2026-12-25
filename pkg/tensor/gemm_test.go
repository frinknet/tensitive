package tensor

import (
	"math"
	"testing"
)

func TestOuterProduct(t *testing.T) {
	u := []float32{1, 2, 3}
	v := []float32{4, 5}

	out := OuterProduct(u, v, 3, 2)

	// [1*4, 1*5, 2*4, 2*5, 3*4, 3*5] = [4, 5, 8, 10, 12, 15]
	exp := []float32{4, 5, 8, 10, 12, 15}
	for i, v := range exp {
		if math.Abs(float64(out[i]-v)) > 1e-5 {
			t.Fatalf("out[%d]=%v, want %v", i, out[i], v)
		}
	}
}

func TestGemv(t *testing.T) {
	// x: [2, 3], W: [2, 3], b: [2]
	x := []float32{1, 2, 3, 4, 5, 6}
	xT := NewOwned(x, []int64{2, 3})

	W := []float32{
		1, 0, 0,   // out[0] = x[0]*1 + x[1]*0 + x[2]*0 = x[0]
		0, 1, 0,   // out[1] = x[0]*0 + x[1]*1 + x[2]*0 = x[1]
	}
	WT := NewOwned(W, []int64{2, 3})

	b := []float32{10, 20}
	bT := NewOwned(b, []int64{2})

	out, err := Gemv(xT, WT, bT)
	if err != nil {
		t.Fatalf("Gemv: %v", err)
	}

	if out.shape[0] != 2 || out.shape[1] != 2 {
		t.Fatalf("expected [2,2], got %v", out.shape)
	}

	// out[0] = x[0] + 10 = 1 + 10 = 11
	// out[1] = x[1] + 20 = 2 + 20 = 22
	// out[2] = x[3] + 10 = 4 + 10 = 14
	// out[3] = x[4] + 20 = 5 + 20 = 25
	exp := []float32{11, 22, 14, 25}
	for i, v := range exp {
		if math.Abs(float64(out.data[i]-v)) > 1e-5 {
			t.Fatalf("out[%d]=%v, want %v", i, out.data[i], v)
		}
	}
}

func TestGemv_NoBias(t *testing.T) {
	x := []float32{1, 2, 3}
	xT := NewOwned(x, []int64{1, 3})

	W := []float32{1, 2, 3}
	WT := NewOwned(W, []int64{1, 3})

	out, err := Gemv(xT, WT, nil)
	if err != nil {
		t.Fatalf("Gemv no bias: %v", err)
	}

	if out.shape[0] != 1 || out.shape[1] != 1 {
		t.Fatalf("expected [1,1], got %v", out.shape)
	}

	// out = 1*1 + 2*2 + 3*3 = 14
	if math.Abs(float64(out.data[0]-14)) > 1e-5 {
		t.Fatalf("out[0]=%v, want 14", out.data[0])
	}
}

func TestQuantizedMatMul_INT8(t *testing.T) {
	// x: [2, 2] int8, b: [2, 2] f32
	xT := NewOwned([]float32{1, 2, 3, 4}, []int64{2, 2})

	b := []float32{1, 0, 0, 1}
	bT := NewOwned(b, []int64{2, 2})

	out, err := QuantizedMatMul(xT, bT, "INT8", 1.0)
	if err != nil {
		t.Fatalf("QuantizedMatMul INT8: %v", err)
	}

	// out[0] = 1*1 + 2*0 = 1
	// out[1] = 1*0 + 2*1 = 2
	// out[2] = 3*1 + 4*0 = 3
	// out[3] = 3*0 + 4*1 = 4
	exp := []float32{1, 2, 3, 4}
	for i, v := range exp {
		if math.Abs(float64(out.data[i]-v)) > 1e-5 {
			t.Fatalf("out[%d]=%v, want %v", i, out.data[i], v)
		}
	}
}

func TestMatMulTernary(t *testing.T) {
	// x: [2, 2], W: [2, 2] ternary
	x := []float32{1, 2, 3, 4}
	xT := NewOwned(x, []int64{2, 2})

	WT := NewOwned([]float32{1, 0, 0, -1}, []int64{2, 2})

	out, err := MatMulTernary(xT, WT)
	if err != nil {
		t.Fatalf("MatMulTernary: %v", err)
	}

	if out.shape[0] != 2 || out.shape[1] != 2 {
		t.Fatalf("expected [2,2], got %v", out.shape)
	}

	// out[0] = 1*1 + 2*0 = 1
	// out[1] = 1*0 + 2*(-1) = -2
	// out[2] = 3*1 + 4*0 = 3
	// out[3] = 3*0 + 4*(-1) = -4
	exp := []float32{1, -2, 3, -4}
	for i, v := range exp {
		if math.Abs(float64(out.data[i]-v)) > 1e-5 {
			t.Fatalf("out[%d]=%v, want %v", i, out.data[i], v)
		}
	}
}

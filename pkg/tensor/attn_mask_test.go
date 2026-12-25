package tensor

import (
	"math"
	"testing"
)

func TestScaledDotProductAttn(t *testing.T) {
	// Simple 2x2 attention with identity-like values
	T := 2
	d := 2

	Q := []float32{1, 0, 0, 1}
	K := []float32{1, 0, 0, 1}
	V := []float32{10, 20, 30, 40}

	QT := NewOwned(Q, []int64{1, int64(T), int64(d)})
	KT := NewOwned(K, []int64{1, int64(T), int64(d)})
	VT := NewOwned(V, []int64{1, int64(T), int64(d)})

	out, err := ScaledDotProductAttn(QT, KT, VT)
	if err != nil {
		t.Fatalf("ScaledDotProductAttn: %v", err)
	}

	if len(out.shape) != 3 {
		t.Fatalf("expected rank 3, got %d", len(out.shape))
	}
	if out.shape[0] != 1 || out.shape[1] != 2 || out.shape[2] != 2 {
		t.Fatalf("expected [1,2,2], got %v", out.shape)
	}

	// Q[0]=[1,0], K[0]=[1,0] -> dot=1, K[1]=[0,1] -> dot=0
	// softmax([1/sqrt2, 0/sqrt2]) ≈ [0.622, 0.378]
	// out[0] = 0.622*10 + 0.378*30 = 6.22 + 11.34 = 17.56
	// Q[0]=[1,0] dot K[1]=[0,1] = 0, Q[0] dot K[0]=[1,0] = 1
	// Wait, Q*K^T: row i dot col j = Q[i] dot K[j]
	// Q[0]=[1,0]: dot K[0]=[1,0] = 1, dot K[1]=[0,1] = 0
	// softmax([1/sqrt2, 0]) ≈ [0.6225, 0.3775]
	// out[0,:] = 0.6225*V[0] + 0.3775*V[1] = 0.6225*[10,20] + 0.3775*[30,40]
	//          = [6.225+11.325, 12.45+15.1] = [17.55, 27.55]

	sqrt2 := math.Sqrt(2)
	s0 := 1.0 / sqrt2
	e0 := math.Exp(s0)
	e1 := math.Exp(0.0)
	sum := e0 + e1
	w0 := float32(e0 / sum)
	w1 := float32(e1 / sum)

	exp0 := w0*10 + w1*30
	exp1 := w0*20 + w1*40

	if math.Abs(float64(out.data[0]-exp0)) > 1e-3 {
		t.Fatalf("out[0][0]=%v, want ~%v", out.data[0], exp0)
	}
	if math.Abs(float64(out.data[1]-exp1)) > 1e-3 {
		t.Fatalf("out[0][1]=%v, want ~%v", out.data[1], exp1)
	}
// Q[1]=[0,1], K[0]=[1,0] → dot=0, K[1]=[0,1] → dot=1
	// softmax([0, 1/sqrt2]) → w0=0.330, w1=0.670
	// out[1,:] = 0.330*[10,20] + 0.670*[30,40] = [23.40, 33.40]
	w0q1 := float32(e1 / sum) // weight for K[0]
	w1q1 := float32(e0 / sum) // weight for K[1]

	if math.Abs(float64(out.data[2]-(w0q1*10+w1q1*30))) > 1e-3 {
		t.Fatalf("out[1][0]=%v, want ~%v", out.data[2], w0q1*10+w1q1*30)
	}
	if math.Abs(float64(out.data[3]-(w0q1*20+w1q1*40))) > 1e-3 {
		t.Fatalf("out[1][1]=%v, want ~%v", out.data[3], w0q1*20+w1q1*40)
	}
}

func TestBuildMaskPyramid(t *testing.T) {
	// Simple 4x4 object ID map with 2 slots
	objID := []float32{
		0, 0, 1, 1,
		0, 0, 1, 1,
		0, 0, 1, 1,
		0, 0, 1, 1,
	}
	objT := NewOwned(objID, []int64{1, 4, 4})

	slots, err := BuildMaskPyramid(objT, 2)
	if err != nil {
		t.Fatalf("BuildMaskPyramid: %v", err)
	}

	if len(slots) != 3 {
		t.Fatalf("expected 3 slots (0,1,7), got %d", len(slots))
	}

	// Slot 0 at resolution H/8=0, W/8=0 -> skip (too small)
	// Slot 0 at H/16=0 -> skip
	// Slot 0 at H/32=0 -> skip
	// Slot 0 at H/64=0 -> skip
	// All resolutions are 0 for 4x4 input, so slots will be empty

	// Use larger input
	objID2 := make([]float32, 64*64)
	for i := range objID2 {
		_ = i / 64
		x := i % 64
		if x < 32 {
			objID2[i] = 0
		} else {
			objID2[i] = 1
		}
	}
	objT2 := NewOwned(objID2, []int64{1, 64, 64})

	slots2, err := BuildMaskPyramid(objT2, 2)
	if err != nil {
		t.Fatalf("BuildMaskPyramid large: %v", err)
	}

	// Resolution 8x8: left half slot 0, right half slot 1
	s0 := slots2[0][0] // 8x8 mask for slot 0
	if s0 == nil {
		t.Fatal("expected slot 0 resolution 0")
	}
	if s0.shape[0] != 1 || s0.shape[1] != 8 || s0.shape[2] != 8 || s0.shape[3] != 1 {
		t.Fatalf("expected [1,8,8,1], got %v", s0.shape)
	}

	// Left 4 columns should be 1.0 (all slot 0), right 4 should be 0.0
	for y := 0; y < 8; y++ {
		for x := 0; x < 8; x++ {
			idx := y*8 + x
			exp := float32(1.0)
			if x >= 4 {
				exp = 0.0
			}
			if math.Abs(float64(s0.data[idx]-exp)) > 1e-5 {
				t.Fatalf("slot0[8x8][%d,%d]=%v, want %v", y, x, s0.data[idx], exp)
			}
		}
	}

	// Slot 1 should be inverted
	s1 := slots2[1][0]
	for y := 0; y < 8; y++ {
		for x := 0; x < 8; x++ {
			idx := y*8 + x
			exp := float32(0.0)
			if x >= 4 {
				exp = 1.0
			}
			if math.Abs(float64(s1.data[idx]-exp)) > 1e-5 {
				t.Fatalf("slot1[8x8][%d,%d]=%v, want %v", y, x, s1.data[idx], exp)
			}
		}
	}

	// Slot 7 (global) should be all 1.0
	s7 := slots2[7][0]
	for i, v := range s7.data {
		if math.Abs(float64(v)-1.0) > 1e-5 {
			t.Fatalf("slot7[%d]=%v, want 1.0", i, v)
		}
	}
}

func TestRegionalCrossAttn8(t *testing.T) {
	// Simple test: single query, single key slot

	Q := []float32{1, 0}
	K := []float32{1, 0}
	V := []float32{5, 10}

	QT := NewOwned(Q, []int64{1, 1, 2})
	KT := NewOwned(K, []int64{1, 1, 2})
	VT := NewOwned(V, []int64{1, 1, 2})

	KSlots := map[int][]*Tensor{0: {KT}}
	VSlots := map[int][]*Tensor{0: {VT}}
	// Mask all ones (active)
	maskData := []float32{1}
	MT := NewOwned(maskData, []int64{1, 1, 1, 1})
	maskPyramid := map[int][]*Tensor{0: {MT}}
	slotMask := []bool{true, false, false, false, false, false, false, false}

	out, err := RegionalCrossAttn8(QT, KSlots, VSlots, maskPyramid, slotMask)
	if err != nil {
		t.Fatalf("RegionalCrossAttn8: %v", err)
	}

	if len(out.shape) != 3 {
		t.Fatalf("expected rank 3, got %d", len(out.shape))
	}
	if out.shape[0] != 1 || out.shape[1] != 1 || out.shape[2] != 2 {
		t.Fatalf("expected [1,1,2], got %v", out.shape)
	}

	// Q=[1,0], K=[1,0] -> dot=1, scale=1/sqrt(2)
	// softmax([1/sqrt2]) = 1.0 (single key)
	// out = 1.0 * V = [5, 10]
	if math.Abs(float64(out.data[0]-5)) > 1e-5 {
		t.Fatalf("out[0]=%v, want 5", out.data[0])
	}
	if math.Abs(float64(out.data[1]-10)) > 1e-5 {
		t.Fatalf("out[1]=%v, want 10", out.data[1])
	}
}

func TestCausalMask(t *testing.T) {
	m := CausalMask(4)

	if len(m.shape) != 4 || m.shape[0] != 1 || m.shape[1] != 4 || m.shape[2] != 4 || m.shape[3] != 1 {
		t.Fatalf("expected [1,4,4,1], got %v", m.shape)
	}

	// Lower triangular including diagonal
	exp := []float32{
		1, 0, 0, 0,
		1, 1, 0, 0,
		1, 1, 1, 0,
		1, 1, 1, 1,
	}
	for i, v := range exp {
		if math.Abs(float64(m.data[i]-v)) > 1e-5 {
			t.Fatalf("mask[%d]=%v, want %v", i, m.data[i], v)
		}
	}
}

func TestSlidingWindowMask(t *testing.T) {
	// Window size 1 on T=4: each position attends to itself and immediate neighbors
	m := SlidingWindowMask(4, 1)

	if len(m.shape) != 4 || m.shape[0] != 1 || m.shape[1] != 4 || m.shape[2] != 4 || m.shape[3] != 1 {
		t.Fatalf("expected [1,4,4,1], got %v", m.shape)
	}

	exp := []float32{
		1, 1, 0, 0,
		1, 1, 1, 0,
		0, 1, 1, 1,
		0, 0, 1, 1,
	}
	for i, v := range exp {
		if math.Abs(float64(m.data[i]-v)) > 1e-5 {
			t.Fatalf("mask[%d]=%v, want %v", i, m.data[i], v)
		}
	}
}

func TestRoPE1D(t *testing.T) {
	// Input [1, 2, 4] - two tokens, 4 dims each
	x := []float32{
		1, 0, 0, 0,   // t=0
		0, 1, 0, 0,   // t=1
	}
	xT := NewOwned(x, []int64{1, 2, 4})

	out, err := RoPE1D(xT)
	if err != nil {
		t.Fatalf("RoPE1D: %v", err)
	}

	if len(out.shape) != 3 || out.shape[0] != 1 || out.shape[1] != 2 || out.shape[2] != 4 {
		t.Fatalf("expected [1,2,4], got %v", out.shape)
	}

	// For t=0: theta=0, cos=1, sin=0 -> output unchanged
	// k=0: theta=0 -> [1, 0] -> [1, 0]
	// k=1: theta=0 -> [0, 0] -> [0, 0]
	// So out[0:4] should equal [1, 0, 0, 0]
	if math.Abs(float64(out.data[0]-1)) > 1e-5 {
		t.Fatalf("out[0]=%v, want 1", out.data[0])
	}
	if math.Abs(float64(out.data[1]-0)) > 1e-5 {
		t.Fatalf("out[1]=%v, want 0", out.data[1])
	}

	// For t=1: k=0: theta=1/10000^(0/4)=1/1=1 -> cos(1), sin(1)
	//   x0=0, x1=1 -> out0 = 0*cos(1) - 1*sin(1) = -sin(1)
	//   out1 = 0*sin(1) + 1*cos(1) = cos(1)
	exp0 := -math.Sin(1)
	exp1 := math.Cos(1)
	if math.Abs(float64(out.data[4])-exp0) > 1e-5 {
		t.Fatalf("out[4]=%v, want ~%v", out.data[4], exp0)
	}
	if math.Abs(float64(out.data[5])-exp1) > 1e-5 {
		t.Fatalf("out[5]=%v, want ~%v", out.data[5], exp1)
	}
}

func TestALiBi(t *testing.T) {
	// Scores [1, 3, 3] - all zeros
	scores := []float32{0, 0, 0, 0, 0, 0, 0, 0, 0}
	scoresT := NewOwned(scores, []int64{1, 3, 3})

	// mStart=1.0
	//   [0, -1, -2]
	//   [-1, 0, -1]
	//   [-2, -1, 0]
	out, err := ALiBi(scoresT, 1.0)
	if err != nil {
		t.Fatalf("ALiBi: %v", err)
	}

	if len(out.shape) != 3 || out.shape[0] != 1 || out.shape[1] != 3 || out.shape[2] != 3 {
		t.Fatalf("expected [1,3,3], got %v", out.shape)
	}

	exp := []float32{0, -1, -2, -1, 0, -1, -2, -1, 0}
	for i, v := range exp {
		if math.Abs(float64(out.data[i]-v)) > 1e-5 {
			t.Fatalf("alibi[%d]=%v, want %v", i, out.data[i], v)
		}
	}
}


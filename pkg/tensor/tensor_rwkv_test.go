package tensor

import (
	"math"
	"testing"
)

func TestTokenShift(t *testing.T) {
	// Input [T=3, C=6] with shift=2
	x := []float32{
		1, 2, 3, 4, 5, 6,   // t=0
		7, 8, 9, 10, 11, 12, // t=1
		13, 14, 15, 16, 17, 18, // t=2
	}
	xT := NewOwned(x, []int64{3, 6})

	out, err := TokenShift(xT, 2)
	if err != nil {
		t.Fatalf("TokenShift: %v", err)
	}

	if len(out.shape) != 2 || out.shape[0] != 3 || out.shape[1] != 6 {
		t.Fatalf("expected [3,6], got %v", out.shape)
	}

	// t=0: group1=[0,0] (zero-filled), group2=[3,4] (kept), group3=[5,6] (kept)
	// t=1: group1=[1,2] (from t=0), group2=[9,10] (kept), group3=[11,12] (kept)
	// t=2: group1=[7,8] (from t=1), group2=[15,16] (kept), group3=[17,18] (kept)
	exp := []float32{
		0, 0, 3, 4, 5, 6,   // t=0
		1, 2, 9, 10, 11, 12, // t=1
		7, 8, 15, 16, 17, 18, // t=2
	}
	for i, v := range exp {
		if math.Abs(float64(out.data[i]-v)) > 1e-5 {
			t.Fatalf("out[%d]=%v, want %v", i, out.data[i], v)
		}
	}
}

func TestWKVDecay(t *testing.T) {
	// Input [T=3, d=2]
	x := []float32{1, 2, 3, 4, 5, 6}
	xT := NewOwned(x, []int64{3, 2})

	// decay=0.5 per channel
	decay := []float32{0.5, 0.5}
	decayT := NewOwned(decay, []int64{2})

	out, err := WKVDecay(xT, decayT)
	if err != nil {
		t.Fatalf("WKVDecay: %v", err)
	}

// t=0: state=[0,0] → state=[0.5*0+1, 0.5*0+2] = [1, 2]
	// t=1: state=[0.5*1+3, 0.5*2+4] = [3.5, 5]
	// t=2: state=[0.5*3.5+5, 0.5*5+6] = [6.75, 8.5]
	exp := []float32{1, 2, 3.5, 5, 6.75, 8.5}
	for i, v := range exp {
		if math.Abs(float64(out.data[i]-v)) > 1e-5 {
			t.Fatalf("out[%d]=%v, want %v", i, out.data[i], v)
		}
	}
}

func TestWKVDecay_ScalarDecay(t *testing.T) {
	x := []float32{1, 2, 3, 4}
	xT := NewOwned(x, []int64{2, 2})

	// scalar decay=0.5
	decay := []float32{0.5}
	decayT := NewOwned(decay, []int64{1})

	out, err := WKVDecay(xT, decayT)
	if err != nil {
		t.Fatalf("WKVDecay scalar: %v", err)
	}

	// t=0: state=[1, 2]
	// t=1: state=[0.5*1+3, 0.5*2+4] = [3.5, 5]
	exp := []float32{1, 2, 3.5, 5}
	for i, v := range exp {
		if math.Abs(float64(out.data[i]-v)) > 1e-5 {
			t.Fatalf("out[%d]=%v, want %v", i, out.data[i], v)
		}
	}
}

func TestWKV6(t *testing.T) {
	// x=[T=2, d=2], key=[T=2, d=2]
	x := []float32{1, 2, 3, 4}
	key := []float32{0.5, 0.5, 0.5, 0.5}
	xT := NewOwned(x, []int64{2, 2})
	keyT := NewOwned(key, []int64{2, 2})

	// decay=0.5
	decay := []float32{0.5, 0.5}
	decayT := NewOwned(decay, []int64{2})

	out, err := WKV6(xT, keyT, decayT)
	if err != nil {
		t.Fatalf("WKV6: %v", err)
	}

	// t=0: state=[0.5*0+1*0.5, 0.5*0+2*0.5] = [0.5, 1]
	//   L1=1.5, inv=1/2.5=0.4, wkv=[0.5*0.4, 1*0.4] = [0.2, 0.4]
	// t=1: state=[0.5*0.5+3*0.5, 0.5*1+4*0.5] = [1.75, 2.5]
	//   L1=4.25, inv=1/5.25≈0.1905, wkv=[1.75*0.1905, 2.5*0.1905] ≈ [0.333, 0.476]
	exp0 := []float32{0.2, 0.4}
	for i, v := range exp0 {
		if math.Abs(float64(out.data[i]-v)) > 1e-5 {
			t.Fatalf("out[%d]=%v, want %v", i, out.data[i], v)
		}
	}

	inv := 1.0 / 5.25
	exp1 := []float32{1.75 * float32(inv), 2.5 * float32(inv)}
	for i, v := range exp1 {
		if math.Abs(float64(out.data[2+i]-v)) > 1e-4 {
			t.Fatalf("out[%d]=%v, want ~%v", 2+i, out.data[2+i], v)
		}
	}
}

func TestWKV7(t *testing.T) {
	// x=[T=2, d=2], key=[T=2, d=2], gate=[T=2, d=2]
	x := []float32{1, 2, 3, 4}
	key := []float32{0.5, 0.5, 0.5, 0.5}
	gate := []float32{1, 1, 1, 1}  // all ones = same as WKV6
	xT := NewOwned(x, []int64{2, 2})
	keyT := NewOwned(key, []int64{2, 2})
	gateT := NewOwned(gate, []int64{2, 2})

	decay := []float32{0.5, 0.5}
	decayT := NewOwned(decay, []int64{2})

	out, err := WKV7(xT, keyT, gateT, decayT)
	if err != nil {
		t.Fatalf("WKV7: %v", err)
	}

	// Same as WKV6 since gate=1
	exp0 := []float32{0.2, 0.4}
	for i, v := range exp0 {
		if math.Abs(float64(out.data[i]-v)) > 1e-5 {
			t.Fatalf("out[%d]=%v, want %v", i, out.data[i], v)
		}
	}

	inv := 1.0 / 5.25
	exp1 := []float32{1.75 * float32(inv), 2.5 * float32(inv)}
	for i, v := range exp1 {
		if math.Abs(float64(out.data[2+i]-v)) > 1e-4 {
			t.Fatalf("out[%d]=%v, want ~%v", 2+i, out.data[2+i], v)
		}
	}
}

func TestHeadGroupNorm(t *testing.T) {
	// Input [1, 2, 1, 2] with 2 groups (1 head per group)
	x := []float32{
		1, 2,   // h=0
		3, 4,   // h=1
	}
	xT := NewOwned(x, []int64{1, 2, 1, 2})

	// No gamma/beta, eps=0
	out, err := HeadGroupNorm(xT, nil, nil, 2, 0)
	if err != nil {
		t.Fatalf("HeadGroupNorm: %v", err)
	}

	if len(out.shape) != 4 {
		t.Fatalf("expected rank 4, got %d", len(out.shape))
	}

	// Group 0 (h=0): [1, 2] → mean=1.5, var=0.25, invStd=2
	//   out[0] = (1-1.5)*2 = -1
	//   out[1] = (2-1.5)*2 = 1
	// Group 1 (h=1): [3, 4] → mean=3.5, var=0.25, invStd=2
	//   out[2] = (3-3.5)*2 = -1
	//   out[3] = (4-3.5)*2 = 1
	exp := []float32{-1, 1, -1, 1}
	for i, v := range exp {
		if math.Abs(float64(out.data[i]-v)) > 1e-5 {
			t.Fatalf("out[%d]=%v, want %v", i, out.data[i], v)
		}
	}
}

func TestSquaredReLU(t *testing.T) {
	x := []float32{-2, -1, 0, 1, 2}
	xT := NewOwned(x, []int64{5})

	out, err := SquaredReLU(xT)
	if err != nil {
		t.Fatalf("SquaredReLU: %v", err)
	}

	exp := []float32{0, 0, 0, 1, 4}
	for i, v := range exp {
		if math.Abs(float64(out.data[i]-v)) > 1e-5 {
			t.Fatalf("out[%d]=%v, want %v", i, out.data[i], v)
		}
	}
}

func TestSelectiveScan(t *testing.T) {
	// x: [1, 3, 2], A: [2], B: [3, 2], C: [3, 2], D: [2]
	x := []float32{
		1, 2,   // t=0
		3, 4,   // t=1
		5, 6,   // t=2
	}
	xT := NewOwned(x, []int64{1, 3, 2})

	A := []float32{0.5, 0.5}
	AT := NewOwned(A, []int64{2})

	B := []float32{
		1, 0,   // t=0
		0, 1,   // t=1
		1, 1,   // t=2
	}
	BT := NewOwned(B, []int64{3, 2})

	C := []float32{
		1, 0,   // t=0
		0, 1,   // t=1
		1, 1,   // t=2
	}
	CT := NewOwned(C, []int64{3, 2})

	D := []float32{0.1, 0.2}
	DT := NewOwned(D, []int64{2})

	out, err := SelectiveScan(xT, AT, BT, CT, DT)
	if err != nil {
		t.Fatalf("SelectiveScan: %v", err)
	}

	if out.shape[0] != 1 || out.shape[1] != 3 || out.shape[2] != 2 {
		t.Fatalf("expected [1,3,2], got %v", out.shape)
	}

	// t=0: h = [0.5*0 + 1*1, 0.5*0 + 0*2] = [1, 0]
	//   y = [1*1 + 0.1*1, 0*0 + 0.2*2] = [1.1, 0.4]
	// t=1: h = [0.5*1 + 0*3, 0.5*0 + 1*4] = [0.5, 4]
	//   y = [0*0.5 + 0.1*3, 1*4 + 0.2*4] = [0.3, 4.8]
	// t=2: h = [0.5*0.5 + 1*5, 0.5*4 + 1*6] = [5.25, 8]
	//   y = [1*5.25 + 0.1*5, 1*8 + 0.2*6] = [5.75, 9.2]
	exp := []float32{1.1, 0.4, 0.3, 4.8, 5.75, 9.2}
	for i, v := range exp {
		if math.Abs(float64(out.data[i]-v)) > 1e-5 {
			t.Fatalf("out[%d]=%v, want %v", i, out.data[i], v)
		}
	}
}

func TestLSTMCell(t *testing.T) {
	// Single step, B=1, D_in=2, D_hid=2
	x := []float32{1, 2}
	xT := NewOwned(x, []int64{1, 2})

	hPrev := []float32{0, 0}
	hPrevT := NewOwned(hPrev, []int64{1, 2})

	cPrev := []float32{0, 0}
	cPrevT := NewOwned(cPrev, []int64{1, 2})

	// Wf: [D_in+D_hid, D_hid] = [4, 2], all zeros except Wf[0,0]=1
	Wf := []float32{1, 0, 0, 0, 0, 0, 0, 0}
	WfT := NewOwned(Wf, []int64{2, 4})

	// Wi: all zeros
	Wi := make([]float32, 8)
	WiT := NewOwned(Wi, []int64{2, 4})

	// Wo: all zeros
	Wo := make([]float32, 8)
	WoT := NewOwned(Wo, []int64{2, 4})

	// Wg: all zeros
	Wg := make([]float32, 8)
	WgT := NewOwned(Wg, []int64{2, 4})

	// Biases: bf=[0,0], bi=[0,0], bo=[0,0], bg=[0,0]
	bf := NewOwned([]float32{0, 0}, []int64{2})
	bi := NewOwned([]float32{0, 0}, []int64{2})
	bo := NewOwned([]float32{0, 0}, []int64{2})
	bg := NewOwned([]float32{0, 0}, []int64{2})

	hNext, cNext, err := LSTMCell(xT, hPrevT, cPrevT, WfT, WiT, WoT, WgT, bf, bi, bo, bg)
	if err != nil {
		t.Fatalf("LSTMCell: %v", err)
	}

	if hNext.shape[0] != 1 || hNext.shape[1] != 2 {
		t.Fatalf("expected h [1,2], got %v", hNext.shape)
	}
	if cNext.shape[0] != 1 || cNext.shape[1] != 2 {
		t.Fatalf("expected c [1,2], got %v", cNext.shape)
	}

	// xh = [1, 2, 0, 0]
	// f = sigmoid(xh @ Wf + bf) = sigmoid([1*1+0+0+0, 0]) = sigmoid([1, 0]) = [0.7311, 0.5]
	// i = sigmoid(0) = [0.5, 0.5]
	// o = sigmoid(0) = [0.5, 0.5]
	// g = tanh(0) = [0, 0]
	// c = f*0 + i*g = [0, 0]
	// h = o * tanh(c) = [0, 0]

	if math.Abs(float64(cNext.data[0])) > 1e-5 {
		t.Fatalf("c[0]=%v, want 0", cNext.data[0])
	}
	if math.Abs(float64(cNext.data[1])) > 1e-5 {
		t.Fatalf("c[1]=%v, want 0", cNext.data[1])
	}
	if math.Abs(float64(hNext.data[0])) > 1e-5 {
		t.Fatalf("h[0]=%v, want 0", hNext.data[0])
	}
	if math.Abs(float64(hNext.data[1])) > 1e-5 {
		t.Fatalf("h[1]=%v, want 0", hNext.data[1])
	}
}

func TestGRUCell(t *testing.T) {
	// Single step, B=1, D_in=2, D_hid=2
	x := []float32{1, 2}
	xT := NewOwned(x, []int64{1, 2})

	hPrev := []float32{0, 0}
	hPrevT := NewOwned(hPrev, []int64{1, 2})

	// Wz: [4, 2], all zeros except Wz[0,0]=1
	Wz := []float32{1, 0, 0, 0, 0, 0, 0, 0}
	WzT := NewOwned(Wz, []int64{2, 4})

	// Wr: all zeros
	Wr := make([]float32, 8)
	WrT := NewOwned(Wr, []int64{2, 4})

	// Wn: all zeros
	Wn := make([]float32, 8)
	WnT := NewOwned(Wn, []int64{2, 4})

	// Biases: all zeros
	bz := NewOwned([]float32{0, 0}, []int64{2})
	br := NewOwned([]float32{0, 0}, []int64{2})
	bn := NewOwned([]float32{0, 0}, []int64{2})

	hNext, err := GRUCell(xT, hPrevT, WzT, WrT, WnT, bz, br, bn)
	if err != nil {
		t.Fatalf("GRUCell: %v", err)
	}

	if hNext.shape[0] != 1 || hNext.shape[1] != 2 {
		t.Fatalf("expected h [1,2], got %v", hNext.shape)
	}

	// xh = [1, 2, 0, 0]
	// z = sigmoid(xh @ Wz + bz) = sigmoid([1*1+0+0+0, 0]) = sigmoid([1, 0]) = [0.7311, 0.5]
	// r = sigmoid(0) = [0.5, 0.5]
	// n = tanh(0) = [0, 0]
	// h = (1-z)*h_prev + z*n = (1-z)*0 + z*0 = [0, 0]

	if math.Abs(float64(hNext.data[0])) > 1e-5 {
		t.Fatalf("h[0]=%v, want 0", hNext.data[0])
	}
	if math.Abs(float64(hNext.data[1])) > 1e-5 {
		t.Fatalf("h[1]=%v, want 0", hNext.data[1])
	}
}

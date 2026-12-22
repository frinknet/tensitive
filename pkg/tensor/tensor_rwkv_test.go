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

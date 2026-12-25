package tensor

import (
	"math"
	"testing"
)

func TestConv1D(t *testing.T) {
	// Input [1, 5, 1], weight [3, 1, 1], stride 1, pad 0, dilation 1
	x := []float32{1, 2, 3, 4, 5}
	xT := NewOwned(x, []int64{1, 5, 1})

	w := []float32{1, 0, -1}
	wT := NewOwned(w, []int64{3, 1, 1})

	out, err := Conv1D(xT, wT, nil, 1, 0, 1)
	if err != nil {
		t.Fatalf("Conv1D: %v", err)
	}

	if out.shape[0] != 1 || out.shape[1] != 3 || out.shape[2] != 1 {
		t.Fatalf("expected [1, 3, 1], got %v", out.shape)
	}

	// t=0: 1*1 + 2*0 + 3*(-1) = -2
	// t=1: 2*1 + 3*0 + 4*(-1) = -2
	// t=2: 3*1 + 4*0 + 5*(-1) = -2
	exp := []float32{-2, -2, -2}
	for i, v := range exp {
		if math.Abs(float64(out.data[i]-v)) > 1e-5 {
			t.Fatalf("out[%d]=%v, want %v", i, out.data[i], v)
		}
	}
}

func TestConv1D_Pad1(t *testing.T) {
	// Input [1, 3, 1], weight [3, 1, 1], stride 1, pad 1
	x := []float32{1, 2, 3}
	xT := NewOwned(x, []int64{1, 3, 1})

	w := []float32{1, 0, 0}
	wT := NewOwned(w, []int64{3, 1, 1})

	out, err := Conv1D(xT, wT, nil, 1, 1, 1)
	if err != nil {
		t.Fatalf("Conv1D pad1: %v", err)
	}

	if out.shape[0] != 1 || out.shape[1] != 3 || out.shape[2] != 1 {
		t.Fatalf("expected [1, 3, 1], got %v", out.shape)
	}

	// With pad=1, kernel [1,0,0]:
	// t=0: ti=-1(pad)=0, ti=0:x[0]*0=0, ti=1:x[1]*0=0  -> 0
	// t=1: ti=0:x[0]*1=1, ti=1:x[1]*0=0, ti=2:x[2]*0=0  -> 1
	// t=2: ti=1:x[1]*1=2, ti=2:x[2]*0=0  -> 2
	exp := []float32{0, 1, 2}
	for i, v := range exp {
		if math.Abs(float64(out.data[i]-v)) > 1e-5 {
			t.Fatalf("out[%d]=%v, want %v", i, out.data[i], v)
		}
	}
}

func TestConv1D_Channels(t *testing.T) {
	// Input [1, 2, 2], weight [2, 2, 3], stride 1, pad 0
	// T=2, Cin=2, K=2, Cout=3
	x := []float32{1, 2, 3, 4}
	xT := NewOwned(x, []int64{1, 2, 2})

	w := []float32{
		1, 2, 3,   // co=0: ci0=[1,2], ci1=[3]
		4, 5, 6,   // ci=0: k=1 -> [4,5,6]
		7, 8, 9,   // co=1: ci0=[7,8], ci1=[9]
		10, 11, 12, // ci=1: k=1 -> [10,11,12]
	}
	wT := NewOwned(w, []int64{2, 2, 3})

	out, err := Conv1D(xT, wT, nil, 1, 0, 1)
	if err != nil {
		t.Fatalf("Conv1D channels: %v", err)
	}

	if out.shape[0] != 1 || out.shape[1] != 1 || out.shape[2] != 3 {
		t.Fatalf("expected [1, 1, 3], got %v", out.shape)
	}

	// t=0: c0 = 1*1+2*4+3*7+4*10 = 1+8+21+40 = 70
	//      c1 = 1*2+2*5+3*8+4*11 = 2+10+24+44 = 80
	//      c2 = 1*3+2*6+3*9+4*12 = 3+12+27+48 = 90
	exp := []float32{70, 80, 90}
	for i, v := range exp {
		if math.Abs(float64(out.data[i]-v)) > 1e-5 {
			t.Fatalf("out[%d]=%v, want %v", i, out.data[i], v)
		}
	}
}

func TestConvTranspose1D(t *testing.T) {
	// Input [1, 2, 1], weight [2, 1, 1], stride 2, pad 0
	// Output T = (2-1)*2 + 2 = 4
	x := []float32{1, 2}
	xT := NewOwned(x, []int64{1, 2, 1})

	w := []float32{1, 2}
	wT := NewOwned(w, []int64{2, 1, 1})

	out, err := ConvTranspose1D(xT, wT, nil, 2, 0)
	if err != nil {
		t.Fatalf("ConvTranspose1D: %v", err)
	}

	if out.shape[0] != 1 || out.shape[1] != 4 || out.shape[2] != 1 {
		t.Fatalf("expected [1, 4, 1], got %v", out.shape)
	}

	// t0=0 -> out[0]=1, out[1]=2
	// t0=1 -> out[2]=2, out[3]=4
	exp := []float32{1, 2, 2, 4}
	for i, v := range exp {
		if math.Abs(float64(out.data[i]-v)) > 1e-5 {
			t.Fatalf("out[%d]=%v, want %v", i, out.data[i], v)
		}
	}
}

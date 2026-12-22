package tensor

import (
	"math"
	"testing"
)

func TestConv2D_NHWC_1x1(t *testing.T) {
	// 1x1 convolution: each output channel is a weighted sum of input channels
	x := []float32{
		1, 2, 3, 4,   // n=0,h=0,w=0,c=0..3
		5, 6, 7, 8,   // n=0,h=0,w=1
		9, 10, 11, 12, // n=0,h=1,w=0
		13, 14, 15, 16, // n=0,h=1,w=1
	}
	xT := NewOwned(x, []int64{1, 2, 2, 4})

	// weight [1, 1, 4, 2]: cin=4, cout=2
	w := []float32{
		1, 0,   // co=0: ci=0->1, ci=1->0
		0, 1,   // ci=1->0, ci=1->1
		1, 0,   // ci=2->1, ci=3->0
		0, 1,   // ci=3->0, ci=3->1
	}
	wT := NewOwned(w, []int64{1, 1, 4, 2})

	// bias [2]
	b := []float32{10, 100}
	bT := NewOwned(b, []int64{2})

	out, err := Conv2D_NHWC(xT, wT, bT, 1, 0)
	if err != nil {
		t.Fatalf("Conv2D_NHWC 1x1: %v", err)
	}

	if len(out.shape) != 4 {
		t.Fatalf("expected rank 4, got %d", len(out.shape))
	}
	if out.shape[0] != 1 || out.shape[1] != 2 || out.shape[2] != 2 || out.shape[3] != 2 {
		t.Fatalf("expected shape [1,2,2,2], got %v", out.shape)
	}

	// n=0,h=0,w=0: out[0,0,0,0] = 1*1+2*0+3*1+4*0 + 10 = 4+10 = 14
	// n=0,h=0,w=0: out[0,0,0,1] = 1*0+2*1+3*0+4*1 + 100 = 6+100 = 106
	// n=0,h=0,w=1: out[0,0,1,0] = 5*1+6*0+7*1+8*0 + 10 = 12+10 = 22
	// n=0,h=0,w=1: out[0,0,1,1] = 5*0+6*1+7*0+8*1 + 100 = 14+100 = 114
	// n=0,h=1,w=0: out[0,1,0,0] = 9*1+10*0+11*1+12*0 + 10 = 20+10 = 30
	// n=0,h=1,w=0: out[0,1,0,1] = 9*0+10*1+11*0+12*1 + 100 = 22+100 = 122
	// n=0,h=1,w=1: out[0,1,1,0] = 13*1+14*0+15*1+16*0 + 10 = 28+10 = 38
	// n=0,h=1,w=1: out[0,1,1,1] = 13*0+14*1+15*0+16*1 + 100 = 30+100 = 130
		exp := []float32{14, 106, 22, 114, 30, 122, 38, 130}
	for i, v := range exp {
		if math.Abs(float64(out.data[i]-v)) > 1e-5 {
			t.Fatalf("out[%d]=%v, want %v", i, out.data[i], v)
		}
	}
}

func TestConv2D_NHWC_3x3_stride1_pad1(t *testing.T) {
	// Single channel 3x3 input, identity kernel (center=1, others=0)
	x := []float32{
		1, 2, 3,
		4, 5, 6,
		7, 8, 9,
	}
	xT := NewOwned(x, []int64{1, 3, 3, 1})

	// weight [3, 3, 1, 1]: center=1
	w := make([]float32, 9)
	w[4] = 1 // center
	wT := NewOwned(w, []int64{3, 3, 1, 1})

	out, err := Conv2D_NHWC(xT, wT, nil, 1, 1)
	if err != nil {
		t.Fatalf("Conv2D_NHWC 3x3: %v", err)
	}

	if out.shape[0] != 1 || out.shape[1] != 3 || out.shape[2] != 3 || out.shape[3] != 1 {
		t.Fatalf("expected [1,3,3,1], got %v", out.shape)
	}

	// With pad=1 and center kernel=1, output equals input (identity)
	exp := []float32{
		1, 2, 3,
		4, 5, 6,
		7, 8, 9,
	}
	for i, v := range exp {
		if math.Abs(float64(out.data[i]-v)) > 1e-5 {
			t.Fatalf("out[%d]=%v, want %v", i, out.data[i], v)
		}
	}
}

func TestConv2D_NHWC_3x3_stride2_pad1(t *testing.T) {
	// 5x5 input, stride 2, pad 1 -> output 3x3
	x := make([]float32, 5*5)
	for i := range x {
		x[i] = float32(i + 1)
	}
	xT := NewOwned(x, []int64{1, 5, 5, 1})

	w := make([]float32, 9)
	w[4] = 1
	wT := NewOwned(w, []int64{3, 3, 1, 1})

	out, err := Conv2D_NHWC(xT, wT, nil, 2, 1)
	if err != nil {
		t.Fatalf("Conv2D_NHWC stride2: %v", err)
	}

	if out.shape[0] != 1 || out.shape[1] != 3 || out.shape[2] != 3 || out.shape[3] != 1 {
		t.Fatalf("expected [1,3,3,1], got %v", out.shape)
	}

	// Output [0,0] should be x[0,0]=1 (padded around)
	// Output [0,1] should be x[0,2]=3
	// Output [0,2] should be x[0,4]=5
	// Output [1,0] should be x[2,0]=11
	// etc.
	exp := []float32{1, 3, 5, 11, 13, 15, 21, 23, 25}
	for i, v := range exp {
		if math.Abs(float64(out.data[i]-v)) > 1e-5 {
			t.Fatalf("out[%d]=%v, want %v", i, out.data[i], v)
		}
	}
}

func TestUpsampleNearest2x(t *testing.T) {
	x := []float32{
		1, 2,   // h=0,w=0: c=0,1
		3, 4,   // h=0,w=1: c=0,1
		5, 6,   // h=1,w=0: c=0,1
		7, 8,   // h=1,w=1: c=0,1
	}
	xT := NewOwned(x, []int64{1, 2, 2, 2})

	out, err := UpsampleNearest2x(xT)
	if err != nil {
		t.Fatalf("UpsampleNearest2x: %v", err)
	}

	if out.shape[0] != 1 || out.shape[1] != 4 || out.shape[2] != 4 || out.shape[3] != 2 {
		t.Fatalf("expected [1,4,4,2], got %v", out.shape)
	}

	// Each 2x2 block should be filled with the source value
	// Row 0: [1,2,1,2,3,4,3,4]
	// Row 1: [1,2,1,2,3,4,3,4]
	// Row 2: [5,6,5,6,7,8,7,8]
	// Row 3: [5,6,5,6,7,8,7,8]
	exp := []float32{
		1, 2, 1, 2, 3, 4, 3, 4,
		1, 2, 1, 2, 3, 4, 3, 4,
		5, 6, 5, 6, 7, 8, 7, 8,
		5, 6, 5, 6, 7, 8, 7, 8,
	}
	for i, v := range exp {
		if math.Abs(float64(out.data[i]-v)) > 1e-5 {
			t.Fatalf("out[%d]=%v, want %v", i, out.data[i], v)
		}
	}
}

func TestPixelShuffle2x(t *testing.T) {
	// Input [1, 1, 1, 4] -> Output [1, 2, 2, 1]
	x := []float32{10, 20, 30, 40}
	xT := NewOwned(x, []int64{1, 1, 1, 4})

	out, err := PixelShuffle2x(xT)
	if err != nil {
		t.Fatalf("PixelShuffle2x: %v", err)
	}

	if out.shape[0] != 1 || out.shape[1] != 2 || out.shape[2] != 2 || out.shape[3] != 1 {
		t.Fatalf("expected [1,2,2,1], got %v", out.shape)
	}

	// DepthToSpace: [r=0,s=0]->ch0=10, [r=0,s=1]->ch1=20,
	//               [r=1,s=0]->ch2=30, [r=1,s=1]->ch3=40
	exp := []float32{10, 20, 30, 40}
	for i, v := range exp {
		if math.Abs(float64(out.data[i]-v)) > 1e-5 {
			t.Fatalf("out[%d]=%v, want %v", i, out.data[i], v)
		}
	}
}

func TestPixelShuffle2x_2x2_input(t *testing.T) {
	// Input [1, 2, 2, 4] -> Output [1, 4, 4, 1]
	x := make([]float32, 2*2*4)
	for i := range x {
		x[i] = float32(i + 1)
	}
	xT := NewOwned(x, []int64{1, 2, 2, 4})

	out, err := PixelShuffle2x(xT)
	if err != nil {
		t.Fatalf("PixelShuffle2x 2x2: %v", err)
	}

	if out.shape[0] != 1 || out.shape[1] != 4 || out.shape[2] != 4 || out.shape[3] != 1 {
		t.Fatalf("expected [1,4,4,1], got %v", out.shape)
	}

	// Spot check a few values
	// Input at (y=0,x=0): ch0=1, ch1=2, ch2=3, ch3=4
	// Output:
	// [0,0] = ch0 = 1
	// [0,1] = ch1 = 2
	// [1,0] = ch2 = 3
	// [1,1] = ch3 = 4
	if math.Abs(float64(out.data[0]-1)) > 1e-5 {
		t.Fatalf("out[0]=%v, want 1", out.data[0])
	}
	if math.Abs(float64(out.data[1]-2)) > 1e-5 {
		t.Fatalf("out[1]=%v, want 2", out.data[1])
	}
	if math.Abs(float64(out.data[4]-3)) > 1e-5 { // row 1, col 0
		t.Fatalf("out[4]=%v, want 3", out.data[4])
	}
	if math.Abs(float64(out.data[5]-4)) > 1e-5 { // row 1, col 1
		t.Fatalf("out[5]=%v, want 4", out.data[5])
	}
}

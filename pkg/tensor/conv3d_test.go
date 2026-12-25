package tensor

import (
	"math"
	"testing"
)

func TestConv3DBasic(t *testing.T) {
	// 1x1x1x1x1 input, 1x1x1x1x1 weight -> output = input * weight
	x := NewOwned([]float32{2}, []int64{1, 1, 1, 1, 1})
	w := NewOwned([]float32{3}, []int64{1, 1, 1, 1, 1})
	out, err := Conv3D(x, w, nil, 1, 1, 1, 0, 0, 0)
	if err != nil {
		t.Fatalf("Conv3D: %v", err)
	}
	if len(out.RawData()) != 1 || out.RawData()[0] != 6 {
		t.Fatalf("out=%v, want 6", out.RawData())
	}
}

func TestConv3DStride2(t *testing.T) {
	// 3x3 input, 2x2 kernel (KD=1), stride 2, pad 0 -> 1x1 output
	x := NewOwned([]float32{
		1, 2, 3,
		4, 5, 6,
		7, 8, 9,
	}, []int64{1, 1, 3, 3, 1})
	w := NewOwned([]float32{
		1, 0,
		0, 1,
	}, []int64{1, 2, 2, 1, 1})
	out, err := Conv3D(x, w, nil, 2, 2, 2, 0, 0, 0)
	if err != nil {
		t.Fatalf("Conv3D: %v", err)
	}
	if len(out.RawData()) != 1 || out.RawData()[0] != 1+5 {
		t.Fatalf("out=%v, want 6", out.RawData())
	}
}

func TestConv3DWithBias(t *testing.T) {
	x := NewOwned([]float32{1, 2, 3, 4}, []int64{1, 1, 2, 2, 1})
	w := NewOwned([]float32{1, 0, 0, 1}, []int64{1, 2, 2, 1, 1})
	b := NewOwned([]float32{10}, []int64{1})
	out, err := Conv3D(x, w, b, 1, 1, 1, 0, 0, 0)
	if err != nil {
		t.Fatalf("Conv3D: %v", err)
	}
	// 1*1 + 2*0 + 3*0 + 4*1 = 5, + bias 10 = 15
	if len(out.RawData()) != 1 || math.Abs(float64(out.RawData()[0]-15)) > 1e-4 {
		t.Fatalf("out=%v, want 15", out.RawData())
	}
}

func TestConv3DErrors(t *testing.T) {
	if _, err := Conv3D(nil, nil, nil, 1, 1, 1, 0, 0, 0); err == nil {
		t.Fatal("expected error for nil x and weight")
	}
	x := NewOwned([]float32{1}, []int64{1, 1, 1, 1, 1})
	w := NewOwned([]float32{1}, []int64{1, 1, 1, 1, 1})
	if _, err := Conv3D(x, w, nil, 0, 1, 1, 0, 0, 0); err == nil {
		t.Fatal("expected error for stride 0")
	}
	// Output too small
	w2 := NewOwned([]float32{1}, []int64{3, 3, 1, 1, 1})
	if _, err := Conv3D(x, w2, nil, 1, 1, 1, 0, 0, 0); err == nil {
		t.Fatal("expected error for output too small")
	}
}

func TestCausalConv3DBasic(t *testing.T) {
	x := NewOwned([]float32{1, 2, 3, 4, 5, 6}, []int64{1, 2, 1, 3, 1})
	w := NewOwned([]float32{1, 0, 0, 1}, []int64{2, 1, 1, 1, 1})
	out, err := CausalConv3D(x, w, nil, 1, 1, 1, 1, 0, 0)
	if err != nil {
		t.Fatalf("CausalConv3D: %v", err)
	}
	// Should produce output without errors
	if len(out.RawData()) == 0 {
		t.Fatal("expected non-empty output")
	}
}

func TestConvTranspose3DBasic(t *testing.T) {
	// 1x1x1x1x1 input, 1x1x1x1x1 weight -> output = input * weight
	x := NewOwned([]float32{2}, []int64{1, 1, 1, 1, 1})
	w := NewOwned([]float32{3}, []int64{1, 1, 1, 1, 1})
	out, err := ConvTranspose3D(x, w, nil, 1, 1, 1, 0, 0, 0)
	if err != nil {
		t.Fatalf("ConvTranspose3D: %v", err)
	}
	if len(out.RawData()) != 1 || out.RawData()[0] != 6 {
		t.Fatalf("out=%v, want 6", out.RawData())
	}
}

func TestConvTranspose3DErrors(t *testing.T) {
	if _, err := ConvTranspose3D(nil, nil, nil, 1, 1, 1, 0, 0, 0); err == nil {
		t.Fatal("expected error for nil x and weight")
	}
}

func TestDeformableConv2DBasic(t *testing.T) {
	// 1x3x3x1 input, zero offsets, 1x1 kernel -> output = input
	x := NewOwned([]float32{1, 2, 3, 4, 5, 6, 7, 8, 9}, []int64{1, 3, 3, 1})
	offset := NewOwned(make([]float32, 1*3*3*2), []int64{1, 3, 3, 2})
	w := NewOwned([]float32{1}, []int64{1, 1, 1, 1})
	out, err := DeformableConv2D(x, offset, w, nil, 1, 1, 1, 1, 0, 0)
	if err != nil {
		t.Fatalf("DeformableConv2D: %v", err)
	}
	if len(out.RawData()) != 9 {
		t.Fatalf("len(out)=%d, want 9", len(out.RawData()))
	}
	// With zero offsets, output should match input (sampled at same location)
	for i := 0; i < 9; i++ {
		if math.Abs(float64(out.RawData()[i]-float32(i+1))) > 1e-4 {
			t.Fatalf("out[%d]=%v, want %v", i, out.RawData()[i], i+1)
		}
	}
}

func TestDeformableConv2DErrors(t *testing.T) {
	if _, err := DeformableConv2D(nil, nil, nil, nil, 1, 1, 1, 1, 0, 0); err == nil {
		t.Fatal("expected error for nil inputs")
	}
	x := NewOwned([]float32{1}, []int64{1, 1, 1, 1})
	w := NewOwned([]float32{1}, []int64{1, 1, 1, 1})
	// Wrong offset channels
	offBad := NewOwned([]float32{0, 0, 0}, []int64{1, 1, 1, 3})
	if _, err := DeformableConv2D(x, offBad, w, nil, 1, 1, 1, 1, 0, 0); err == nil {
		t.Fatal("expected error for wrong offset channels")
	}
}

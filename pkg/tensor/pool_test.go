package tensor

import (
	"math"
	"testing"
)

func TestMaxPool1D(t *testing.T) {
	x := NewOwned([]float32{1, 2, 3, 4, 5, 6}, []int64{1, 6, 1})
	out, err := MaxPool1D(x, 2, 2, 0)
	if err != nil {
		t.Fatal(err)
	}
	if len(out.data) != 3 {
		t.Fatalf("expected len 3, got %d", len(out.data))
	}
	want := []float32{2, 4, 6}
	for i, v := range want {
		if out.data[i] != v {
			t.Fatalf("index %d: got %v want %v", i, out.data[i], v)
		}
	}
}

func TestAvgPool1D(t *testing.T) {
	x := NewOwned([]float32{1, 2, 3, 4}, []int64{1, 4, 1})
	out, err := AvgPool1D(x, 2, 2, 0)
	if err != nil {
		t.Fatal(err)
	}
	want := []float32{1.5, 3.5}
	for i, v := range want {
		if out.data[i] != v {
			t.Fatalf("index %d: got %v want %v", i, out.data[i], v)
		}
	}
}

func TestAvgPool3D(t *testing.T) {
	// 1x2x2x2x1, kernel 2 stride 2 all dims -> 1x1x1x1x1 averaging all 8 values
	vals := []float32{1, 2, 3, 4, 5, 6, 7, 8}
	var sum float32
	for _, v := range vals {
		sum += v
	}
	x := NewOwned(vals, []int64{1, 2, 2, 2, 1})
	out, err := AvgPool3D(x, 2, 2, 2, 2, 0)
	if err != nil {
		t.Fatal(err)
	}
	want := sum / 8
	if len(out.data) != 1 {
		t.Fatalf("expected len 1, got %d", len(out.data))
	}
	if math.Abs(float64(out.data[0]-want)) > 1e-6 {
		t.Fatalf("got %v want %v", out.data[0], want)
	}
}

func TestPoolErrors(t *testing.T) {
	x := NewOwned([]float32{1, 2, 3}, []int64{3}) // rank 1
	if _, err := MaxPool1D(x, 2, 2, 0); err == nil {
		t.Fatal("expected error for rank 1 input to MaxPool1D")
	}
	if _, err := AvgPool3D(x, 2, 2, 2, 2, 0); err == nil {
		t.Fatal("expected error for rank 1 input to AvgPool3D")
	}
	if _, err := MaxPool1D(x, 0, 2, 0); err == nil {
		t.Fatal("expected error for k<=0")
	}
}

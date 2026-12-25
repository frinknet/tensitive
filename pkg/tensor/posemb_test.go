package tensor

import (
	"math"
	"testing"
)

func TestSinusoidalPosEmbed(t *testing.T) {
	positions := []int{0, 1, 2}
	dim := 4
	emb, err := SinusoidalPosEmbed(positions, dim)
	if err != nil {
		t.Fatalf("SinusoidalPosEmbed: %v", err)
	}
	if len(emb) != 3 {
		t.Fatalf("len(emb)=%d, want 3", len(emb))
	}
	for i, row := range emb {
		if len(row) != 4 {
			t.Fatalf("len(emb[%d])=%d, want 4", i, len(row))
		}
	}

	// Position 0: sin(0)=0, cos(0)=1 for all frequencies
	for j := 0; j < dim; j++ {
		expected := float32(0)
		if j%2 == 1 {
			expected = 1 // cos(0) = 1
		}
		if math.Abs(float64(emb[0][j]-expected)) > 1e-4 {
			t.Fatalf("emb[0][%d]=%v, want %v", j, emb[0][j], expected)
		}
	}
}

func TestSinusoidalPosEmbedErrors(t *testing.T) {
	if _, err := SinusoidalPosEmbed([]int{0}, 3); err == nil {
		t.Fatal("expected error for odd dim")
	}
	if _, err := SinusoidalPosEmbed([]int{0}, 0); err == nil {
		t.Fatal("expected error for dim=0")
	}
}

func TestSinusoidalPosEmbedTensor(t *testing.T) {
	positions := []int{0, 1}
	dim := 4
	ten, err := SinusoidalPosEmbedTensor(positions, dim)
	if err != nil {
		t.Fatalf("SinusoidalPosEmbedTensor: %v", err)
	}
	if ten.Rank() != 2 || ten.shape[0] != 2 || ten.shape[1] != 4 {
		t.Fatalf("shape=%v, want [2 4]", ten.shape)
	}
	if len(ten.RawData()) != 8 {
		t.Fatalf("len(data)=%d, want 8", len(ten.RawData()))
	}
}

func TestFourierFeatures(t *testing.T) {
	// x = [[1, 0], [0, 1]] as [2, 2]
	x := NewOwned([]float32{1, 0, 0, 1}, []int64{2, 2})
	// W = [[1, 0], [0, 1]] as [2, 2] (identity)
	w := NewOwned([]float32{1, 0, 0, 1}, []int64{2, 2})
	// b = [0, 0]
	b := NewOwned([]float32{0, 0}, []int64{2})
	out, err := FourierFeatures(x, w, b)
	if err != nil {
		t.Fatalf("FourierFeatures: %v", err)
	}
	if out.Rank() != 2 || out.shape[0] != 2 || out.shape[1] != 2 {
		t.Fatalf("shape=%v, want [2 2]", out.shape)
	}
	data := out.RawData()
	// x[0] = [1, 0], W @ x[0] = [1, 0], + b = [1, 0], cos(2*pi*[1,0]) = [1, 1]
	if math.Abs(float64(data[0]-1)) > 1e-4 {
		t.Fatalf("data[0]=%v, want 1", data[0])
	}
	if math.Abs(float64(data[1]-1)) > 1e-4 {
		t.Fatalf("data[1]=%v, want 1", data[1])
	}
	// x[1] = [0, 1], W @ x[1] = [0, 1], + b = [0, 1], cos(2*pi*[0,1]) = [1, 1]
	if math.Abs(float64(data[2]-1)) > 1e-4 {
		t.Fatalf("data[2]=%v, want 1", data[2])
	}
	if math.Abs(float64(data[3]-1)) > 1e-4 {
		t.Fatalf("data[3]=%v, want 1", data[3])
	}
}

func TestFourierFeaturesErrors(t *testing.T) {
	if _, err := FourierFeatures(nil, nil, nil); err == nil {
		t.Fatal("expected error for nil x")
	}
	x := NewOwned([]float32{1, 2}, []int64{2})
	w := NewOwned([]float32{1}, []int64{1, 1})
	b := NewOwned([]float32{0}, []int64{1})
	if _, err := FourierFeatures(x, w, b); err == nil {
		t.Fatal("expected error for weight input dim mismatch")
	}
}

func TestRoPE2DAxial(t *testing.T) {
	// x = [1, 2, 2, 4] - one batch, 2x2 spatial, 4 channels
	x := NewOwned([]float32{
		1, 2, 3, 4, // [0,0]
		5, 6, 7, 8, // [0,1]
		9, 10, 11, 12, // [1,0]
		13, 14, 15, 16, // [1,1]
	}, []int64{1, 2, 2, 4})

	hPos := []float32{0, 0, 1, 1}
	wPos := []float32{0, 1, 0, 1}
	out, err := RoPE2DAxial(x, hPos, wPos, 10000.0)
	if err != nil {
		t.Fatalf("RoPE2DAxial: %v", err)
	}
	if len(out.RawData()) != 16 {
		t.Fatalf("len(out)=%d, want 16", len(out.RawData()))
	}
}

func TestRoPE2DAxialErrors(t *testing.T) {
	if _, err := RoPE2DAxial(nil, nil, nil, 10000.0); err == nil {
		t.Fatal("expected error for nil x")
	}
	x := NewOwned([]float32{1, 2}, []int64{2})
	if _, err := RoPE2DAxial(x, nil, nil, 10000.0); err == nil {
		t.Fatal("expected error for rank 2")
	}
	// Odd channels
	x = NewOwned([]float32{1, 2, 3}, []int64{1, 1, 1, 3})
	if _, err := RoPE2DAxial(x, nil, nil, 10000.0); err == nil {
		t.Fatal("expected error for odd channels")
	}
}

func TestRoPE3D(t *testing.T) {
	// x = [1, 1, 1, 1, 6] - single element, 6 channels (divisible by 6)
	x := NewOwned([]float32{1, 2, 3, 4, 5, 6}, []int64{1, 1, 1, 1, 6})
	dPos := []float32{0}
	hPos := []float32{0}
	wPos := []float32{0}
	out, err := RoPE3D(x, dPos, hPos, wPos, 10000.0)
	if err != nil {
		t.Fatalf("RoPE3D: %v", err)
	}
	if len(out.RawData()) != 6 {
		t.Fatalf("len(out)=%d, want 6", len(out.RawData()))
	}
}

func TestRoPE3DErrors(t *testing.T) {
	if _, err := RoPE3D(nil, nil, nil, nil, 10000.0); err == nil {
		t.Fatal("expected error for nil x")
	}
	x := NewOwned([]float32{1, 2}, []int64{2})
	if _, err := RoPE3D(x, nil, nil, nil, 10000.0); err == nil {
		t.Fatal("expected error for rank 2")
	}
	// Channels not divisible by 6
	x = NewOwned([]float32{1, 2, 3, 4}, []int64{1, 1, 1, 1, 4})
	if _, err := RoPE3D(x, nil, nil, nil, 10000.0); err == nil {
		t.Fatal("expected error for channels not divisible by 6")
	}
}

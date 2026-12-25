package tensor

import (
	"math"
	"testing"
)

func TestReLU6(t *testing.T) {
	x := NewOwned([]float32{-3, -1, 0, 2, 6, 7}, []int64{6})
	out, err := ReLU6(x)
	if err != nil {
		t.Fatalf("ReLU6: %v", err)
	}
	data := out.RawData()
	exp := []float32{0, 0, 0, 2, 6, 6}
	for i := range exp {
		if math.Abs(float64(data[i]-exp[i])) > 1e-4 {
			t.Fatalf("data[%d]=%v, want %v", i, data[i], exp[i])
		}
	}
}

func TestPReLU(t *testing.T) {
	// Scalar alpha
	x := NewOwned([]float32{-2, -1, 0, 1, 2}, []int64{5})
	alpha := NewOwned([]float32{0.25}, []int64{1})
	out, err := PReLU(x, alpha)
	if err != nil {
		t.Fatalf("PReLU: %v", err)
	}
	data := out.RawData()
	exp := []float32{-0.5, -0.25, 0, 1, 2}
	for i := range exp {
		if math.Abs(float64(data[i]-exp[i])) > 1e-4 {
			t.Fatalf("data[%d]=%v, want %v", i, data[i], exp[i])
		}
	}

	// Per-channel alpha
	x = NewOwned([]float32{-1, -1, 1, 1}, []int64{2, 2})
	alpha = NewOwned([]float32{0.1, 0.5}, []int64{2})
	out, err = PReLU(x, alpha)
	if err != nil {
		t.Fatalf("PReLU per-channel: %v", err)
	}
	data = out.RawData()
	if math.Abs(float64(data[0]+0.1)) > 1e-4 || math.Abs(float64(data[1]+0.5)) > 1e-4 || data[2] != 1 || data[3] != 1 {
		t.Fatalf("per-channel data=%v, want [-0.1 -0.5 1 1]", data)
	}
}

func TestPReLUErrors(t *testing.T) {
	if _, err := PReLU(nil, nil); err == nil {
		t.Fatal("expected error for nil x")
	}
	if _, err := PReLU(NewOwned([]float32{1}, []int64{1}), nil); err == nil {
		t.Fatal("expected error for nil alpha")
	}
}

func TestELU(t *testing.T) {
	x := NewOwned([]float32{-1, 0, 1}, []int64{3})
	out, err := ELU(x, 1.0)
	if err != nil {
		t.Fatalf("ELU: %v", err)
	}
	data := out.RawData()
	if math.Abs(float64(data[0])-(math.Exp(-1)-1)) > 1e-4 {
		t.Fatalf("data[0]=%v, want %v", data[0], math.Exp(-1)-1)
	}
	if data[1] != 0 {
		t.Fatalf("data[1]=%v, want 0", data[1])
	}
	if data[2] != 1 {
		t.Fatalf("data[2]=%v, want 1", data[2])
	}
}

func TestELUErrors(t *testing.T) {
	if _, err := ELU(nil, 1.0); err == nil {
		t.Fatal("expected error for nil x")
	}
	if _, err := ELU(NewOwned([]float32{1}, []int64{1}), 0); err == nil {
		t.Fatal("expected error for alpha=0")
	}
	if _, err := ELU(NewOwned([]float32{1}, []int64{1}), -1); err == nil {
		t.Fatal("expected error for alpha<0")
	}
}

func TestCELU(t *testing.T) {
	x := NewOwned([]float32{-1, 0, 1}, []int64{3})
	out, err := CELU(x, 1.0)
	if err != nil {
		t.Fatalf("CELU: %v", err)
	}
	data := out.RawData()
	if math.Abs(float64(data[0])-(math.Exp(-1)-1)) > 1e-4 {
		t.Fatalf("data[0]=%v, want %v", data[0], math.Exp(-1)-1)
	}
	if data[1] != 0 {
		t.Fatalf("data[1]=%v, want 0", data[1])
	}
	if data[2] != 1 {
		t.Fatalf("data[2]=%v, want 1", data[2])
	}
}

func TestSELU(t *testing.T) {
	const (
		seluAlpha = 1.6732632423543772
		seluScale = 1.0507009873554804
	)
	x := NewOwned([]float32{-1, 0, 1}, []int64{3})
	out, err := SELU(x)
	if err != nil {
		t.Fatalf("SELU: %v", err)
	}
	data := out.RawData()
	exp0 := seluScale * seluAlpha * float32(math.Exp(-1)-1.0)
	if math.Abs(float64(data[0]-exp0)) > 1e-4 {
		t.Fatalf("data[0]=%v, want %v", data[0], exp0)
	}
	if data[1] != 0 {
		t.Fatalf("data[1]=%v, want 0", data[1])
	}
	if math.Abs(float64(data[2]-seluScale)) > 1e-4 {
		t.Fatalf("data[2]=%v, want %v", data[2], seluScale)
	}
}

func TestSwiGLU(t *testing.T) {
	// x = [gate0, gate1, value0, value1] = [1, 0, 2, 3]
	x := NewOwned([]float32{1, 0, 2, 3}, []int64{4})
	out, err := SwiGLU(x)
	if err != nil {
		t.Fatalf("SwiGLU: %v", err)
	}
	data := out.RawData()
	// SiLU(1)*2 ≈ 0.731*2 ≈ 1.462
	// SiLU(0)*3 = 0
	exp0 := float32(1.0/(1.0+math.Exp(-1))) * 2
	if math.Abs(float64(data[0]-exp0)) > 1e-4 {
		t.Fatalf("data[0]=%v, want %v", data[0], exp0)
	}
	if data[1] != 0 {
		t.Fatalf("data[1]=%v, want 0", data[1])
	}
}

func TestSwiGLUErrors(t *testing.T) {
	if _, err := SwiGLU(nil); err == nil {
		t.Fatal("expected error for nil x")
	}
	// Odd last dim
	x := NewOwned([]float32{1, 2, 3}, []int64{3})
	if _, err := SwiGLU(x); err == nil {
		t.Fatal("expected error for odd last dim")
	}
}

func TestReGLU(t *testing.T) {
	// x = [gate0, gate1, value0, value1] = [-1, 0, 2, 3]
	x := NewOwned([]float32{-1, 0, 2, 3}, []int64{4})
	out, err := ReGLU(x)
	if err != nil {
		t.Fatalf("ReGLU: %v", err)
	}
	data := out.RawData()
	// ReLU(-1)*2 = 0, ReLU(0)*3 = 0
	if data[0] != 0 || data[1] != 0 {
		t.Fatalf("data=%v, want [0 0]", data)
	}
}

func TestBilinearGLU(t *testing.T) {
	// x = [gate0, gate1, value0, value1] = [2, 3, 4, 5]
	x := NewOwned([]float32{2, 3, 4, 5}, []int64{4})
	out, err := BilinearGLU(x)
	if err != nil {
		t.Fatalf("BilinearGLU: %v", err)
	}
	data := out.RawData()
	// 2*4 = 8, 3*5 = 15
	if data[0] != 8 || data[1] != 15 {
		t.Fatalf("data=%v, want [8 15]", data)
	}
}

func TestSnake(t *testing.T) {
	x := NewOwned([]float32{0, 1}, []int64{2})
	out, err := Snake(x, 1.0)
	if err != nil {
		t.Fatalf("Snake: %v", err)
	}
	data := out.RawData()
	// Snake(0) = 0 + sin^2(0) = 0
	if data[0] != 0 {
		t.Fatalf("data[0]=%v, want 0", data[0])
	}
	// Snake(1) = 1 + sin^2(1) ≈ 1 + 0.708 = 1.708
	exp := 1.0 + float32(math.Sin(1)*math.Sin(1))
	if math.Abs(float64(data[1]-exp)) > 1e-4 {
		t.Fatalf("data[1]=%v, want %v", data[1], exp)
	}
}

func TestSnakeErrors(t *testing.T) {
	if _, err := Snake(nil, 1.0); err == nil {
		t.Fatal("expected error for nil x")
	}
	if _, err := Snake(NewOwned([]float32{1}, []int64{1}), 0); err == nil {
		t.Fatal("expected error for a=0")
	}
}

func TestSnakeBeta(t *testing.T) {
	x := NewOwned([]float32{0}, []int64{1})
	out, err := SnakeBeta(x, 1.0, 0.0)
	if err != nil {
		t.Fatalf("SnakeBeta: %v", err)
	}
	// SnakeBeta(0) = 0 + sin^2(0) = 0
	if out.RawData()[0] != 0 {
		t.Fatalf("data[0]=%v, want 0", out.RawData()[0])
	}
}

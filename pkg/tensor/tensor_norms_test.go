package tensor

import (
	"math"
	"testing"
)

func TestRMSNorm(t *testing.T) {
	x := NewOwned([]float32{1, 2, 3, 4}, []int64{2, 2})
	out, err := RMSNorm(x, nil, 1e-5)
	if err != nil {
		t.Fatalf("RMSNorm: %v", err)
	}
	data := out.RawData()
	// Each row normalized by its RMS
	// Row 0: [1, 2], rms = sqrt((1+4)/2) = sqrt(2.5) ≈ 1.581
	// [1/1.581, 2/1.581] = [0.632, 1.265]
	rms0 := math.Sqrt((1.0 + 4.0) / 2.0)
	if math.Abs(float64(data[0])-float64(1.0/rms0)) > 1e-4 {
		t.Fatalf("data[0]=%v, want %v", data[0], 1.0/rms0)
	}
	if math.Abs(float64(data[1])-float64(2.0/rms0)) > 1e-4 {
		t.Fatalf("data[1]=%v, want %v", data[1], 2.0/rms0)
	}
}

func TestRMSNormWithWeight(t *testing.T) {
	x := NewOwned([]float32{1, 2, 3, 4}, []int64{2, 2})
	w := NewOwned([]float32{2, 0.5}, []int64{2})
	out, err := RMSNorm(x, w, 1e-5)
	if err != nil {
		t.Fatalf("RMSNorm: %v", err)
	}
	data := out.RawData()
	rms0 := math.Sqrt((1.0 + 4.0) / 2.0)
	// data[0] = 1/rms * 2, data[1] = 2/rms * 0.5
	if math.Abs(float64(data[0])-float64(2.0/rms0)) > 1e-4 {
		t.Fatalf("data[0]=%v, want %v", data[0], 2.0/rms0)
	}
	if math.Abs(float64(data[1])-float64(1.0/rms0)) > 1e-4 {
		t.Fatalf("data[1]=%v, want %v", data[1], 1.0/rms0)
	}
}

func TestRMSNormErrors(t *testing.T) {
	if _, err := RMSNorm(nil, nil, 1e-5); err == nil {
		t.Fatal("expected error for nil x")
	}
	x := NewOwned([]float32{1}, []int64{1})
	if _, err := RMSNorm(x, nil, 1e-5); err != nil {
		t.Fatalf("RMSNorm on 1-element: %v", err)
	}
}

func TestInstanceNorm(t *testing.T) {
	// 1 instance, 2 channels, 2 values each: [1, 3, 2, 4] as [1, 1, 2, 2]
	x := NewOwned([]float32{1, 3, 2, 4}, []int64{1, 1, 2, 2})
	out, err := InstanceNorm(x, nil, nil, 1e-5)
	if err != nil {
		t.Fatalf("InstanceNorm: %v", err)
	}
	data := out.RawData()
	// Layout [1,1,2,2]: nc iterates over spatial positions, c over channels
	// nc=0: values [1,3] → mean=2, var=1, std=1 → [-1, 1]
	// nc=1: values [2,4] → mean=3, var=1, std=1 → [-1, 1]
	if math.Abs(float64(data[0]+1)) > 1e-4 {
		t.Fatalf("data[0]=%v, want -1", data[0])
	}
	if math.Abs(float64(data[1]-1)) > 1e-4 {
		t.Fatalf("data[1]=%v, want 1", data[1])
	}
	if math.Abs(float64(data[2]+1)) > 1e-4 {
		t.Fatalf("data[2]=%v, want -1", data[2])
	}
	if math.Abs(float64(data[3]-1)) > 1e-4 {
		t.Fatalf("data[3]=%v, want 1", data[3])
	}
}

func TestInstanceNormErrors(t *testing.T) {
	if _, err := InstanceNorm(nil, nil, nil, 1e-5); err == nil {
		t.Fatal("expected error for nil x")
	}
	x := NewOwned([]float32{1}, []int64{1})
	if _, err := InstanceNorm(x, nil, nil, 1e-5); err == nil {
		t.Fatal("expected error for rank 1")
	}
}

func TestBatchNorm(t *testing.T) {
	// 2 instances, 2 channels, 1 value each
	x := NewOwned([]float32{1, 3, 2, 4}, []int64{2, 2})
	out, err := BatchNorm(x, nil, nil, 1e-5)
	if err != nil {
		t.Fatalf("BatchNorm: %v", err)
	}
	data := out.RawData()
	// Channel 0: values [1, 2], mean=1.5, var=0.25, std=0.5
	// [1-1.5]/0.5 = -1, [2-1.5]/0.5 = 1
	if math.Abs(float64(data[0]+1)) > 1e-4 {
		t.Fatalf("data[0]=%v, want -1", data[0])
	}
	if math.Abs(float64(data[2]-1)) > 1e-4 {
		t.Fatalf("data[2]=%v, want 1", data[2])
	}
}

func TestBatchNormErrors(t *testing.T) {
	if _, err := BatchNorm(nil, nil, nil, 1e-5); err == nil {
		t.Fatal("expected error for nil x")
	}
}

func TestAdaLN(t *testing.T) {
	x := NewOwned([]float32{1, 2, 3, 4}, []int64{2, 2})
	gamma := NewOwned([]float32{0.1, -0.1}, []int64{2})
	beta := NewOwned([]float32{0.5, -0.5}, []int64{2})
	out, err := AdaLN(x, gamma, beta, 1e-5)
	if err != nil {
		t.Fatalf("AdaLN: %v", err)
	}
	data := out.RawData()
	// Just verify output has correct length
	if len(data) != 4 {
		t.Fatalf("len(data)=%d, want 4", len(data))
	}
}

func TestAdaLNErrors(t *testing.T) {
	if _, err := AdaLN(nil, nil, nil, 1e-5); err == nil {
		t.Fatal("expected error for nil x")
	}
}

func TestAdaGN(t *testing.T) {
	x := NewOwned([]float32{1, 2, 3, 4}, []int64{1, 1, 2, 2})
	gamma := NewOwned([]float32{0.1, -0.1, 0.1, -0.1}, []int64{4})
	beta := NewOwned([]float32{0.5, -0.5, 0.5, -0.5}, []int64{4})
	out, err := AdaGN(x, gamma, beta, 2, 1e-5)
	if err != nil {
		t.Fatalf("AdaGN: %v", err)
	}
	data := out.RawData()
	if len(data) != 4 {
		t.Fatalf("len(data)=%d, want 4", len(data))
	}
}

func TestAdaGNErrors(t *testing.T) {
	if _, err := AdaGN(nil, nil, nil, 2, 1e-5); err == nil {
		t.Fatal("expected error for nil x")
	}
	x := NewOwned([]float32{1, 2, 3}, []int64{3})
	if _, err := AdaGN(x, nil, nil, 2, 1e-5); err == nil {
		t.Fatal("expected error for channels not divisible by groups")
	}
}

func TestL2Norm(t *testing.T) {
	x := NewOwned([]float32{3, 4}, []int64{2})
	out, err := L2Norm(x, 1e-5)
	if err != nil {
		t.Fatalf("L2Norm: %v", err)
	}
	data := out.RawData()
	// norm = 5, [3/5, 4/5] = [0.6, 0.8]
	if math.Abs(float64(data[0])-0.6) > 1e-4 {
		t.Fatalf("data[0]=%v, want 0.6", data[0])
	}
	if math.Abs(float64(data[1])-0.8) > 1e-4 {
		t.Fatalf("data[1]=%v, want 0.8", data[1])
	}
}

func TestL2NormErrors(t *testing.T) {
	if _, err := L2Norm(nil, 1e-5); err == nil {
		t.Fatal("expected error for nil x")
	}
}

func TestLpNorm(t *testing.T) {
	x := NewOwned([]float32{1, 2, 2}, []int64{3})
	out, err := LpNorm(x, 2.0, 1e-5)
	if err != nil {
		t.Fatalf("LpNorm: %v", err)
	}
	data := out.RawData()
	// L2 norm = sqrt(1+4+4) = 3, [1/3, 2/3, 2/3]
	if math.Abs(float64(data[0])-1.0/3.0) > 1e-4 {
		t.Fatalf("data[0]=%v, want %v", data[0], 1.0/3.0)
	}
	if math.Abs(float64(data[1])-2.0/3.0) > 1e-4 {
		t.Fatalf("data[1]=%v, want %v", data[1], 2.0/3.0)
	}
}

func TestLpNormErrors(t *testing.T) {
	if _, err := LpNorm(nil, 2.0, 1e-5); err == nil {
		t.Fatal("expected error for nil x")
	}
	if _, err := LpNorm(NewOwned([]float32{1}, []int64{1}), 0, 1e-5); err == nil {
		t.Fatal("expected error for p=0")
	}
}

func TestWeightNorm(t *testing.T) {
	x := NewOwned([]float32{3, 4}, []int64{2})
	out, err := WeightNorm(x, nil)
	if err != nil {
		t.Fatalf("WeightNorm: %v", err)
	}
	data := out.RawData()
	// norm = 5, [3/5, 4/5] = [0.6, 0.8]
	if math.Abs(float64(data[0])-0.6) > 1e-4 {
		t.Fatalf("data[0]=%v, want 0.6", data[0])
	}
	if math.Abs(float64(data[1])-0.8) > 1e-4 {
		t.Fatalf("data[1]=%v, want 0.8", data[1])
	}
}

func TestWeightNormWithScale(t *testing.T) {
	x := NewOwned([]float32{3, 4}, []int64{2})
	scale := NewOwned([]float32{10}, []int64{1})
	out, err := WeightNorm(x, scale)
	if err != nil {
		t.Fatalf("WeightNorm: %v", err)
	}
	data := out.RawData()
	// norm = 5, [3/5*10, 4/5*10] = [6, 8]
	if math.Abs(float64(data[0])-6) > 1e-4 {
		t.Fatalf("data[0]=%v, want 6", data[0])
	}
	if math.Abs(float64(data[1])-8) > 1e-4 {
		t.Fatalf("data[1]=%v, want 8", data[1])
	}
}

func TestWeightNormErrors(t *testing.T) {
	if _, err := WeightNorm(nil, nil); err == nil {
		t.Fatal("expected error for nil x")
	}
}

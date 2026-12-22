package tensor

import (
	"math"
	"testing"
)

func TestGroupNorm(t *testing.T) {
	// Input [1, 4] with 2 groups of 2 channels each
	x := []float32{1, 2, 3, 4}
	xT := NewOwned(x, []int64{1, 4})

	// No gamma/beta, eps=0
	out, err := GroupNorm(xT, nil, nil, 2, 0)
	if err != nil {
		t.Fatalf("GroupNorm: %v", err)
	}

	if len(out.shape) != 2 || out.shape[0] != 1 || out.shape[1] != 4 {
		t.Fatalf("expected [1,4], got %v", out.shape)
	}

	// Group 0: [1, 2] → mean=1.5, var=0.25, invStd=2
	//   out[0] = (1-1.5)*2 = -1
	//   out[1] = (2-1.5)*2 = 1
	// Group 1: [3, 4] → mean=3.5, var=0.25, invStd=2
	//   out[2] = (3-3.5)*2 = -1
	//   out[3] = (4-3.5)*2 = 1
	exp := []float32{-1, 1, -1, 1}
	for i, v := range exp {
		if math.Abs(float64(out.data[i]-v)) > 1e-5 {
			t.Fatalf("out[%d]=%v, want %v", i, out.data[i], v)
		}
	}
}

func TestGroupNorm_GammaBeta(t *testing.T) {
	x := []float32{1, 2, 3, 4}
	xT := NewOwned(x, []int64{1, 4})

	gamma := []float32{2, 2, 2, 2}
	beta := []float32{1, 1, 1, 1}
	gammaT := NewOwned(gamma, []int64{4})
	betaT := NewOwned(beta, []int64{4})

	out, err := GroupNorm(xT, gammaT, betaT, 2, 0)
	if err != nil {
		t.Fatalf("GroupNorm: %v", err)
	}

	// Group 0: [1, 2] → normalized [-1, 1] → gamma*norm+beta = [2*-1+1, 2*1+1] = [-1, 3]
	// Group 1: [3, 4] → normalized [-1, 1] → [2*-1+1, 2*1+1] = [-1, 3]
	exp := []float32{-1, 3, -1, 3}
	for i, v := range exp {
		if math.Abs(float64(out.data[i]-v)) > 1e-5 {
			t.Fatalf("out[%d]=%v, want %v", i, out.data[i], v)
		}
	}
}

func TestGEGLU(t *testing.T) {
	// Input [1, 4] → split into [1,2] and [3,4], GELU([1,2]) * [3,4]
	x := []float32{1, 2, 3, 4}
	xT := NewOwned(x, []int64{1, 4})

	out, err := GEGLU(xT)
	if err != nil {
		t.Fatalf("GEGLU: %v", err)
	}

	if len(out.shape) != 2 || out.shape[0] != 1 || out.shape[1] != 2 {
		t.Fatalf("expected [1,2], got %v", out.shape)
	}

	// GELU(1) ≈ 0.8413, GELU(2) ≈ 1.9550
	// out[0] = 0.8413 * 3 = 2.5239
	// out[1] = 1.9550 * 4 = 7.8200
	gelu1 := 0.5 * 1 * (1 + math.Erf(1/math.Sqrt(2)))
	gelu2 := 0.5 * 2 * (1 + math.Erf(2/math.Sqrt(2)))
	exp0 := float32(gelu1 * 3)
	exp1 := float32(gelu2 * 4)

	if math.Abs(float64(out.data[0]-exp0)) > 1e-3 {
		t.Fatalf("out[0]=%v, want ~%v", out.data[0], exp0)
	}
	if math.Abs(float64(out.data[1]-exp1)) > 1e-3 {
		t.Fatalf("out[1]=%v, want ~%v", out.data[1], exp1)
	}
}

func TestParamFreeSigmoidAttn(t *testing.T) {
	x := []float32{0, 1, -1, 2}
	xT := NewOwned(x, []int64{2, 2})

	out, err := ParamFreeSigmoidAttn(xT)
	if err != nil {
		t.Fatalf("ParamFreeSigmoidAttn: %v", err)
	}

	// sigmoid(0) = 0.5, so out[0] = 0 * 0.5 = 0
	// sigmoid(1) = 0.7311, so out[1] = 1 * 0.7311 = 0.7311
	// sigmoid(-1) = 0.2689, so out[2] = -1 * 0.2689 = -0.2689
	// sigmoid(2) = 0.8808, so out[3] = 2 * 0.8808 = 1.7616
	sig1 := 1.0 / (1.0 + math.Exp(-1))
	sig2 := 1.0 / (1.0 + math.Exp(-2))
	sigNeg1 := 1.0 / (1.0 + math.Exp(1))

	exp := []float32{0, float32(sig1), float32(-sigNeg1), float32(2 * sig2)}
	for i, v := range exp {
		if math.Abs(float64(out.data[i]-v)) > 1e-5 {
			t.Fatalf("out[%d]=%v, want %v", i, out.data[i], v)
		}
	}
}

func TestLCMStep(t *testing.T) {
	x0Pred := []float32{1, 2, 3}
	eps := []float32{0.1, 0.2, 0.3}
	x0PredT := NewOwned(x0Pred, []int64{3})
	epsT := NewOwned(eps, []int64{3})

	// alpha=0.5, sigma=0.1: out = 0.5*x0 + 0.1*eps
	out, err := LCMStep(x0PredT, epsT, 0.5, 0.1)
	if err != nil {
		t.Fatalf("LCMStep: %v", err)
	}

	exp := []float32{0.5*1 + 0.1*0.1, 0.5*2 + 0.1*0.2, 0.5*3 + 0.1*0.3}
	for i, v := range exp {
		if math.Abs(float64(out.data[i]-v)) > 1e-5 {
			t.Fatalf("out[%d]=%v, want %v", i, out.data[i], v)
		}
	}
}

func TestLCMStep_Mismatch(t *testing.T) {
	x0Pred := NewOwned([]float32{1, 2}, []int64{2})
	eps := NewOwned([]float32{1, 2, 3}, []int64{3})

	_, err := LCMStep(x0Pred, eps, 0.5, 0.1)
	if err == nil {
		t.Fatal("expected error for mismatched lengths")
	}
}

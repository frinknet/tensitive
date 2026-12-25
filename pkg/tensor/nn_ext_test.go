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

func TestReLU(t *testing.T) {
	x := []float32{-2, -1, 0, 1, 2}
	xT := NewOwned(x, []int64{5})

	out, err := ReLU(xT)
	if err != nil {
		t.Fatalf("ReLU: %v", err)
	}

	exp := []float32{0, 0, 0, 1, 2}
	for i, v := range exp {
		if math.Abs(float64(out.data[i]-v)) > 1e-5 {
			t.Fatalf("out[%d]=%v, want %v", i, out.data[i], v)
		}
	}
}

func TestLeakyReLU(t *testing.T) {
	x := []float32{-2, -1, 0, 1, 2}
	xT := NewOwned(x, []int64{5})

	out, err := LeakyReLU(xT, 0.1)
	if err != nil {
		t.Fatalf("LeakyReLU: %v", err)
	}

	exp := []float32{-0.2, -0.1, 0, 1, 2}
	for i, v := range exp {
		if math.Abs(float64(out.data[i]-v)) > 1e-5 {
			t.Fatalf("out[%d]=%v, want %v", i, out.data[i], v)
		}
	}
}

func TestGELU(t *testing.T) {
	x := []float32{-1, 0, 1}
	xT := NewOwned(x, []int64{3})

	out, err := GELU(xT)
	if err != nil {
		t.Fatalf("GELU: %v", err)
	}

	// GELU(-1) ≈ -0.1588, GELU(0) = 0, GELU(1) ≈ 0.8412
	exp := []float32{-0.1588, 0, 0.8412}
	for i, v := range exp {
		if math.Abs(float64(out.data[i]-v)) > 1e-4 {
			t.Fatalf("out[%d]=%v, want ~%v", i, out.data[i], v)
		}
	}
}

func TestSiLU(t *testing.T) {
	x := []float32{-1, 0, 1}
	xT := NewOwned(x, []int64{3})

	out, err := SiLU(xT)
	if err != nil {
		t.Fatalf("SiLU: %v", err)
	}

	// SiLU(x) = x * sigmoid(x)
	// SiLU(-1) ≈ -0.2689, SiLU(0) = 0, SiLU(1) ≈ 0.7311
	exp := []float32{-0.2689, 0, 0.7311}
	for i, v := range exp {
		if math.Abs(float64(out.data[i]-v)) > 1e-4 {
			t.Fatalf("out[%d]=%v, want ~%v", i, out.data[i], v)
		}
	}
}

func TestMish(t *testing.T) {
	x := []float32{-1, 0, 1}
	xT := NewOwned(x, []int64{3})

	out, err := Mish(xT)
	if err != nil {
		t.Fatalf("Mish: %v", err)
	}

	// Mish(x) = x * tanh(softplus(x))
	// Mish(-1) ≈ -0.3034, Mish(0) = 0, Mish(1) ≈ 0.8651
	exp := []float32{-0.3034, 0, 0.8651}
	for i, v := range exp {
		if math.Abs(float64(out.data[i]-v)) > 1e-4 {
			t.Fatalf("out[%d]=%v, want ~%v", i, out.data[i], v)
		}
	}
}

func TestSigmoid(t *testing.T) {
	x := []float32{-1, 0, 1}
	xT := NewOwned(x, []int64{3})

	out, err := Sigmoid(xT)
	if err != nil {
		t.Fatalf("Sigmoid: %v", err)
	}

	// sigmoid(-1) ≈ 0.2689, sigmoid(0) = 0.5, sigmoid(1) ≈ 0.7311
	exp := []float32{0.2689, 0.5, 0.7311}
	for i, v := range exp {
		if math.Abs(float64(out.data[i]-v)) > 1e-4 {
			t.Fatalf("out[%d]=%v, want ~%v", i, out.data[i], v)
		}
	}
}

func TestTanh(t *testing.T) {
	x := []float32{-1, 0, 1}
	xT := NewOwned(x, []int64{3})

	out, err := Tanh(xT)
	if err != nil {
		t.Fatalf("Tanh: %v", err)
	}

	// tanh(-1) ≈ -0.7616, tanh(0) = 0, tanh(1) ≈ 0.7616
	exp := []float32{-0.7616, 0, 0.7616}
	for i, v := range exp {
		if math.Abs(float64(out.data[i]-v)) > 1e-4 {
			t.Fatalf("out[%d]=%v, want ~%v", i, out.data[i], v)
		}
	}
}

func TestSoftplus(t *testing.T) {
	x := []float32{-1, 0, 1}
	xT := NewOwned(x, []int64{3})

	out, err := Softplus(xT)
	if err != nil {
		t.Fatalf("Softplus: %v", err)
	}

	// softplus(-1) ≈ 0.3133, softplus(0) = ln(2) ≈ 0.6931, softplus(1) ≈ 1.3133
	exp := []float32{0.3133, 0.6931, 1.3133}
	for i, v := range exp {
		if math.Abs(float64(out.data[i]-v)) > 1e-4 {
			t.Fatalf("out[%d]=%v, want ~%v", i, out.data[i], v)
		}
	}
}

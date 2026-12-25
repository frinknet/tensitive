package tensor

import (
	"math"
	"testing"
)

func approxFFT(a, b complex64, tol float64) bool {
	return math.Abs(float64(real(a)-real(b))) <= tol && math.Abs(float64(imag(a)-imag(b))) <= tol
}

func TestFFTIdentity(t *testing.T) {
	// FFT of [1,0,0,0] is all ones.
	x := []float32{1, 0, 0, 0}
	X := FFT(x)
	if len(X) != 4 {
		t.Fatalf("len(X)=%d, want 4", len(X))
	}
	for k, v := range X {
		if !approxFFT(v, complex64(1), 1e-4) {
			t.Fatalf("X[%d]=(%v,%v), want (1,0)", k, real(v), imag(v))
		}
	}
}

func TestFFTCoefficient(t *testing.T) {
	// FFT of [1,1,1,1] is [4,0,0,0].
	x := []float32{1, 1, 1, 1}
	X := FFT(x)
	exp := []complex64{4, 0, 0, 0}
	for k := 0; k < 4; k++ {
		if !approxFFT(X[k], exp[k], 1e-4) {
			t.Fatalf("X[%d]=(%v,%v), want (%v,0)", k, real(X[k]), imag(X[k]), real(exp[k]))
		}
	}
}

func TestFFTZeroPad(t *testing.T) {
	// Non-power-of-two input should zero-pad to next power of two.
	x := []float32{1, 2, 3} // len 3 -> next pow2 4
	X := FFT(x)
	if len(X) != 4 {
		t.Fatalf("len(X)=%d, want 4", len(X))
	}
	// Round-trip through IFFT should recover the original 3 samples (padded).
	y := IFFT(X)
	if len(y) != 4 {
		t.Fatalf("len(IFFT)=%d, want 4", len(y))
	}
	for i := 0; i < 3; i++ {
		if math.Abs(float64(y[i]-x[i])) > 1e-4 {
			t.Fatalf("y[%d]=%v, want %v", i, y[i], x[i])
		}
	}
	if math.Abs(float64(y[3])) > 1e-4 {
		t.Fatalf("padded y[3]=%v, want ~0", y[3])
	}
}

func TestIFFTRoundTrip(t *testing.T) {
	rng := func() []float32 {
		out := make([]float32, 32)
		for i := range out {
			out[i] = float32(i) - 16
		}
		return out
	}
	x := rng()
	X := FFT(x)
	y := IFFT(X)
	if len(y) != len(x) {
		t.Fatalf("len(IFFT)=%d, want %d", len(y), len(x))
	}
	for i := range x {
		if math.Abs(float64(y[i]-x[i])) > 1e-3 {
			t.Fatalf("y[%d]=%v, want %v", i, y[i], x[i])
		}
	}
}

func TestFFTEmpty(t *testing.T) {
	if FFT(nil) != nil {
		t.Fatal("FFT(nil) should be nil")
	}
	if IFFT(nil) != nil {
		t.Fatal("IFFT(nil) should be nil")
	}
	if FFTMag(nil) != nil {
		t.Fatal("FFTMag(nil) should be nil")
	}
}

func TestHannWindow(t *testing.T) {
	w := HannWindow(4)
	if len(w) != 4 {
		t.Fatalf("len(w)=%d, want 4", len(w))
	}
	// Hann(4): [0, 0.5, 1, 0.5] approximately? Actually Hann(n) with n-1 denom:
	// w[i] = 0.5*(1 - cos(2*pi*i/(n-1)))
	// i=0: 0, i=1: 0.5*(1-cos(2pi/3))=0.5*(1-(-0.5))=0.75, i=2: 0.5*(1-cos(4pi/3))=0.75, i=3: 1
	exp := []float32{0, 0.75, 0.75, 0}
	for i := 0; i < 4; i++ {
		if math.Abs(float64(w[i]-exp[i])) > 1e-4 {
			t.Fatalf("w[%d]=%v, want %v", i, w[i], exp[i])
		}
	}
	if len(HannWindow(0)) != 0 {
		t.Fatal("HannWindow(0) should be empty")
	}
	if HannWindow(1)[0] != 1 {
		t.Fatal("HannWindow(1) should be [1]")
	}
}

func TestSTFTRoundTrip(t *testing.T) {
	// A smooth signal should reconstruct approximately via ISTFT.
	x := make([]float32, 1024)
	for i := range x {
		x[i] = float32(math.Sin(2 * math.Pi * 440 * float64(i) / 16000))
	}
	stft, err := STFT(x, 512, 256, 512)
	if err != nil {
		t.Fatalf("STFT: %v", err)
	}
	if len(stft) == 0 {
		t.Fatal("STFT returned no frames")
	}
	rec := ISTFT(stft, 256)
	if len(rec) != (len(stft)-1)*256+512 {
		t.Fatalf("ISTFT len=%d, want %d", len(rec), (len(stft)-1)*256+512)
	}
	// Compare the overlapping region where both x and rec are defined.
	n := len(x)
	if len(rec) < n {
		n = len(rec)
	}
	var diff, energy float64
	for i := 100; i < n-100; i++ {
		d := float64(rec[i] - x[i])
		diff += d * d
		energy += float64(x[i] * x[i])
	}
	if energy > 0 && diff/energy > 0.05 {
		t.Fatalf("STFT/ISTFT round-trip error too high: diff/energy=%v", diff/energy)
	}
}

func TestSTFTMag(t *testing.T) {
	x := []float32{1, 2, 3, 4, 5, 6, 7, 8}
	mag, err := STFTMag(x, 4, 4, 4)
	if err != nil {
		t.Fatalf("STFTMag: %v", err)
	}
	if len(mag) != 2 {
		t.Fatalf("len(mag)=%d, want 2", len(mag))
	}
	if len(mag[0]) != 3 {
		t.Fatalf("len(mag[0])=%d, want 3", len(mag[0]))
	}
	for i, frame := range mag {
		for k, v := range frame {
			if v < 0 {
				t.Fatalf("mag[%d][%d]=%v, negative", i, k, v)
			}
		}
	}
}

func TestSTFTEmpty(t *testing.T) {
	stft, err := STFT(nil, 512, 256, 512)
	if err != nil {
		t.Fatalf("STFT(nil): %v", err)
	}
	if stft != nil {
		t.Fatal("STFT(nil) should be nil")
	}
	rec := ISTFT(nil, 256)
	if rec != nil {
		t.Fatal("ISTFT(nil) should be nil")
	}
}

func TestHzToMelRoundTrip(t *testing.T) {
	for _, f := range []float32{0, 100, 1000, 8000, 16000} {
		m := HzToMel(f)
		back := MelToHz(m)
		if math.Abs(float64(back-f)) > 0.5 {
			t.Fatalf("HzToMel/MelToHz(%v)=%v, want ~%v", f, back, f)
		}
	}
}

func TestMelFilterbankShape(t *testing.T) {
	fb, err := MelFilterbank(8, 512, 16000, 0, 0)
	if err != nil {
		t.Fatalf("MelFilterbank: %v", err)
	}
	if len(fb) != 8 {
		t.Fatalf("len(fb)=%d, want 8", len(fb))
	}
	nBins := 512/2 + 1
	for m := 0; m < 8; m++ {
		if len(fb[m]) != nBins {
			t.Fatalf("len(fb[%d])=%d, want %d", m, len(fb[m]), nBins)
		}
		for _, v := range fb[m] {
			if v < 0 {
				t.Fatalf("fb[%d][%d] negative", m, 0)
			}
		}
	}
}

func TestLogMelSpectrogram(t *testing.T) {
	x := make([]float32, 16000)
	for i := range x {
		x[i] = float32(math.Sin(2 * math.Pi * 440 * float64(i) / 16000))
	}
	mel, err := LogMelSpectrogram(x, 16000, 512, 256, 16, 0, 0, 1e-10)
	if err != nil {
		t.Fatalf("LogMelSpectrogram: %v", err)
	}
	if len(mel) == 0 {
		t.Fatal("LogMelSpectrogram returned no frames")
	}
	if len(mel[0]) != 16 {
		t.Fatalf("len(mel[0])=%d, want 16", len(mel[0]))
	}
	for i, frame := range mel {
		for _, v := range frame {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				t.Fatalf("mel[%d] has NaN/Inf", i)
			}
		}
	}
}

func TestLogMelSpectrogramEmpty(t *testing.T) {
	mel, err := LogMelSpectrogram(nil, 16000, 512, 256, 16, 0, 0, 1e-10)
	if err != nil {
		t.Fatalf("LogMelSpectrogram(nil): %v", err)
	}
	if mel != nil {
		t.Fatal("LogMelSpectrogram(nil) should be nil")
	}
}

func TestResamplePolyphaseIdentity(t *testing.T) {
	x := []float32{1, 2, 3, 4, 5}
	y, err := ResamplePolyphase(x, 1, 1)
	if err != nil {
		t.Fatalf("ResamplePolyphase(1,1): %v", err)
	}
	if len(y) != len(x) {
		t.Fatalf("len(y)=%d, want %d", len(y), len(x))
	}
}

func TestResamplePolyphase(t *testing.T) {
	x := make([]float32, 100)
	for i := range x {
		x[i] = float32(math.Sin(2 * math.Pi * 0.05 * float64(i)))
	}

	// Up 2x: length doubles, low-frequency content preserved.
	y2, err := ResamplePolyphase(x, 2, 1)
	if err != nil {
		t.Fatalf("ResamplePolyphase(2,1): %v", err)
	}
	if len(y2) != 2*len(x) {
		t.Fatalf("up 2x len=%d, want %d", len(y2), 2*len(x))
	}

	// Up == down reduces via gcd to identity.
	yeq, err := ResamplePolyphase(x, 2, 2)
	if err != nil {
		t.Fatalf("ResamplePolyphase(2,2): %v", err)
	}
	if len(yeq) != len(x) {
		t.Fatalf("up==down len=%d, want %d", len(yeq), len(x))
	}

	// Up 3 / down 2: length ceil(100*3/2) = 150.
	y32, err := ResamplePolyphase(x, 3, 2)
	if err != nil {
		t.Fatalf("ResamplePolyphase(3,2): %v", err)
	}
	if len(y32) != (len(x)*3+2-1)/2 {
		t.Fatalf("up3/down2 len=%d, want %d", len(y32), (len(x)*3+2-1)/2)
	}

	// DC is preserved (all ones stays all ones, up to edge transient).
	dc := make([]float32, 50)
	for i := range dc {
		dc[i] = 1
	}
	dcOut, err := ResamplePolyphase(dc, 1, 1)
	if err != nil {
		t.Fatalf("ResamplePolyphase dc: %v", err)
	}
	edge := 8
	start := edge
	end := len(dcOut) - edge
	if end > start {
		var dev float64
		for i := start; i < end; i++ {
			dev += math.Abs(float64(dcOut[i]) - 1)
		}
		n := end - start
		if dev/float64(n) > 0.1 {
			t.Fatalf("DC not preserved: mean deviation %v", dev/float64(n))
		}
	}
}

func TestResamplePolyphaseErrors(t *testing.T) {
	if _, err := ResamplePolyphase([]float32{1}, 0, 1); err == nil {
		t.Fatal("expected error for up=0")
	}
	if _, err := ResamplePolyphase([]float32{1}, 1, 0); err == nil {
		t.Fatal("expected error for down=0")
	}
	if _, err := ResamplePolyphase(nil, 2, 1); err != nil {
		t.Fatalf("ResamplePolyphase(nil): %v", err)
	}
}

func TestPreEmphasisDeEmphasisRoundTrip(t *testing.T) {
	x := []float32{1, 2, 3, 4, 5, 0, -1, -2}
	coeff := float32(0.95)
	pe := PreEmphasis(x, coeff)
	if len(pe) != len(x) {
		t.Fatalf("len(pe)=%d, want %d", len(pe), len(x))
	}
	if pe[0] != x[0] {
		t.Fatalf("pe[0]=%v, want %v", pe[0], x[0])
	}
	// y[1] = x[1] - coeff*x[0]
	if math.Abs(float64(pe[1]-(x[1]-coeff*x[0]))) > 1e-6 {
		t.Fatalf("pe[1]=%v, want %v", pe[1], x[1]-coeff*x[0])
	}

	// De-emphasis of pre-emphasis recovers x exactly.
	de := DeEmphasis(pe, coeff)
	for i := range x {
		if math.Abs(float64(de[i]-x[i])) > 1e-4 {
			t.Fatalf("de[%d]=%v, want %v", i, de[i], x[i])
		}
	}
}

func TestPreEmphasisEmpty(t *testing.T) {
	if PreEmphasis(nil, 0.95) != nil {
		t.Fatal("PreEmphasis(nil) should be nil")
	}
	if DeEmphasis(nil, 0.95) != nil {
		t.Fatal("DeEmphasis(nil) should be nil")
	}
}

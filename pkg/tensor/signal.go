package tensor

import (
	"errors"
	"math"
)

// ---------- FFT (radix-2 Cooley-Tukey, iterative) ----------

// nextPow2 returns the smallest power of two >= n. Returns 1 for n <= 1.
func nextPow2(n int) int {
	p := 1
	for p < n {
		p *= 2
	}
	return p
}

// bitReverse reverses the low `bits` bits of n.
func bitReverse(n uint32, bits uint) uint32 {
	var r uint32
	for i := uint(0); i < bits; i++ {
		r = (r << 1) | (n & 1)
		n >>= 1
	}
	return r
}

// fftInPlace computes the radix-2 Cooley-Tukey FFT of x in place.
// n must be a power of two. inverse=true computes the inverse FFT (without the
// 1/n normalization — callers apply that separately).
func fftInPlace(x []complex64, inverse bool) {
	n := len(x)
	if n <= 1 {
		return
	}

	bits := uint(0)
	for m := n; m > 1; m >>= 1 {
		bits++
	}

	// Bit-reversal permutation.
	for i := uint32(0); i < uint32(n); i++ {
		j := bitReverse(i, bits)
		if i < j {
			x[i], x[j] = x[j], x[i]
		}
	}

	// Iterative butterflies.
	sign := 1.0
	if inverse {
		sign = -1.0
	}
	for size := 2; size <= n; size <<= 1 {
		half := size >> 1
		ang := sign * 2 * math.Pi / float64(size)
		wstep := complex64(complex(math.Cos(ang), math.Sin(ang)))
		for start := 0; start < n; start += size {
			w := complex64(1)
			for k := 0; k < half; k++ {
				u := x[start+k]
				v := x[start+k+half] * w
				x[start+k] = u + v
				x[start+k+half] = u - v
				w *= wstep
			}
		}
	}
}

// FFT computes the radix-2 Cooley-Tukey FFT of x.
// If len(x) is not a power of two, x is zero-padded to the next power of two.
// Returns the complex spectrum of length nextPow2(len(x)).
// An empty input returns nil.
func FFT(x []float32) []complex64 {
	if len(x) == 0 {
		return nil
	}
	n := nextPow2(len(x))
	z := make([]complex64, n)
	for i, v := range x {
		z[i] = complex(v, 0)
	}
	fftInPlace(z, false)
	return z
}

// IFFT computes the inverse FFT of X, returning the real-valued signal.
// X must be the output of FFT (or a conjugate-symmetric spectrum).
// Returns nil for empty input.
func IFFT(X []complex64) []float32 {
	if len(X) == 0 {
		return nil
	}
	n := len(X)
	z := make([]complex64, n)
	copy(z, X)
	fftInPlace(z, true)
	out := make([]float32, n)
	for i, v := range z {
		out[i] = float32(float64(real(v)) / float64(n))
	}
	return out
}

// FFTMag returns the magnitude spectrum |FFT(x)| of length nextPow2(len(x)).
func FFTMag(x []float32) []float32 {
	X := FFT(x)
	if X == nil {
		return nil
	}
	out := make([]float32, len(X))
	for i, v := range X {
		out[i] = float32(math.Sqrt(float64(real(v)*real(v) + imag(v)*imag(v))))
	}
	return out
}

// ---------- Window functions ----------

// HannWindow returns a Hann window of length n.
func HannWindow(n int) []float32 {
	w := make([]float32, n)
	if n == 0 {
		return w
	}
	if n == 1 {
		w[0] = 1
		return w
	}
	den := float64(n - 1)
	for i := 0; i < n; i++ {
		w[i] = float32(0.5 * (1.0 - math.Cos(2*math.Pi*float64(i)/den)))
	}
	return w
}

// ---------- STFT / ISTFT ----------

// STFT computes the short-time Fourier transform of x.
// x is framed into windows of length `frame` with hop `hop`. Each frame is
// multiplied by a Hann window and zero-padded to `nfft` (next power of two of
// frame if nfft <= frame). Returns a [][]complex64 of shape [n_frames][nfft/2+1]
// (one-sided spectrum, the usable half of the FFT).
//
// nfft <= 0 means use nextPow2(frame). hop <= 0 means hop = frame.
// frame <= 0 returns an error.
func STFT(x []float32, frame, hop, nfft int) ([][]complex64, error) {
	if frame <= 0 {
		return nil, errors.New("tensor: STFT requires frame > 0")
	}
	if hop <= 0 {
		hop = frame
	}
	if nfft <= 0 {
		nfft = nextPow2(frame)
	}
	if nfft < frame {
		nfft = nextPow2(frame)
	}

	if len(x) == 0 {
		return nil, nil
	}

	win := HannWindow(frame)

	nFrames := 0
	for start := 0; start+frame <= len(x); start += hop {
		nFrames++
	}
	if nFrames == 0 {
		return nil, nil
	}

	half := nfft/2 + 1
	out := make([][]complex64, nFrames)
	frameBuf := make([]complex64, nfft)
	fi := 0
	for start := 0; start+frame <= len(x); start += hop {
		for i := 0; i < nfft; i++ {
			frameBuf[i] = 0
		}
		for i := 0; i < frame; i++ {
			frameBuf[i] = complex(x[start+i]*win[i], 0)
		}
		fftInPlace(frameBuf, false)
		out[fi] = make([]complex64, half)
		for k := 0; k < half; k++ {
			out[fi][k] = frameBuf[k]
		}
		fi++
	}
	return out, nil
}

// STFTMag returns the magnitude spectrogram |STFT(x)| of shape [n_frames][nfft/2+1].
func STFTMag(x []float32, frame, hop, nfft int) ([][]float32, error) {
	stft, err := STFT(x, frame, hop, nfft)
	if err != nil {
		return nil, err
	}
	if stft == nil {
		return nil, nil
	}
	out := make([][]float32, len(stft))
	for i, frame := range stft {
		out[i] = make([]float32, len(frame))
		for k, v := range frame {
			out[i][k] = float32(math.Sqrt(float64(real(v)*real(v) + imag(v)*imag(v))))
		}
	}
	return out, nil
}

// ISTFT reconstructs a signal from its one-sided STFT via overlap-add with the
// same Hann window used by STFT. `hop` must match the STFT hop. Returns nil for
// empty input. The output length is (n_frames-1)*hop + frame, where frame is
// derived from the FFT size: frame = 2*(ncols-1).
func ISTFT(stft [][]complex64, hop int) []float32 {
	if len(stft) == 0 || hop <= 0 {
		return nil
	}
	nFrames := len(stft)
	ncols := len(stft[0])
	if ncols == 0 {
		return nil
	}
	frame := 2 * (ncols - 1)

	outLen := (nFrames-1)*hop + frame
	out := make([]float32, outLen)
	wsum := make([]float32, outLen)
	win := HannWindow(frame)

	for fi := 0; fi < nFrames; fi++ {
		start := fi * hop
		// Inverse FFT: conjugate, FFT, conjugate, scale.
		n := 2 * (ncols - 1)
		z := make([]complex64, n)
		// Full spectrum: one-sided [0..ncols-1] + conjugate mirror.
		for k := 0; k < ncols; k++ {
			z[k] = stft[fi][k]
		}
		for k := ncols; k < n; k++ {
			m := n - k
			z[k] = conj(stft[fi][m])
		}
		fftInPlace(z, true)
		for i := 0; i < n; i++ {
			v := float32(float64(real(z[i])) / float64(n))
			out[start+i] += v * win[i]
			wsum[start+i] += win[i] * win[i]
		}
	}

	// Normalize by window energy to undo overlap-add scaling.
	for i := 0; i < outLen; i++ {
		if wsum[i] > 1e-7 {
			out[i] /= wsum[i]
		}
	}
	return out
}

func conj(c complex64) complex64 {
	return complex(real(c), -imag(c))
}

// ---------- Mel filterbank ----------

// HzToMel converts frequency in Hz to the Mel scale.
func HzToMel(f float32) float32 {
	return float32(2595.0 * math.Log10(1+float64(f)/700.0))
}

// MelToHz converts Mel scale back to frequency in Hz.
func MelToHz(m float32) float32 {
	return float32(700.0 * (math.Pow(10, float64(m)/2595.0) - 1.0))
}

// MelFilterbank builds a triangular mel filterbank of shape [nMels][nfft/2+1].
// sampleRate is in Hz; fmin/fmax are the band edges (fmax<=0 means sampleRate/2).
func MelFilterbank(nMels int, nFFT, sampleRate int, fmin, fmax float32) ([][]float32, error) {
	if nMels <= 0 {
		return nil, errors.New("tensor: MelFilterbank requires nMels > 0")
	}
	if nFFT <= 0 {
		return nil, errors.New("tensor: MelFilterbank requires nFFT > 0")
	}
	if sampleRate <= 0 {
		return nil, errors.New("tensor: MelFilterbank requires sampleRate > 0")
	}
	if fmax <= 0 {
		fmax = float32(sampleRate) / 2
	}

	nBins := nFFT/2 + 1
	fftFreqs := make([]float32, nBins)
	for k := 0; k < nBins; k++ {
		fftFreqs[k] = float32(k) * float32(sampleRate) / float32(nFFT)
	}

	melMin := HzToMel(fmin)
	melMax := HzToMel(fmax)
	melPoints := make([]float32, nMels+2)
	for i := 0; i < nMels+2; i++ {
		t := float32(i) / float32(nMels+1)
		melPoints[i] = MelToHz(melMin + t*(melMax-melMin))
	}

	filterbank := make([][]float32, nMels)
	for m := 0; m < nMels; m++ {
		fm := make([]float32, nBins)
		left, center, right := melPoints[m], melPoints[m+1], melPoints[m+2]
		for k := 0; k < nBins; k++ {
			f := fftFreqs[k]
			switch {
			case f > left && f <= center:
				fm[k] = (f - left) / (center - left)
			case f > center && f < right:
				fm[k] = (right - f) / (right - center)
			}
		}
		// Slaney-style area normalization so each filter sums to 1 in mel space.
		var area float32
		for k := 0; k < nBins; k++ {
			area += fm[k]
		}
		if area > 0 {
			binWidth := float32(sampleRate) / float32(nFFT)
			melWidth := HzToMel(right) - HzToMel(left)
			if melWidth > 0 {
				scale := 2.0 / (melWidth * binWidth)
				for k := 0; k < nBins; k++ {
					fm[k] *= scale
				}
			}
		}
		filterbank[m] = fm
	}
	return filterbank, nil
}

// ---------- Log-mel spectrogram ----------

// LogMelSpectrogram computes a log-mel spectrogram of x:
//
//	STFT -> power spectrum -> mel filterbank -> log(max(S, floor))
//
// sampleRate in Hz. Returns shape [n_frames][n_mels].
// floor clamps the log argument (e.g. 1e-10) to avoid log(0).
func LogMelSpectrogram(x []float32, sampleRate, nFFT, hop, nMels int, fmin, fmax, floor float32) ([][]float32, error) {
	if floor <= 0 {
		floor = 1e-10
	}
	mag, err := STFTMag(x, nFFT, hop, nFFT)
	if err != nil {
		return nil, err
	}
	if mag == nil {
		return nil, nil
	}

	fb, err := MelFilterbank(nMels, nFFT, sampleRate, fmin, fmax)
	if err != nil {
		return nil, err
	}

	nBins := nFFT/2 + 1
	out := make([][]float32, len(mag))
	for i, frame := range mag {
		// Power spectrum.
		powSpec := make([]float32, nBins)
		for k := 0; k < nBins; k++ {
			powSpec[k] = frame[k] * frame[k]
		}
		// Apply mel filterbank.
		mel := make([]float32, nMels)
		for m := 0; m < nMels; m++ {
			var s float32
			for k := 0; k < nBins; k++ {
				s += powSpec[k] * fb[m][k]
			}
			if s < floor {
				s = floor
			}
			mel[m] = float32(math.Log(float64(s)))
		}
		out[i] = mel
	}
	return out, nil
}

// ---------- Polyphase resampling ----------

// ResamplePolyphase resamples x by the rational factor up/down using a
// windowed-sinc lowpass FIR filter with polyphase decomposition.
// up and down must be > 0. The filter cutoff is min(1/up, 1/down) of the
// Nyquist frequency, with `taps` lobes of the sinc (default 8 if <= 0).
func ResamplePolyphase(x []float32, up, down int) ([]float32, error) {
	if up <= 0 || down <= 0 {
		return nil, errors.New("tensor: ResamplePolyphase requires up > 0 and down > 0")
	}
	if len(x) == 0 {
		return nil, nil
	}

	// Normalize ratio.
	g := gcdInt(up, down)
	up /= g
	down /= g

	// Cutoff (fraction of Nyquist) = min(1/up, 1/down). Clamp just below 0.5
	// to avoid the sinc nulling that occurs at exactly 0.5 (even taps vanish).
	cutoff := 1.0 / float64(up)
	if 1.0/float64(down) < cutoff {
		cutoff = 1.0 / float64(down)
	}
	if cutoff > 0.49 {
		cutoff = 0.49
	}
	if cutoff < 0.01 {
		cutoff = 0.01
	}

	taps := 8
	nTaps := 2*taps + 1

	// Design lowpass FIR: windowed sinc with cutoff, gain = up (energy
	// compensation for insertion of zeros).
	hn := make([]float64, nTaps)
	center := float64(nTaps-1) / 2.0
	var sum float64
	for i := 0; i < nTaps; i++ {
		xf := float64(i) - center
		var v float64
		if xf == 0 {
			v = cutoff
		} else {
			v = cutoff * math.Sin(math.Pi*cutoff*xf) / (math.Pi * cutoff * xf)
		}
		// Hann window.
		w := 0.5 * (1.0 - math.Cos(2*math.Pi*float64(i)/float64(nTaps-1)))
		hn[i] = v * w * float64(up)
		sum += hn[i]
	}

	// Upsample by inserting zeros, then filter and downsample.
	// Output length: ceil(len(x) * up / down). Taps beyond the input range
	// are treated as zero (implicit zero-padding at the edges).
	outLen := (len(x)*up + down - 1) / down
	out := make([]float32, outLen)

	// Polyphase: process each output sample directly without materializing
	// the zero-padded upsampled signal.
	for n := 0; n < outLen; n++ {
		// Input sample index (fractional) that this output corresponds to.
		inPos := float64(n*down) / float64(up)
		start := int(math.Floor(inPos)) - taps
		var acc float64
		for j := 0; j < nTaps; j++ {
			idx := start + j
			if idx >= 0 && idx < len(x) {
				acc += hn[j] * float64(x[idx])
			}
		}
		out[n] = float32(acc)
	}
	return out, nil
}

func gcdInt(a, b int) int {
	for b != 0 {
		a, b = b, a%b
	}
	return a
}

// ---------- Pre-emphasis / De-emphasis ----------

// PreEmphasis applies a first-order pre-emphasis filter:
//
//	y[n] = x[n] - coeff * x[n-1], y[0] = x[0]
//
// coeff is typically 0.95–0.97 for speech.
func PreEmphasis(x []float32, coeff float32) []float32 {
	if len(x) == 0 {
		return nil
	}
	out := make([]float32, len(x))
	out[0] = x[0]
	for i := 1; i < len(x); i++ {
		out[i] = x[i] - coeff*x[i-1]
	}
	return out
}

// DeEmphasis applies the inverse first-order de-emphasis filter:
//
//	y[n] = x[n] + coeff * y[n-1], y[0] = x[0]
func DeEmphasis(x []float32, coeff float32) []float32 {
	if len(x) == 0 {
		return nil
	}
	out := make([]float32, len(x))
	out[0] = x[0]
	for i := 1; i < len(x); i++ {
		out[i] = x[i] + coeff*out[i-1]
	}
	return out
}

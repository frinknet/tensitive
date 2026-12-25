package tensor

import (
	"errors"
	"fmt"
	"math"
)

// ---------- RMSNorm ----------
// RMSNorm applies root mean square normalization:
//
//	y = x * weight / sqrt(mean(x^2) + eps)
//
// x is any rank; normalization is over the last dimension.
// weight is [C] or nil.
func RMSNorm(x, weight *Tensor, eps float32) (*Tensor, error) {
	if x == nil {
		return nil, errors.New("tensor: rmsnorm requires non-nil x")
	}
	if x.Rank() < 1 {
		return nil, errors.New("tensor: rmsnorm requires rank >= 1")
	}

	C := int(x.shape[x.Rank()-1])
	nonChan := int64(1)
	for i := 0; i < x.Rank()-1; i++ {
		nonChan *= x.shape[i]
	}

	var wData []float32
	if weight != nil {
		wData = weight.RawData()
	}

	// GPU path: normalize all rows at once, then apply weight on CPU.
	if GPUAvailable() {
		out := make([]float32, len(x.RawData()))
		if err := rmsNormF32GPU(x.RawData(), out, int(nonChan), C, eps); err == nil {
			if wData != nil {
				for i := range out {
					out[i] *= wData[i%int(C)]
				}
			}
			outShape := make([]int64, x.Rank())
			copy(outShape, x.shape)
			return NewOwned(out, outShape), nil
		}
	}

	// CPU fallback.
	out := make([]float32, len(x.RawData()))
	xData := x.RawData()

	baseOut := 0
	for nc := int64(0); nc < nonChan; nc++ {
		base := nc * int64(C)

		// Compute mean of squares
		var meanSq float64
		for c := 0; c < C; c++ {
			v := float64(xData[base+int64(c)])
			meanSq += v * v
		}
		meanSq /= float64(C)
		invStd := float32(1.0 / math.Sqrt(meanSq+float64(eps)))

		for c := 0; c < C; c++ {
			v := xData[base+int64(c)] * invStd
			if wData != nil {
				v *= wData[c]
			}
			out[baseOut+c] = v
		}
		baseOut += C
	}

	outShape := make([]int64, x.Rank())
	copy(outShape, x.shape)
	return NewOwned(out, outShape), nil
}

// ---------- InstanceNorm ----------
// InstanceNorm applies per-channel per-instance normalization:
//
//	y = (x - mean) / sqrt(var + eps) * weight + bias
//
// x is [N, H, W, C] (or any rank >= 2 where last dim is C).
// weight and bias are [C] or nil.
func InstanceNorm(x, weight, bias *Tensor, eps float32) (*Tensor, error) {
	if x == nil {
		return nil, errors.New("tensor: instancenorm requires non-nil x")
	}
	if x.Rank() < 2 {
		return nil, errors.New("tensor: instancenorm requires rank >= 2")
	}

	C := int(x.shape[x.Rank()-1])
	nonChan := int64(1)
	for i := 0; i < x.Rank()-1; i++ {
		nonChan *= x.shape[i]
	}

	var wData, bData []float32
	if weight != nil {
		wData = weight.RawData()
	}
	if bias != nil {
		bData = bias.RawData()
	}

	// GPU path: normalize all rows at once, then apply weight/bias on CPU.
	if GPUAvailable() {
		out := make([]float32, len(x.RawData()))
		if err := layerNormF32GPU(x.RawData(), out, int(nonChan), C, eps); err == nil {
			if wData != nil {
				for i := range out {
					out[i] *= wData[i%int(C)]
				}
			}
			if bData != nil {
				for i := range out {
					out[i] += bData[i%int(C)]
				}
			}
			outShape := make([]int64, x.Rank())
			copy(outShape, x.shape)
			return NewOwned(out, outShape), nil
		}
	}

	// CPU fallback.
	out := make([]float32, len(x.RawData()))
	xData := x.RawData()

	for nc := int64(0); nc < nonChan; nc++ {
		base := nc * int64(C)

		// Compute mean
		var mean float64
		for c := 0; c < C; c++ {
			mean += float64(xData[base+int64(c)])
		}
		mean /= float64(C)

		// Compute variance
		var variance float64
		for c := 0; c < C; c++ {
			d := float64(xData[base+int64(c)]) - mean
			variance += d * d
		}
		variance /= float64(C)
		invStd := float32(1.0 / math.Sqrt(variance+float64(eps)))

		for c := 0; c < C; c++ {
			v := (xData[base+int64(c)] - float32(mean)) * invStd
			if wData != nil {
				v *= wData[c]
			}
			if bData != nil {
				v += bData[c]
			}
			out[base+int64(c)] = v
		}
	}

	outShape := make([]int64, x.Rank())
	copy(outShape, x.shape)
	return NewOwned(out, outShape), nil
}

// ---------- BatchNorm ----------
// BatchNorm applies per-channel batch normalization over the batch dim:
//
//	y = (x - mean) / sqrt(var + eps) * weight + bias
//
// x is [N, ...] any rank >= 2. Statistics computed over batch and all
// non-channel dims per channel. weight and bias are [C] or nil.
func BatchNorm(x, weight, bias *Tensor, eps float32) (*Tensor, error) {
	if x == nil {
		return nil, errors.New("tensor: batchnorm requires non-nil x")
	}
	if x.Rank() < 2 {
		return nil, errors.New("tensor: batchnorm requires rank >= 2")
	}

	C := int(x.shape[x.Rank()-1])
	nonChan := int64(1)
	for i := 0; i < x.Rank()-1; i++ {
		nonChan *= x.shape[i]
	}
	total := int(nonChan) * C

	out := make([]float32, total)
	xData := x.RawData()
	var wData, bData []float32
	if weight != nil {
		wData = weight.RawData()
	}
	if bias != nil {
		bData = bias.RawData()
	}

	// Compute per-channel mean and variance over batch+spatial dims
	means := make([]float64, C)
	vars := make([]float64, C)
	for c := 0; c < C; c++ {
		var sum float64
		for nc := int64(0); nc < nonChan; nc++ {
			sum += float64(xData[nc*int64(C)+int64(c)])
		}
		means[c] = sum / float64(nonChan)
		var varSum float64
		for nc := int64(0); nc < nonChan; nc++ {
			d := float64(xData[nc*int64(C)+int64(c)]) - means[c]
			varSum += d * d
		}
		vars[c] = varSum / float64(nonChan)
	}
	invStds := make([]float32, C)
	for c := 0; c < C; c++ {
		invStds[c] = float32(1.0 / math.Sqrt(vars[c]+float64(eps)))
	}

	for nc := int64(0); nc < nonChan; nc++ {
		base := nc * int64(C)
		for c := 0; c < C; c++ {
			v := (xData[base+int64(c)] - float32(means[c])) * invStds[c]
			if wData != nil {
				v *= wData[c]
			}
			if bData != nil {
				v += bData[c]
			}
			out[base+int64(c)] = v
		}
	}

	outShape := make([]int64, x.Rank())
	copy(outShape, x.shape)
	return NewOwned(out, outShape), nil
}

// ---------- AdaLN ----------
// AdaLN applies adaptive layer normalization:
//
//	y = (1 + gamma) * x_norm + beta
//
// where x_norm = LayerNorm(x), gamma and beta are condition vectors [C].
func AdaLN(x, gamma, beta *Tensor, eps float32) (*Tensor, error) {
	if x == nil {
		return nil, errors.New("tensor: adaln requires non-nil x")
	}
	if x.Rank() < 1 {
		return nil, errors.New("tensor: adaln requires rank >= 1")
	}

	C := int(x.shape[x.Rank()-1])
	nonChan := int64(1)
	for i := 0; i < x.Rank()-1; i++ {
		nonChan *= x.shape[i]
	}

	out := make([]float32, len(x.RawData()))
	xData := x.RawData()
	gData := gamma.RawData()
	bData := beta.RawData()

	for nc := int64(0); nc < nonChan; nc++ {
		base := nc * int64(C)

		// Compute mean
		var mean float64
		for c := 0; c < C; c++ {
			mean += float64(xData[base+int64(c)])
		}
		mean /= float64(C)

		// Compute variance
		var variance float64
		for c := 0; c < C; c++ {
			d := float64(xData[base+int64(c)]) - mean
			variance += d * d
		}
		variance /= float64(C)
		invStd := float32(1.0 / math.Sqrt(variance+float64(eps)))

		for c := 0; c < C; c++ {
			xn := (xData[base+int64(c)] - float32(mean)) * invStd
			out[base+int64(c)] = (1+gData[c])*xn + bData[c]
		}
	}

	outShape := make([]int64, x.Rank())
	copy(outShape, x.shape)
	return NewOwned(out, outShape), nil
}

// ---------- AdaGN ----------
// AdaGN applies adaptive group normalization with per-group adaptive
// scale and shift from condition vectors.
func AdaGN(x, gamma, beta *Tensor, numGroups int, eps float32) (*Tensor, error) {
	if x == nil {
		return nil, errors.New("tensor: adagn requires non-nil x")
	}
	if x.Rank() < 1 {
		return nil, errors.New("tensor: adagn requires rank >= 1")
	}

	C := int(x.shape[x.Rank()-1])
	if C%numGroups != 0 {
		return nil, fmt.Errorf("tensor: adagn channels %d not divisible by groups %d", C, numGroups)
	}
	channelsPerGroup := C / numGroups

	nonChan := int64(1)
	for i := 0; i < x.Rank()-1; i++ {
		nonChan *= x.shape[i]
	}

	out := make([]float32, len(x.RawData()))
	xData := x.RawData()
	gData := gamma.RawData()
	bData := beta.RawData()

	for nc := int64(0); nc < nonChan; nc++ {
		base := nc * int64(C)
		for g := 0; g < numGroups; g++ {
			groupBase := base + int64(g*channelsPerGroup)

			// Compute mean
			var mean float64
			for c := 0; c < channelsPerGroup; c++ {
				mean += float64(xData[groupBase+int64(c)])
			}
			mean /= float64(channelsPerGroup)

			// Compute variance
			var variance float64
			for c := 0; c < channelsPerGroup; c++ {
				d := float64(xData[groupBase+int64(c)]) - mean
				variance += d * d
			}
			variance /= float64(channelsPerGroup)
			invStd := float32(1.0 / math.Sqrt(variance+float64(eps)))

			for c := 0; c < channelsPerGroup; c++ {
				idx := groupBase + int64(c)
				xn := (xData[idx] - float32(mean)) * invStd
				out[idx] = (1+gData[idx])*xn + bData[idx]
			}
		}
	}

	outShape := make([]int64, x.Rank())
	copy(outShape, x.shape)
	return NewOwned(out, outShape), nil
}

// ---------- L2Norm ----------
// L2Norm normalizes x to unit L2 norm along the last dimension:
//
//	y = x / max(||x||_2, eps)
func L2Norm(x *Tensor, eps float32) (*Tensor, error) {
	if x == nil {
		return nil, errors.New("tensor: l2norm requires non-nil x")
	}
	if x.Rank() < 1 {
		return nil, errors.New("tensor: l2norm requires rank >= 1")
	}

	C := int(x.shape[x.Rank()-1])
	nonChan := int64(1)
	for i := 0; i < x.Rank()-1; i++ {
		nonChan *= x.shape[i]
	}

	out := make([]float32, len(x.RawData()))
	xData := x.RawData()

	for nc := int64(0); nc < nonChan; nc++ {
		base := nc * int64(C)

		// Compute L2 norm
		var normSq float64
		for c := 0; c < C; c++ {
			v := float64(xData[base+int64(c)])
			normSq += v * v
		}
		norm := float32(math.Sqrt(normSq))
		if norm < eps {
			norm = eps
		}
		invNorm := 1 / norm

		for c := 0; c < C; c++ {
			out[base+int64(c)] = xData[base+int64(c)] * invNorm
		}
	}

	outShape := make([]int64, x.Rank())
	copy(outShape, x.shape)
	return NewOwned(out, outShape), nil
}

// ---------- LpNorm ----------
// LpNorm normalizes x to unit Lp norm along the last dimension:
//
//	y = x / max(||x||_p, eps)
func LpNorm(x *Tensor, p float32, eps float32) (*Tensor, error) {
	if x == nil {
		return nil, errors.New("tensor: lpnorm requires non-nil x")
	}
	if x.Rank() < 1 {
		return nil, errors.New("tensor: lpnorm requires rank >= 1")
	}
	if p <= 0 {
		return nil, fmt.Errorf("tensor: lpnorm p must be positive, got %v", p)
	}

	C := int(x.shape[x.Rank()-1])
	nonChan := int64(1)
	for i := 0; i < x.Rank()-1; i++ {
		nonChan *= x.shape[i]
	}

	out := make([]float32, len(x.RawData()))
	xData := x.RawData()

	for nc := int64(0); nc < nonChan; nc++ {
		base := nc * int64(C)

		// Compute Lp norm
		var normP float64
		for c := 0; c < C; c++ {
			v := math.Abs(float64(xData[base+int64(c)]))
			normP += math.Pow(v, float64(p))
		}
		norm := float32(math.Pow(normP, 1.0/float64(p)))
		if norm < eps {
			norm = eps
		}
		invNorm := 1 / norm

		for c := 0; c < C; c++ {
			out[base+int64(c)] = xData[base+int64(c)] * invNorm
		}
	}

	outShape := make([]int64, x.Rank())
	copy(outShape, x.shape)
	return NewOwned(out, outShape), nil
}

// ---------- WeightNorm ----------
// WeightNorm applies weight normalization:
//
//	y = weight * (x / ||x||) * scale
//
// where scale is a learnable scalar. This reparameterizes weights as
// direction * magnitude.
func WeightNorm(x, scale *Tensor) (*Tensor, error) {
	if x == nil {
		return nil, errors.New("tensor: weightnorm requires non-nil x")
	}
	if x.Rank() < 1 {
		return nil, errors.New("tensor: weightnorm requires rank >= 1")
	}

	C := int(x.shape[x.Rank()-1])
	nonChan := int64(1)
	for i := 0; i < x.Rank()-1; i++ {
		nonChan *= x.shape[i]
	}

	var s float32 = 1
	if scale != nil {
		s = scale.RawData()[0]
	}

	out := make([]float32, len(x.RawData()))
	xData := x.RawData()

	for nc := int64(0); nc < nonChan; nc++ {
		base := nc * int64(C)

		// Compute norm
		var normSq float64
		for c := 0; c < C; c++ {
			v := float64(xData[base+int64(c)])
			normSq += v * v
		}
		norm := float32(math.Sqrt(normSq))
		if norm == 0 {
			norm = 1
		}
		invNorm := 1 / norm

		for c := 0; c < C; c++ {
			out[base+int64(c)] = xData[base+int64(c)] * invNorm * s
		}
	}

	outShape := make([]int64, x.Rank())
	copy(outShape, x.shape)
	return NewOwned(out, outShape), nil
}

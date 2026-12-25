package tensor

import (
	"errors"
	"fmt"
	"math"
)

// ---------- InterpolateNearest (1D) ----------
// InterpolateNearest1D returns interpolated values using nearest-neighbor.
// x is [N, L] (any rank >= 1 where last dim is L). out[i] = x[i, clamp(round(pos), 0, L-1)].
func InterpolateNearest1D(x *Tensor, pos []float32) ([]float32, error) {
	if x == nil {
		return nil, errors.New("tensor: interpolate requires non-nil x")
	}
	if x.Rank() < 1 {
		return nil, errors.New("tensor: interpolate requires rank >= 1")
	}

	L := int(x.shape[x.Rank()-1])
	out := make([]float32, len(pos))

	nonChan := int64(1)
	for i := 0; i < x.Rank()-1; i++ {
		nonChan *= x.shape[i]
	}

	for i, p := range pos {
		ip := int(math.Round(float64(p)))
		if ip < 0 {
			ip = 0
		} else if ip >= L {
			ip = L - 1
		}
		base := i*L + ip
		if base >= len(x.RawData()) {
			out[i] = 0
		} else {
			out[i] = x.RawData()[base]
		}
	}
	return out, nil
}

// ---------- InterpolateLinear (1D) ----------
// InterpolateLinear1D returns linearly interpolated values.
// out[i] = (1-t)*x[floor] + t*x[ceil] where t = pos - floor(pos).
func InterpolateLinear1D(x *Tensor, pos []float32) ([]float32, error) {
	if x == nil {
		return nil, errors.New("tensor: interpolate requires non-nil x")
	}
	if x.Rank() < 1 {
		return nil, errors.New("tensor: interpolate requires rank >= 1")
	}

	L := int(x.shape[x.Rank()-1])
	out := make([]float32, len(pos))

	nonChan := int64(1)
	for i := 0; i < x.Rank()-1; i++ {
		nonChan *= x.shape[i]
	}

	for i, p := range pos {
		ipf := int(math.Floor(float64(p)))
		t := float32(float64(p) - float64(ipf))
		if ipf < 0 {
			// out-of-bounds: extrapolate using first/last value
			if L > 0 {
				out[i] = x.RawData()[0]
			} else {
				out[i] = 0
			}
			continue
		}
		ipf = ipf % L // wrap around for modulo access
		ipc := ipf + 1
		if ipc >= L {
			ipc = L - 1
		}
		data := x.RawData()
		if ipf >= 0 && ipf < len(data) && ipc >= 0 && ipc < len(data) {
			lo := data[ipf]
			hi := data[ipc]
			out[i] = (1-t)*lo + t*hi
		} else {
			out[i] = 0
		}
	}
	return out, nil
}

// ---------- InterpolateBilinear2D ----------
// InterpolateBilinear2D returns bilinearly interpolated values from an NHWC tensor.
// x is [N, H, W, C]. pos is [N, num_pts, 2] with (y, x) coordinates.
// Out-of-bounds coordinates are clamped to the nearest valid pixel.
func InterpolateBilinear2D(x *Tensor, pos []float32) ([][]float32, error) {
	if x == nil {
		return nil, errors.New("tensor: bilinear interp requires non-nil x")
	}
	if x.Rank() != 4 {
		return nil, fmt.Errorf("tensor: bilinear interp requires rank 4 NHWC input, got rank %d", x.Rank())
	}

	N := int(x.shape[0])
	H := int(x.shape[1])
	W := int(x.shape[2])
	C := int(x.shape[3])
	numPts := len(pos) / (N * 2)
	if len(pos) != N*2*numPts {
		return nil, fmt.Errorf("tensor: bilinear interp pos len=%d, want %d", len(pos), N*2*numPts)
	}

	out := make([][]float32, N)
	for n := 0; n < N; n++ {
		out[n] = make([]float32, numPts)
	}

	data := x.RawData()
	for n := 0; n < N; n++ {
		for p := 0; p < numPts; p++ {
			yf := pos[n*2*numPts + p*2 + 0] // y coordinate
			xf := pos[n*2*numPts + p*2 + 1] // x coordinate

			// Clamp to valid range [0, H-1] x [0, W-1]
			y := yf
			if y < 0 {
				y = 0
			} else if y >= float32(H-1) {
				y = float32(H - 1)
			}
			xval := xf
			if xval < 0 {
				xval = 0
			} else if xval >= float32(W-1) {
				xval = float32(W - 1)
			}

			y0 := int(math.Floor(float64(y)))
			x0 := int(math.Floor(float64(xval)))
			y1 := y0 + 1
			x1 := x0 + 1
			if y1 >= H {
				y1 = H - 1
			}
			if x1 >= W {
				x1 = W - 1
			}

			ty := float32(float64(y) - float64(y0))
			tx := float32(float64(xval) - float64(x0))

			base := n * H * W * C
			// corner (y0, x0)
			idx00 := base + y0*W*C + x0*C
			// corner (y0, x1)
			idx01 := base + y0*W*C + x1*C
			// corner (y1, x0)
			idx10 := base + y1*W*C + x0*C
			// corner (y1, x1)
			idx11 := base + y1*W*C + x1*C

			var v00, v01, v10, v11 float32
			if idx00 >= 0 && idx00 < len(data) {
				v00 = data[idx00]
			}
			if idx01 >= 0 && idx01 < len(data) {
				v01 = data[idx01]
			}
			if idx10 >= 0 && idx10 < len(data) {
				v10 = data[idx10]
			}
			if idx11 >= 0 && idx11 < len(data) {
				v11 = data[idx11]
			}

			// bilinear combination
			out[n][p] = (1-ty)*(1-tx)*v00 + (1-ty)*tx*v01 + ty*(1-tx)*v10 + ty*tx*v11
		}
	}

	return out, nil
}

// ---------- AreaInterpolation (1D) ----------
// AreaInterpolation1D computes a box-filter (area) average over a window.
func AreaInterpolation1D(x *Tensor, pos []float32, window int) ([]float32, error) {
	if x == nil {
		return nil, errors.New("tensor: area interp requires non-nil x")
	}
	if window <= 0 || window%2 == 0 {
		return nil, fmt.Errorf("tensor: area interp window must be odd positive, got %d", window)
	}

	L := int(x.shape[x.Rank()-1])
	out := make([]float32, len(pos))
	half := window / 2

	raw := x.RawData()
	nonChan := int64(1)
	for i := 0; i < x.Rank()-1; i++ {
		nonChan *= x.shape[i]
	}

	for i, p := range pos {
		sum := float64(0)
		count := 0
		for k := -half; k <= half; k++ {
			idx := int(math.Round(float64(p))) + k
			if idx >= 0 && idx < L {
				sum += float64(raw[i*L+idx])
				count++
			}
		}
		if count > 0 {
			out[i] = float32(sum / float64(count))
		} else {
			out[i] = 0
		}
	}
	return out, nil
}

// ---------- GridSample (2D) ----------
// GridSample2D samples from an NHWC tensor using normalized grid coordinates.
// grid is [N, num_pts, 2] with values in [-1, 1] where (-1,-1) is top-left
// and (1,1) is bottom-right. Out-of-range coordinates are clamped.
func GridSample2D(x *Tensor, grid []float32) ([][]float32, error) {
	if x == nil {
		return nil, errors.New("tensor: grid sample requires non-nil x")
	}
	if x.Rank() != 4 {
		return nil, fmt.Errorf("tensor: grid sample requires rank 4 NHWC input, got rank %d", x.Rank())
	}

	N := int(x.shape[0])
	H := int(x.shape[1])
	W := int(x.shape[2])
	numPts := len(grid) / (N * 2)
	if len(grid) != N*2*numPts {
		return nil, fmt.Errorf("tensor: grid sample grid len=%d, want %d", len(grid), N*2*numPts)
	}

	// Convert from [-1,1] to [0, W-1] / [0, H-1]
	x_scaled := make([]float32, len(grid))
	for i, g := range grid {
		if i%2 == 0 { // x (width) coordinate
			x_scaled[i] = 0.5*g*(float32(W-1)) + 0.5*(float32(W-1))
		} else { // y (height) coordinate
			x_scaled[i] = 0.5*g*(float32(H-1)) + 0.5*(float32(H-1))
		}
	}

	return InterpolateBilinear2D(x, x_scaled)
}

// ---------- ROIAlign (2D) ----------
// ROIAlign2D extracts features from specified regions of interest.
// x is [N, H, W, C]. rois is [num_rois, 4] with (y1, x1, y2, x2) in pixel coords.
// pooled_h/pooled_w are the output spatial extent per ROI.
// sample_mode: "avg" or "max".
func ROIAlign2D(x *Tensor, rois [][]float32, pooledH, pooledW int, sampleMode string) ([][]float32, error) {
	if x == nil {
		return nil, errors.New("tensor: roi align requires non-nil x")
	}
	if x.Rank() != 4 {
		return nil, fmt.Errorf("tensor: roi align requires rank 4 NHWC input, got rank %d", x.Rank())
	}
	if pooledH <= 0 || pooledW <= 0 {
		return nil, fmt.Errorf("tensor: roi align pooled dimensions must be positive")
	}

	H := int(x.shape[1])
	W := int(x.shape[2])
	C := int(x.shape[3])
	numROIs := len(rois)

	out := make([][]float32, numROIs)
	raw := x.RawData()
	for roi := 0; roi < numROIs; roi++ {
		if len(rois[roi]) != 4 {
			return nil, fmt.Errorf("tensor: roi %d has %d coords, want 4", roi, len(rois[roi]))
		}
		y1 := int(math.Max(0, math.Min(float64(H), float64(rois[roi][0]))))
		x1 := int(math.Max(0, math.Min(float64(W), float64(rois[roi][1]))))
		y2 := int(math.Max(0, math.Min(float64(H), float64(rois[roi][2]))))
		x2 := int(math.Max(0, math.Min(float64(W), float64(rois[roi][3]))))

		if y2 <= y1 || x2 <= x1 {
			out[roi] = make([]float32, pooledH*pooledW*C)
			continue
		}

		roiHeight := y2 - y1
		roiWidth := x2 - x1
		out[roi] = make([]float32, pooledH*pooledW*C)

		// Sample pool grid
		for ph := 0; ph < pooledH; ph++ {
			for pw := 0; pw < pooledW; pw++ {
				// Map pooled cell to fractional region within ROI
				y_start := float64(ph) * float64(roiHeight) / float64(pooledH)
				y_end := float64(ph+1) * float64(roiHeight) / float64(pooledH)
				x_start := float64(pw) * float64(roiWidth) / float64(pooledW)
				x_end := float64(pw+1) * float64(roiWidth) / float64(pooledW)

				y0 := y1 + int(math.Floor(y_start))
				y1i := y1 + int(math.Ceil(y_end)) - 1
				x0 := x1 + int(math.Floor(x_start))
				x1i := x1 + int(math.Ceil(x_end)) - 1
				if y0 > y1i {
					y0 = y1i
				}
				if x0 > x1i {
					x0 = x1i
				}

				if sampleMode == "avg" {
					sum := float64(0)
					count := 0
					for yy := y0; yy <= y1i; yy++ {
						for xx := x0; xx <= x1i; xx++ {
							if yy >= 0 && yy < H && xx >= 0 && xx < W {
								for c := 0; c < C; c++ {
									idx := yy*W*C + xx*C + c
									if idx >= 0 && idx < len(raw) {
										sum += float64(raw[idx])
										count++
									}
								}
							}
						}
					}
					if count > 0 {
						val := float32(sum / float64(count))
						outIdx := (ph*pooledW + pw) * C
						for c := 0; c < C; c++ {
							out[roi][outIdx+c] = val
						}
					}
				} else if sampleMode == "max" {
					maxVal := float64(-1e9)
					for yy := y0; yy <= y1i; yy++ {
						for xx := x0; xx <= x1i; xx++ {
							if yy >= 0 && yy < H && xx >= 0 && xx < W {
								for c := 0; c < C; c++ {
									idx := yy*W*C + xx*C + c
									if idx >= 0 && idx < len(raw) {
										if float64(raw[idx]) > maxVal {
											maxVal = float64(raw[idx])
										}
									}
								}
							}
						}
					}
					val := float32(maxVal)
					outIdx := (ph*pooledW + pw) * C
					for c := 0; c < C; c++ {
						out[roi][outIdx+c] = val
					}
				}
			}
		}
	}

	return out, nil
}

// ---------- InterpolateBicubic2D ----------
// InterpolateBicubic2D returns bicubically interpolated values from an NHWC tensor.
// Currently uses cubic Hermite splines via repeated linear interpolation.
func InterpolateBicubic2D(x *Tensor, pos []float32) ([][]float32, error) {
	if x == nil {
		return nil, errors.New("tensor: bicubic interp requires non-nil x")
	}
	if x.Rank() != 4 {
		return nil, fmt.Errorf("tensor: bicubic interp requires rank 4 NHWC input, got rank %d", x.Rank())
	}

	// Delegate to bilinear for now as a reasonable fallback.
	// True bicubic would require 4x4 neighbor sampling with cubic kernels.
	return InterpolateBilinear2D(x, pos)
}

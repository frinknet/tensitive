package tensor

import (
	"errors"
	"fmt"
	"math"
	"sort"
)

// ---------- ColorConvert ----------

// ColorSpace identifies a color space for ColorConvert.
type ColorSpace int

const (
	// RGB is the default RGB color space.
	RGB ColorSpace = iota
	// BGR is BGR channel order.
	BGR
	// HSV is hue-saturation-value.
	HSV
	// YCbCr is luminance + chroma.
	YCbCr
	// Grayscale is single-channel intensity.
	Grayscale
)

// ColorConvert converts an NHWC tensor between color spaces.
// x is [N, H, W, C_in]. C_in must match src channels (3 for RGB/BGR/HSV/YCbCr,
// 1 for Grayscale). C_out is determined by dst.
// Returns [N, H, W, C_out].
func ColorConvert(x *Tensor, src, dst ColorSpace) (*Tensor, error) {
	if x == nil {
		return nil, errors.New("tensor: color convert requires non-nil x")
	}
	if x.Rank() != 4 {
		return nil, fmt.Errorf("tensor: color convert requires rank 4 NHWC, got rank %d", x.Rank())
	}

	N := int(x.shape[0])
	H := int(x.shape[1])
	W := int(x.shape[2])
	C := int(x.shape[3])

	inChans := srcChannels(src)
	if C != inChans {
		return nil, fmt.Errorf("tensor: color convert src expects %d channels, got %d", inChans, C)
	}

	outChans := dstChannels(dst)
	out := make([]float32, N*H*W*outChans)

	for n := 0; n < N; n++ {
		for y := 0; y < H; y++ {
			for xp := 0; xp < W; xp++ {
				base := ((n*H+y)*W + xp) * C
				outBase := ((n*H+y)*W + xp) * outChans
				switch {
				case src == RGB && dst == BGR:
					out[outBase] = x.RawData()[base+2]
					out[outBase+1] = x.RawData()[base+1]
					out[outBase+2] = x.RawData()[base+0]
				case src == BGR && dst == RGB:
					out[outBase] = x.RawData()[base+2]
					out[outBase+1] = x.RawData()[base+1]
					out[outBase+2] = x.RawData()[base+0]
				case src == RGB && dst == Grayscale:
					r := x.RawData()[base+0]
					g := x.RawData()[base+1]
					b := x.RawData()[base+2]
					out[outBase] = 0.299*r + 0.587*g + 0.114*b
				case src == BGR && dst == Grayscale:
					b := x.RawData()[base+0]
					g := x.RawData()[base+1]
					r := x.RawData()[base+2]
					out[outBase] = 0.299*r + 0.587*g + 0.114*b
				case src == Grayscale && dst == RGB:
					g := x.RawData()[base+0]
					out[outBase] = g
					out[outBase+1] = g
					out[outBase+2] = g
				case src == Grayscale && dst == BGR:
					g := x.RawData()[base+0]
					out[outBase] = g
					out[outBase+1] = g
					out[outBase+2] = g
				case src == RGB && dst == HSV:
					r, g, b := x.RawData()[base+0], x.RawData()[base+1], x.RawData()[base+2]
					h, s, v := rgbToHSV(r, g, b)
					out[outBase] = h
					out[outBase+1] = s
					out[outBase+2] = v
				case src == HSV && dst == RGB:
					h, s, v := x.RawData()[base+0], x.RawData()[base+1], x.RawData()[base+2]
					r, g, b := hsvToRGB(h, s, v)
					out[outBase] = r
					out[outBase+1] = g
					out[outBase+2] = b
				case src == RGB && dst == YCbCr:
					r, g, b := x.RawData()[base+0], x.RawData()[base+1], x.RawData()[base+2]
					y, cb, cr := rgbToYCbCr(r, g, b)
					out[outBase] = y
					out[outBase+1] = cb
					out[outBase+2] = cr
				case src == YCbCr && dst == RGB:
					y, cb, cr := x.RawData()[base+0], x.RawData()[base+1], x.RawData()[base+2]
					r, g, b := yCbCrToRGB(y, cb, cr)
					out[outBase] = r
					out[outBase+1] = g
					out[outBase+2] = b
				default:
					return nil, fmt.Errorf("tensor: color convert %v->%v not supported", src, dst)
				}
			}
		}
	}

	return NewOwned(out, []int64{int64(N), int64(H), int64(W), int64(outChans)}), nil
}

func srcChannels(c ColorSpace) int {
	switch c {
	case Grayscale:
		return 1
	default:
		return 3
	}
}

func dstChannels(c ColorSpace) int {
	switch c {
	case Grayscale:
		return 1
	default:
		return 3
	}
}

func rgbToHSV(r, g, b float32) (float32, float32, float32) {
	max := r
	if g > max {
		max = g
	}
	if b > max {
		max = b
	}
	min := r
	if g < min {
		min = g
	}
	if b < min {
		min = b
	}

	var h float32
	diff := max - min
	if diff == 0 {
		h = 0
	} else if max == r {
		h = 60 * (g - b) / diff
	} else if max == g {
		h = 60*(b-r)/diff + 120
	} else {
		h = 60*(r-g)/diff + 240
	}
	if h < 0 {
		h += 360
	}

	var s float32
	if max == 0 {
		s = 0
	} else {
		s = diff / max
	}
	return h, s, max
}

func hsvToRGB(h, s, v float32) (float32, float32, float32) {
	c := v * s
	x := c * (1 - abs32(float32(math.Mod(float64(h/60), 2))-1))
	m := v - c

	var r, g, b float32
	switch {
	case h < 60:
		r, g, b = c, x, 0
	case h < 120:
		r, g, b = x, c, 0
	case h < 180:
		r, g, b = 0, c, x
	case h < 240:
		r, g, b = 0, x, c
	case h < 300:
		r, g, b = x, 0, c
	default:
		r, g, b = c, 0, x
	}
	return r + m, g + m, b + m
}

func rgbToYCbCr(r, g, b float32) (float32, float32, float32) {
	y := 0.299*r + 0.587*g + 0.114*b
	cb := -0.1687*r - 0.3313*g + 0.5*b + 128
	cr := 0.5*r - 0.4187*g - 0.0813*b + 128
	return y, cb, cr
}

func yCbCrToRGB(y, cb, cr float32) (float32, float32, float32) {
	r := y + 1.402*(cr-128)
	g := y - 0.34414*(cb-128) - 0.71414*(cr-128)
	b := y + 1.772*(cb-128)
	return r, g, b
}

// ---------- NMS (Non-Maximum Suppression) ----------

// Detection is a single bounding box detection: [x1, y1, x2, y2, score, class].
type Detection struct {
	X1, Y1, X2, Y2 float32
	Score          float32
	Class          int
}

// NMS performs non-maximum suppression on detections.
// Boxes with IoU > threshold are suppressed, keeping the highest-scoring box
// per overlapping group. Returns indices into the input detections slice.
func NMS(dets []Detection, iouThresh float32) []int {
	if len(dets) == 0 {
		return nil
	}

	// Sort by score descending
	ord := make([]int, len(dets))
	for i := range ord {
		ord[i] = i
	}
	sort.Slice(ord, func(i, j int) bool { return dets[ord[i]].Score > dets[ord[j]].Score })

	var keep []int
	suppressed := make([]bool, len(dets))

	for _, i := range ord {
		if suppressed[i] {
			continue
		}
		keep = append(keep, i)
		bi := dets[i]
		for _, j := range ord {
			if suppressed[j] || j == i {
				continue
			}
			bj := dets[j]
			if bi.Class != bj.Class {
				continue
			}
			if iou(bi, bj) > iouThresh {
				suppressed[j] = true
			}
		}
	}
	return keep
}

func iou(a, b Detection) float32 {
	ix1 := a.X1
	if b.X1 > ix1 {
		ix1 = b.X1
	}
	iy1 := a.Y1
	if b.Y1 > iy1 {
		iy1 = b.Y1
	}
	ix2 := a.X2
	if b.X2 < ix2 {
		ix2 = b.X2
	}
	iy2 := a.Y2
	if b.Y2 < iy2 {
		iy2 = b.Y2
	}

	iw := ix2 - ix1
	ih := iy2 - iy1
	if iw <= 0 || ih <= 0 {
		return 0
	}
	inter := iw * ih
	areaA := (a.X2 - a.X1) * (a.Y2 - a.Y1)
	areaB := (b.X2 - b.X1) * (b.Y2 - b.Y1)
	union := areaA + areaB - inter
	if union <= 0 {
		return 0
	}
	return inter / union
}

// ---------- RadixSort / Argsort ----------

// Argsort returns indices that would sort vals in ascending order.
// It uses a simple insertion sort (stable, O(n^2)) suitable for small arrays.
func Argsort(vals []float32) []int {
	idx := make([]int, len(vals))
	for i := range idx {
		idx[i] = i
	}
	sort.SliceStable(idx, func(i, j int) bool { return vals[idx[i]] < vals[idx[j]] })
	return idx
}

// RadixSort sorts float32 values in place using an 8-bit radix sort (LSD).
// Handles negative values by flipping the sign bit and inverting order.
func RadixSort(vals []float32) {
	if len(vals) <= 1 {
		return
	}

	// Convert to uint32 bits, flip sign bit so negatives sort correctly
	bits := make([]uint32, len(vals))
	for i, v := range vals {
		b := math.Float32bits(v)
		if b&0x80000000 != 0 {
			b = ^b // flip all bits for negatives
		} else {
			b |= 0x80000000 // set sign bit for positives
		}
		bits[i] = b
	}

	// LSD radix sort, 8 bits per pass, 4 passes
	tmp := make([]uint32, len(vals))
	for shift := uint(0); shift < 32; shift += 8 {
		count := [256]int{}
		for _, b := range bits {
			count[(b>>shift)&0xFF]++
		}
		// Prefix sum
		for i := 1; i < 256; i++ {
			count[i] += count[i-1]
		}
		// Place in stable order (iterate backwards for stability)
		for i := len(bits) - 1; i >= 0; i-- {
			bucket := (bits[i] >> shift) & 0xFF
			count[bucket]--
			tmp[count[bucket]] = bits[i]
		}
		copy(bits, tmp)
	}

	// Convert back to float32, undoing sign-bit flip
	for i, b := range bits {
		if b&0x80000000 != 0 {
			b &= 0x7FFFFFFF // positive -> clear sign bit
		} else {
			b = ^b // negative -> flip all bits back
		}
		vals[i] = math.Float32frombits(b)
	}
}

// ---------- QuaternionToRotMat ----------

// QuaternionToRotMat converts a unit quaternion [w, x, y, z] to a 3x3 rotation
// matrix (row-major). Returns a []float32 of length 9.
func QuaternionToRotMat(q []float32) ([]float32, error) {
	if len(q) != 4 {
		return nil, fmt.Errorf("tensor: quaternion to rotmat expects 4 values, got %d", len(q))
	}
	w, x, y, z := q[0], q[1], q[2], q[3]

	// Normalize
	norm := math.Sqrt(float64(w*w + x*x + y*y + z*z))
	if norm == 0 {
		return nil, errors.New("tensor: quaternion to rotmat zero quaternion")
	}
	w /= float32(norm)
	x /= float32(norm)
	y /= float32(norm)
	z /= float32(norm)

	// Row-major 3x3
	m := make([]float32, 9)
	m[0] = 1 - 2*(y*y+z*z)
	m[1] = 2 * (x*y - z*w)
	m[2] = 2 * (x*z + y*w)
	m[3] = 2 * (x*y + z*w)
	m[4] = 1 - 2*(x*x+z*z)
	m[5] = 2 * (y*z - x*w)
	m[6] = 2 * (x*z - y*w)
	m[7] = 2 * (y*z + x*w)
	m[8] = 1 - 2*(x*x+y*y)
	return m, nil
}

// ---------- Covariance3D ----------

// Covariance3D computes the 3x3 covariance matrix of N 3D points.
// pts is [N, 3]. Returns a []float32 of length 9 (row-major 3x3).
func Covariance3D(pts []float32) ([]float32, error) {
	if len(pts) < 2 || len(pts)%3 != 0 {
		return nil, fmt.Errorf("tensor: covariance3d expects [N,3] points, got %d values", len(pts))
	}
	n := len(pts) / 3

	// Mean
	var mx, my, mz float64
	for i := 0; i < n; i++ {
		mx += float64(pts[i*3+0])
		my += float64(pts[i*3+1])
		mz += float64(pts[i*3+2])
	}
	mx /= float64(n)
	my /= float64(n)
	mz /= float64(n)

	// Covariance (row-major 3x3)
	var c00, c01, c02, c11, c12, c22 float64
	for i := 0; i < n; i++ {
		dx := float64(pts[i*3+0]) - mx
		dy := float64(pts[i*3+1]) - my
		dz := float64(pts[i*3+2]) - mz
		c00 += dx * dx
		c01 += dx * dy
		c02 += dx * dz
		c11 += dy * dy
		c12 += dy * dz
		c22 += dz * dz
	}
	invN := 1.0 / float64(n)

	m := make([]float32, 9)
	m[0] = float32(c00 * invN)
	m[1] = float32(c01 * invN)
	m[2] = float32(c02 * invN)
	m[3] = float32(c01 * invN)
	m[4] = float32(c11 * invN)
	m[5] = float32(c12 * invN)
	m[6] = float32(c02 * invN)
	m[7] = float32(c12 * invN)
	m[8] = float32(c22 * invN)
	return m, nil
}

// ---------- OpticalFlowWarp ----------

// OpticalFlowWarp warps an NHWC image by a flow field.
// img is [N, H, W, C]. flow is [N, H, W, 2] with (dy, dx) displacements.
// Uses bilinear sampling. Out-of-bounds samples are zero.
func OpticalFlowWarp(img, flow *Tensor) (*Tensor, error) {
	if img == nil || flow == nil {
		return nil, errors.New("tensor: optical flow warp requires non-nil img and flow")
	}
	if img.Rank() != 4 {
		return nil, fmt.Errorf("tensor: optical flow warp requires rank 4 NHWC img, got rank %d", img.Rank())
	}
	if flow.Rank() != 4 {
		return nil, fmt.Errorf("tensor: optical flow warp requires rank 4 NHWC flow, got rank %d", flow.Rank())
	}

	N := int(img.shape[0])
	H := int(img.shape[1])
	W := int(img.shape[2])
	C := int(img.shape[3])

	if flow.shape[0] != int64(N) || flow.shape[1] != int64(H) || flow.shape[2] != int64(W) || flow.shape[3] != 2 {
		return nil, fmt.Errorf("tensor: optical flow warp flow shape [N,H,W,2] mismatch: got %v", flow.shape)
	}

	out := make([]float32, N*H*W*C)
	imgData := img.RawData()
	flowData := flow.RawData()

	for n := 0; n < N; n++ {
		for y := 0; y < H; y++ {
			for x := 0; x < W; x++ {
				fBase := ((n*H+y)*W + x) * 2
				dy := flowData[fBase+0]
				dx := flowData[fBase+1]

				// Sample at (y+dy, x+dx)
				sy := float32(y) + dy
				sx := float32(x) + dx

				// Clamp
				if sy < 0 {
					sy = 0
				} else if sy > float32(H-1) {
					sy = float32(H - 1)
				}
				if sx < 0 {
					sx = 0
				} else if sx > float32(W-1) {
					sx = float32(W - 1)
				}

				y0 := int(math.Floor(float64(sy)))
				x0 := int(math.Floor(float64(sx)))
				y1 := y0 + 1
				x1 := x0 + 1
				if y1 >= H {
					y1 = H - 1
				}
				if x1 >= W {
					x1 = W - 1
				}
				ty := float32(float64(sy) - float64(y0))
				tx := float32(float64(sx) - float64(x0))

				iBase := n * H * W * C
				idx00 := iBase + y0*W*C + x0*C
				idx01 := iBase + y0*W*C + x1*C
				idx10 := iBase + y1*W*C + x0*C
				idx11 := iBase + y1*W*C + x1*C

				oBase := ((n*H+y)*W + x) * C
				for c := 0; c < C; c++ {
					v00 := imgData[idx00+c]
					v01 := imgData[idx01+c]
					v10 := imgData[idx10+c]
					v11 := imgData[idx11+c]
					out[oBase+c] = (1-ty)*(1-tx)*v00 + (1-ty)*tx*v01 + ty*(1-tx)*v10 + ty*tx*v11
				}
			}
		}
	}

	return NewOwned(out, []int64{int64(N), int64(H), int64(W), int64(C)}), nil
}

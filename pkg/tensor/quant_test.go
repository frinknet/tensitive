package tensor

import (
	"math"
	"testing"
)

func approxEqual(a, b float32, tol float64) bool {
	return math.Abs(float64(a-b)) <= tol
}

func TestQuantizeSymmetricRoundTrip(t *testing.T) {
	data := []float32{-3, -1.5, 0, 1.5, 3, 7, -7, 100}
	q, scale, err := QuantizeSymmetric(data)
	if err != nil {
		t.Fatalf("QuantizeSymmetric: %v", err)
	}
	if len(q) != len(data) {
		t.Fatalf("len(q)=%d, want %d", len(q), len(data))
	}

	out := DequantizeSymmetric(q, scale)
	for i, v := range data {
		// symmetric int8 error bounded by half a quantum (scale/2)
		if !approxEqual(out[i], v, float64(scale/2+1e-4)) {
			t.Fatalf("out[%d]=%v, want %v (scale=%v)", i, out[i], v, scale)
		}
	}
}

func TestQuantizeSymmetricBounds(t *testing.T) {
	// large value must clamp to +/-127, not overflow
	data := []float32{1e6, -1e6}
	q, scale, err := QuantizeSymmetric(data)
	if err != nil {
		t.Fatalf("QuantizeSymmetric: %v", err)
	}
	if q[0] != 127 || q[1] != -127 {
		t.Fatalf("q=%v, want [127 -127]", q)
	}
	out := DequantizeSymmetric(q, scale)
	if !approxEqual(out[0], scale*127, 1e-6) {
		t.Fatalf("out[0]=%v, want %v", out[0], scale*127)
	}
}

func TestQuantizeSymmetricZeros(t *testing.T) {
	q, scale, err := QuantizeSymmetric(nil)
	if err != nil {
		t.Fatalf("QuantizeSymmetric: %v", err)
	}
	if q != nil || scale != 1 {
		t.Fatalf("q=%v scale=%v, want nil 1", q, scale)
	}

	q, scale, err = QuantizeSymmetric([]float32{0, 0, 0})
	if err != nil {
		t.Fatalf("QuantizeSymmetric: %v", err)
	}
	for i, v := range q {
		if v != 0 {
			t.Fatalf("q[%d]=%d, want 0", i, v)
		}
	}
	if scale != 1 {
		t.Fatalf("scale=%v, want 1", scale)
	}
	out := DequantizeSymmetric(q, scale)
	for i, v := range out {
		if v != 0 {
			t.Fatalf("out[%d]=%v, want 0", i, v)
		}
	}
}

func TestQuantizeAffineRoundTrip(t *testing.T) {
	// data fits comfortably in int8 affine range (min maps to -128, max to 127)
	data := []float32{0, 1, 2, 3, 4, 5}
	q, scale, zp, err := QuantizeAffine(data)
	if err != nil {
		t.Fatalf("QuantizeAffine: %v", err)
	}
	if len(q) != len(data) {
		t.Fatalf("len(q)=%d, want %d", len(q), len(data))
	}

	out := DequantizeAffine(q, scale, zp)
	for i, v := range data {
		// affine int8 error bounded by half a quantum (scale/2)
		if !approxEqual(out[i], v, float64(scale/2+1e-4)) {
			t.Fatalf("out[%d]=%v, want %v (scale=%v zp=%d)", i, out[i], v, scale, zp)
		}
	}
}

func TestQuantizeAffineConstant(t *testing.T) {
	data := []float32{5, 5, 5}
	q, scale, zp, err := QuantizeAffine(data)
	if err != nil {
		t.Fatalf("QuantizeAffine: %v", err)
	}
	if scale != 1 {
		t.Fatalf("scale=%v, want 1", scale)
	}
	// all values map to the same quantized level
	for i, v := range q {
		if v != q[0] {
			t.Fatalf("q[%d]=%d, want %d", i, v, q[0])
		}
	}
	out := DequantizeAffine(q, scale, zp)
	for i, v := range out {
		if !approxEqual(v, 5, 1e-4) {
			t.Fatalf("out[%d]=%v, want 5", i, v)
		}
	}
}

func TestRequantize(t *testing.T) {
	q := []int8{10, -20, 100, -127}
	fromScale := float32(0.1)
	toScale := float32(0.05)
	out := Requantize(q, fromScale, toScale)

	// factor 2: [20, -40, 200->127 clamp, -254->-128 clamp]
	exp := []int8{20, -40, 127, -128}
	for i, v := range exp {
		if out[i] != v {
			t.Fatalf("out[%d]=%d, want %d", i, out[i], v)
		}
	}

	// toScale larger than fromScale shrinks magnitude
	out2 := Requantize(q, fromScale, float32(0.2)) // factor 0.5
	for i, v := range q {
		if abs32(float32(out2[i])) > abs32(float32(v)) {
			t.Fatalf("requantize to larger scale should not grow magnitude: %d -> %d", v, out2[i])
		}
	}
}

func TestQuantizeSymmetricINT4RoundTrip(t *testing.T) {
	data := []float32{-3, -1.5, 0, 1.5, 3, 7, -7, 5.25, -2.25, 0.1, -0.1, 4, -4}
	blocks, scales, err := QuantizeSymmetricINT4(data, Q4BlockSize)
	if err != nil {
		t.Fatalf("QuantizeSymmetricINT4: %v", err)
	}
	nBlocks := (len(data) + Q4BlockSize - 1) / Q4BlockSize
	if len(blocks) != nBlocks*Q4BlockSize/2 {
		t.Fatalf("len(blocks)=%d, want %d", len(blocks), nBlocks*Q4BlockSize/2)
	}
	if len(scales) != nBlocks {
		t.Fatalf("len(scales)=%d, want %d", len(scales), nBlocks)
	}

	out, err := DequantizeINT4(blocks, scales, Q4BlockSize)
	if err != nil {
		t.Fatalf("DequantizeINT4: %v", err)
	}
	if len(out) != nBlocks*Q4BlockSize {
		t.Fatalf("len(out)=%d, want %d", len(out), nBlocks*Q4BlockSize)
	}

	// each block's error bounded by half a quantum (scale/2)
	for nb := 0; nb < nBlocks; nb++ {
		scale := decodeFloat16(scales[nb])
		for i := 0; i < Q4BlockSize; i++ {
			idx := nb*Q4BlockSize + i
			if idx >= len(data) {
				// padded tail decodes to 0
				if out[idx] != 0 {
					t.Fatalf("tail out[%d]=%v, want 0", idx, out[idx])
				}
				continue
			}
			if !approxEqual(out[idx], data[idx], float64(scale/2+1e-4)) {
				t.Fatalf("block %d out[%d]=%v, want %v (scale=%v)", nb, idx, out[idx], data[idx], scale)
			}
		}
	}
}

func TestQuantizeSymmetricINT4Tail(t *testing.T) {
	// data length not a multiple of blockSize
	data := []float32{1, 2, 3}
	blocks, scales, err := QuantizeSymmetricINT4(data, Q4BlockSize)
	if err != nil {
		t.Fatalf("QuantizeSymmetricINT4: %v", err)
	}
	out, err := DequantizeINT4(blocks, scales, Q4BlockSize)
	if err != nil {
		t.Fatalf("DequantizeINT4: %v", err)
	}
	if len(out) != Q4BlockSize {
		t.Fatalf("len(out)=%d, want %d", len(out), Q4BlockSize)
	}
	scale := decodeFloat16(scales[0])
	for i := 0; i < len(data); i++ {
		if !approxEqual(out[i], data[i], float64(scale/2+1e-4)) {
			t.Fatalf("out[%d]=%v, want %v", i, out[i], data[i])
		}
	}
	for i := len(data); i < Q4BlockSize; i++ {
		if out[i] != 0 {
			t.Fatalf("tail out[%d]=%v, want 0", i, out[i])
		}
	}
}

func TestQuantizeSymmetricINT4Zeros(t *testing.T) {
	data := []float32{0, 0, 0, 0}
	blocks, scales, err := QuantizeSymmetricINT4(data, Q4BlockSize)
	if err != nil {
		t.Fatalf("QuantizeSymmetricINT4: %v", err)
	}
	for _, b := range blocks {
		if b != 0 {
			t.Fatal("expected zero blocks for zero input")
		}
	}
	for _, s := range scales {
		if decodeFloat16(s) != 1 {
			t.Fatal("expected scale 1 for zero input")
		}
	}
	out, err := DequantizeINT4(blocks, scales, Q4BlockSize)
	if err != nil {
		t.Fatalf("DequantizeINT4: %v", err)
	}
	for _, v := range out {
		if v != 0 {
			t.Fatalf("out=%v, want all zeros", out)
		}
	}
}

func TestQuantizeSymmetricINT4Bounds(t *testing.T) {
	// extreme values clamp to the int4 range [-8, 7] (1000 fits in float16 scale)
	data := []float32{1000, -1000, 0}
	blocks, scales, err := QuantizeSymmetricINT4(data, Q4BlockSize)
	if err != nil {
		t.Fatalf("QuantizeSymmetricINT4: %v", err)
	}
	out, err := DequantizeINT4(blocks, scales, Q4BlockSize)
	if err != nil {
		t.Fatalf("DequantizeINT4: %v", err)
	}
	scale := decodeFloat16(scales[0])
	lo, hi := scale*-8, scale*7 // int4 dequantized range [-8*scale, 7*scale]
	for i, v := range data {
		// round-trip within half a quantum
		if !approxEqual(out[i], v, float64(scale/2+1e-4)) {
			t.Fatalf("out[%d]=%v, want %v (scale=%v)", i, out[i], v, scale)
		}
		// clamped to the int4 range
		if out[i] < lo-1e-4 || out[i] > hi+1e-4 {
			t.Fatalf("out[%d]=%v, outside [%v, %v]", i, out[i], lo, hi)
		}
	}
	// padded tail decodes to 0
	for i := len(data); i < Q4BlockSize; i++ {
		if out[i] != 0 {
			t.Fatalf("tail out[%d]=%v, want 0", i, out[i])
		}
	}
}

func TestQuantizeSymmetricINT4Errors(t *testing.T) {
	_, _, err := QuantizeSymmetricINT4([]float32{1}, 0)
	if err == nil {
		t.Fatal("expected error for blockSize 0")
	}
	_, _, err = QuantizeSymmetricINT4([]float32{1}, 3)
	if err == nil {
		t.Fatal("expected error for odd blockSize")
	}
	_, _, err = QuantizeSymmetricINT4([]float32{1}, -5)
	if err == nil {
		t.Fatal("expected error for negative blockSize")
	}

	blocks := make([]byte, Q4BlockSize/2) // one block's worth of bytes
	_, err = DequantizeINT4(blocks, []uint16{}, Q4BlockSize)
	if err == nil {
		t.Fatal("expected error for missing scales")
	}
}

func TestFloat16KnownValues(t *testing.T) {
	cases := []struct {
		in   float32
		want uint16
	}{
		{0, 0x0000},
		{1, 0x3C00},
		{-1, 0xBC00},
		{2, 0x4000},
		{-2, 0xC000},
		{0.5, 0x3800},
		{3.5, 0x4300},
	}
	for _, c := range cases {
		got := encodeFloat16(c.in)
		if got != c.want {
			t.Fatalf("encodeFloat16(%v)=0x%04X, want 0x%04X", c.in, got, c.want)
		}
		back := decodeFloat16(got)
		if !approxEqual(back, c.in, 1e-4) {
			t.Fatalf("decodeFloat16(0x%04X)=%v, want %v", got, back, c.in)
		}
	}

	// infinity and NaN stay non-finite
	inf := encodeFloat16(float32(math.Inf(1)))
	if decodeFloat16(inf) != float32(math.Inf(1)) {
		t.Fatalf("inf round trip failed: 0x%04X", inf)
	}
	nan := encodeFloat16(float32(math.NaN()))
	if !math.IsNaN(float64(decodeFloat16(nan))) {
		t.Fatalf("nan round trip failed: 0x%04X", nan)
	}
}

func TestFloat16SliceAPI(t *testing.T) {
	data := []float32{0, 1, -2, 3.5}
	enc := EncodeFP16(data)
	want := []uint16{0x0000, 0x3C00, 0xC000, 0x4300}
	for i, v := range want {
		if enc[i] != v {
			t.Fatalf("EncodeFP16[%d]=0x%04X, want 0x%04X", i, enc[i], v)
		}
	}
	dec := DecodeFP16(enc)
	for i, v := range data {
		if !approxEqual(dec[i], v, 1e-4) {
			t.Fatalf("DecodeFP16[%d]=%v, want %v", i, dec[i], v)
		}
	}
}

func TestBF16RoundTrip(t *testing.T) {
	data := []float32{0, 1, -1, 2, 3.5, -100.25, float32(math.Inf(1))}
	enc := EncodeBF16(data)
	// 1.0 -> 0x3F80, 2.0 -> 0x4000, -1.0 -> 0xBF80
	if enc[1] != 0x3F80 || enc[2] != 0xBF80 || enc[3] != 0x4000 {
		t.Fatalf("EncodeBF16=%v, want [.. 0x3F80 0xBF80 0x4000 ..]", enc)
	}
	dec := DecodeBF16(enc)
	for i, v := range data {
		if math.IsNaN(float64(v)) {
			if !math.IsNaN(float64(dec[i])) {
				t.Fatalf("DecodeBF16[%d] not NaN", i)
			}
			continue
		}
		if math.IsInf(float64(v), 0) {
			if dec[i] != v {
				t.Fatalf("DecodeBF16[%d]=%v, want Inf", i, dec[i])
			}
			continue
		}
		if !approxEqual(dec[i], v, 1.0) {
			t.Fatalf("DecodeBF16[%d]=%v, want %v", i, dec[i], v)
		}
	}
}

type fp8Case struct {
	enc func([]float32) []byte
	dec func([]byte) []float32
	cfg fp8Config
}

func TestFP8RoundTrip(t *testing.T) {
	data := []float32{0, 1, -1, 2, 4, 6, 8, 12, 24, -3.5, 0.125}

	cases := map[string]fp8Case{
		"E4M3": {enc: EncodeFP8E4M3, dec: DecodeFP8E4M3, cfg: fp8E4M3},
		"E5M2": {enc: EncodeFP8E5M2, dec: DecodeFP8E5M2, cfg: fp8E5M2},
	}
	for name, c := range cases {
		encB := c.enc(data)
		decB := c.dec(encB)
		tol := float64(0.75)
		if c.cfg == fp8E4M3 {
			tol = 1.0 // E4M3 has larger quant steps at high range
		}
		for i, v := range data {
			if !approxEqual(decB[i], v, tol) {
				t.Fatalf("%s: out[%d]=%v, want %v", name, i, decB[i], v)
			}
		}
	}

	// known encodings
	if EncodeFP8E4M3([]float32{1.0})[0] != 0x38 {
		t.Fatalf("E4M3(1.0)=0x%02X, want 0x38", EncodeFP8E4M3([]float32{1.0})[0])
	}
	if EncodeFP8E5M2([]float32{1.0})[0] != 0x3C {
		t.Fatalf("E5M2(1.0)=0x%02X, want 0x3C", EncodeFP8E5M2([]float32{1.0})[0])
	}

	// infinity round trip
	infE4 := EncodeFP8E4M3([]float32{float32(math.Inf(1))})[0]
	if !math.IsInf(float64(DecodeFP8E4M3([]byte{infE4})[0]), 1) {
		t.Fatalf("E4M3 inf round trip failed: 0x%02X", infE4)
	}
	nanE5 := EncodeFP8E5M2([]float32{float32(math.NaN())})[0]
	if !math.IsNaN(float64(DecodeFP8E5M2([]byte{nanE5})[0])) {
		t.Fatalf("E5M2 nan round trip failed: 0x%02X", nanE5)
	}
}

func TestIsFiniteScale(t *testing.T) {
	if err := IsFiniteScale(1.0); err != nil {
		t.Fatalf("IsFiniteScale(1.0): %v", err)
	}
	if err := IsFiniteScale(float32(math.NaN())); err == nil {
		t.Fatal("expected error for NaN scale")
	}
	if err := IsFiniteScale(float32(math.Inf(1))); err == nil {
		t.Fatal("expected error for Inf scale")
	}
	if err := IsFiniteScale(0); err == nil {
		t.Fatal("expected error for zero scale")
	}
	if err := IsFiniteScale(-1); err == nil {
		t.Fatal("expected error for negative scale")
	}
}

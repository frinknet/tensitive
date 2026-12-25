package tensor

import (
	"errors"
	"fmt"
	"math"
)

const (
	// Q4BlockSize is the number of elements per INT4 block. Two 4-bit values
	// are packed per byte, so a block occupies blockSize/2 bytes plus one
	// FP16 scale per block.
	Q4BlockSize = 32

	// q4SymMax is the largest positive value of the symmetric INT4 range [-8, 7].
	q4SymMax = 7
)

// abs32 returns the absolute value of f.
func abs32(f float32) float32 {
	if f < 0 {
		return -f
	}
	return f
}

// QuantizeSymmetric symmetrically quantizes data to int8:
//
//	scale = maxAbs / 127; q = clamp(round(x / scale), -127, 127)
//
// An all-zero input yields q = zeros and scale = 1. len(q) == len(data).
func QuantizeSymmetric(data []float32) (q []int8, scale float32, err error) {
	if len(data) == 0 {
		return nil, 1, nil
	}

	var maxAbs float32
	for _, v := range data {
		if a := abs32(v); a > maxAbs {
			maxAbs = a
		}
	}

	if maxAbs > 0 {
		scale = maxAbs / 127
	} else {
		scale = 1
	}

	q = make([]int8, len(data))
	invScale := 1 / scale
	for i, v := range data {
		qv := int8(math.Round(float64(v * invScale)))
		if qv < -127 {
			qv = -127
		} else if qv > 127 {
			qv = 127
		}
		q[i] = qv
	}
	return q, scale, nil
}

// DequantizeSymmetric dequantizes int8 data produced by QuantizeSymmetric:
//
//	x = q * scale
func DequantizeSymmetric(q []int8, scale float32) []float32 {
	out := make([]float32, len(q))
	for i, v := range q {
		out[i] = float32(v) * scale
	}
	return out
}

// QuantizeAffine affinely quantizes data to int8 over the range [-128, 127]:
//
//	scale = (max - min) / 255
//	zeroPoint = clamp(round(min / scale), -128, 127)
//	q = clamp(round(x / scale) - zeroPoint, -128, 127)
//
// A constant input yields scale = 1, zeroPoint = 0, q = zeros.
func QuantizeAffine(data []float32) (q []int8, scale float32, zeroPoint int32, err error) {
	if len(data) == 0 {
		return nil, 1, 0, nil
	}

	minV, maxV := data[0], data[0]
	for _, v := range data {
		if v < minV {
			minV = v
		}
		if v > maxV {
			maxV = v
		}
	}

	if maxV > minV {
		scale = (maxV - minV) / 255
	} else {
		scale = 1
	}

	if scale > 0 {
		// zero point such that minV maps to qmin (-128)
		zp := float64(-128) - math.Round(float64(minV)/float64(scale))
		if zp < -128 {
			zp = -128
		} else if zp > 127 {
			zp = 127
		}
		zeroPoint = int32(zp)
	} else {
		zeroPoint = -128
	}

	q = make([]int8, len(data))
	invScale := 1 / scale
	for i, v := range data {
		qv := int32(math.Round(float64(v*invScale))) + zeroPoint
		if qv < -128 {
			qv = -128
		} else if qv > 127 {
			qv = 127
		}
		q[i] = int8(qv)
	}
	return q, scale, zeroPoint, nil
}

// DequantizeAffine dequantizes int8 data produced by QuantizeAffine:
//
//	x = scale * (q - zeroPoint)
func DequantizeAffine(q []int8, scale float32, zeroPoint int32) []float32 {
	out := make([]float32, len(q))
	for i, v := range q {
		out[i] = scale * (float32(v) - float32(zeroPoint))
	}
	return out
}

// Requantize re-scales int8 data from fromScale to toScale:
//
//	x = q * fromScale; newQ = clamp(round(x / toScale), -128, 127)
func Requantize(q []int8, fromScale, toScale float32) []int8 {
	out := make([]int8, len(q))
	for i, v := range q {
		x := float32(v) * fromScale
		qv := int32(math.Round(float64(x / toScale)))
		if qv < -128 {
			qv = -128
		} else if qv > 127 {
			qv = 127
		}
		out[i] = int8(qv)
	}
	return out
}

// QuantizeSymmetricINT4 block-packs data into symmetric INT4 nibbles with one
// FP16 scale per block (Q4_0 layout). blockSize must be a positive even number;
// 32 is canonical (see Q4BlockSize). The output is padded to a whole number of
// blocks, so len(blocks)*2 == nBlocks*blockSize and len(scales) == nBlocks.
func QuantizeSymmetricINT4(data []float32, blockSize int) (blocks []byte, scales []uint16, err error) {
	if blockSize <= 0 || blockSize%2 != 0 {
		return nil, nil, fmt.Errorf("tensor: int4 blockSize must be a positive even number, got %d", blockSize)
	}

	nBlocks := (len(data) + blockSize - 1) / blockSize
	blocks = make([]byte, nBlocks*blockSize/2)
	scales = make([]uint16, nBlocks)

	for nb := 0; nb < nBlocks; nb++ {
		start := nb * blockSize
		end := start + blockSize
		if end > len(data) {
			end = len(data)
		}

		var maxAbs float32
		for _, v := range data[start:end] {
			if a := abs32(v); a > maxAbs {
				maxAbs = a
			}
		}

		var scale float32
		if maxAbs > 0 {
			scale = maxAbs / q4SymMax
		} else {
			scale = 1
		}
		scales[nb] = encodeFloat16(scale)

		invScale := 1 / scale
		bidx := nb * blockSize / 2
		for i := 0; i < blockSize; i += 2 {
			idx := start + i
			var lo, hi int8
			if idx < len(data) {
				lo = clampInt8(int(math.Round(float64(data[idx]*invScale))), -8, 7)
			}
			if idx+1 < len(data) {
				hi = clampInt8(int(math.Round(float64(data[idx+1]*invScale))), -8, 7)
			}
			blocks[bidx+i/2] = byte(uint8(lo&0x0F) | (uint8(hi&0x0F) << 4))
		}
	}
	return blocks, scales, nil
}

// DequantizeINT4 dequantizes blocks/scales produced by QuantizeSymmetricINT4
// into a []float32 of length nBlocks*blockSize (padded tail blocks decode to 0).
func DequantizeINT4(blocks []byte, scales []uint16, blockSize int) ([]float32, error) {
	if blockSize <= 0 || blockSize%2 != 0 {
		return nil, fmt.Errorf("tensor: int4 blockSize must be a positive even number, got %d", blockSize)
	}

	nBlocks := len(blocks) / (blockSize / 2)
	if len(scales) < nBlocks {
		return nil, fmt.Errorf("tensor: int4 has %d blocks but only %d scales", nBlocks, len(scales))
	}

	out := make([]float32, nBlocks*blockSize)
	for nb := 0; nb < nBlocks; nb++ {
		scale := decodeFloat16(scales[nb])
		bidx := nb * blockSize / 2
		base := nb * blockSize
		for i := 0; i < blockSize; i += 2 {
			b := blocks[bidx+i/2]
			lo := int8(b & 0x0F)
			hi := int8(b >> 4)
			if lo >= 8 {
				lo -= 16
			}
			if hi >= 8 {
				hi -= 16
			}
			out[base+i] = float32(lo) * scale
			if base+i+1 < len(out) {
				out[base+i+1] = float32(hi) * scale
			}
		}
	}
	return out, nil
}

// clampInt8 clamps v to [lo, hi] and returns it as int8.
func clampInt8(v, lo, hi int) int8 {
	if v < lo {
		v = lo
	} else if v > hi {
		v = hi
	}
	return int8(v)
}

// ---------- float16 (IEEE binary16) ----------

// encodeFloat16 converts f to IEEE binary16 bits (round half up on the mantissa).
func encodeFloat16(f float32) uint16 {
	bits := math.Float32bits(f)
	sign := uint16(bits>>31) & 1
	exp := int(bits>>23) & 0xFF
	mant := bits & 0x7FFFFF

	out := sign << 15

	switch {
	case exp == 0:
		// zero or denormal
		out |= uint16(mant >> 13)
	case exp == 0xFF:
		// infinity or NaN
		out |= 0x7C00
		if mant != 0 {
			out |= 0x0200 | uint16(mant>>13) // quiet NaN with payload
		}
	default:
		e := exp - 127 + 15 // bias conversion
		if e >= 31 {
			out |= 0x7C00 // infinity
		} else if e <= 0 {
			// denormal (best effort)
			out |= uint16((mant | 0x800000) >> uint(14-e))
		} else {
			out |= uint16(e) << 10
			out |= uint16((mant + 0x1000) >> 13) // round half up, drop 13 bits
		}
	}
	return out
}

// decodeFloat16 converts IEEE binary16 bits back to float32.
func decodeFloat16(b uint16) float32 {
	sign := uint32(b>>15) & 1
	exp := int(b>>10) & 0x1F
	mant := int(b & 0x3FF)

	var bits uint32 = sign << 31
	switch {
	case exp == 0:
		if mant == 0 {
			// +/- zero
		} else {
			// denormal (best effort)
			bits |= uint32(mant) << 13
			bits |= 0x00800000 // exponent 1 -> value = mant * 2^-149 (approx)
		}
	case exp == 0x1F:
		if mant == 0 {
			bits |= 0x7F800000 // infinity
		} else {
			bits |= 0x7F800000 | uint32(mant<<13) // NaN
		}
	default:
		bits |= uint32(exp+127-15) << 23
		bits |= uint32(mant) << 13
	}
	return math.Float32frombits(bits)
}

// ---------- bfloat16 ----------

// EncodeBF16 converts float32 values to bfloat16 bit patterns (top 16 bits).
func EncodeBF16(data []float32) []uint16 {
	out := make([]uint16, len(data))
	for i, v := range data {
		out[i] = uint16(math.Float32bits(v) >> 16)
	}
	return out
}

// DecodeBF16 converts bfloat16 bit patterns back to float32.
func DecodeBF16(b []uint16) []float32 {
	out := make([]float32, len(b))
	for i, v := range b {
		out[i] = math.Float32frombits(uint32(v) << 16)
	}
	return out
}

// ---------- float16 (IEEE binary16) slice API ----------

// EncodeFP16 converts float32 values to IEEE binary16 bit patterns.
func EncodeFP16(data []float32) []uint16 {
	out := make([]uint16, len(data))
	for i, v := range data {
		out[i] = encodeFloat16(v)
	}
	return out
}

// DecodeFP16 converts IEEE binary16 bit patterns back to float32.
func DecodeFP16(b []uint16) []float32 {
	out := make([]float32, len(b))
	for i, v := range b {
		out[i] = decodeFloat16(v)
	}
	return out
}

// ---------- float8 ----------

// fp8Config describes an FP8 format: exponent bits, mantissa bits, bias.
type fp8Config struct {
	expBits  int
	mantBits int
	bias     int
}

var (
	fp8E4M3 = fp8Config{expBits: 4, mantBits: 3, bias: 7}
	fp8E5M2 = fp8Config{expBits: 5, mantBits: 2, bias: 15}
)

// encodeFP8 converts f to an FP8 byte using cfg.
func encodeFP8(f float32, cfg fp8Config) uint8 {
	bits := math.Float32bits(f)
	sign := uint8(bits>>31) & 1
	exp := int(bits>>23) & 0xFF
	mant := bits & 0x7FFFFF

	maxExp := (1 << cfg.expBits) - 1
	out := sign << 7

	switch {
	case exp == 0:
		// zero or denormal (best effort)
		out |= uint8(mant >> (23 - cfg.mantBits))
	case exp == 0xFF:
		// infinity or NaN
		out |= uint8(maxExp << cfg.mantBits)
		if mant != 0 {
			out |= 1 << (cfg.mantBits - 1) // quiet NaN
			out |= uint8(mant >> (23 - cfg.mantBits))
		}
	default:
		e := exp - 127 + cfg.bias
		if e >= maxExp {
			out |= uint8(maxExp << cfg.mantBits) // infinity
		} else if e <= 0 {
			// denormal (best effort)
			out |= uint8((mant | 0x800000) >> uint(24-e-cfg.mantBits))
		} else {
			out |= uint8(e) << cfg.mantBits
			out |= uint8((mant + (1 << (23 - cfg.mantBits - 1))) >> (23 - cfg.mantBits)) // round half up
		}
	}
	return out
}

// decodeFP8 converts an FP8 byte back to float32 using cfg.
func decodeFP8(b uint8, cfg fp8Config) float32 {
	sign := uint32(b>>7) & 1
	exp := int(b>>cfg.mantBits) & ((1 << cfg.expBits) - 1)
	mant := int(b & ((1 << cfg.mantBits) - 1))

	maxExp := (1 << cfg.expBits) - 1
	var bits uint32 = sign << 31
	switch {
	case exp == 0:
		if mant == 0 {
			// +/- zero
		} else {
			// denormal (best effort)
			bits |= uint32(mant) << (23 - cfg.mantBits)
			bits |= 0x00800000
		}
	case exp == maxExp:
		if mant == 0 {
			bits |= 0x7F800000 // infinity
		} else {
			bits |= 0x7F800000 | uint32(mant<<(23-cfg.mantBits)) // NaN
		}
	default:
		bits |= uint32(exp+127-cfg.bias) << 23
		bits |= uint32(mant << (23 - cfg.mantBits))
	}
	return math.Float32frombits(bits)
}

// EncodeFP8E4M3 converts float32 values to FP8 E4M3 bytes.
func EncodeFP8E4M3(data []float32) []byte {
	out := make([]byte, len(data))
	for i, v := range data {
		out[i] = encodeFP8(v, fp8E4M3)
	}
	return out
}

// DecodeFP8E4M3 converts FP8 E4M3 bytes back to float32.
func DecodeFP8E4M3(b []byte) []float32 {
	out := make([]float32, len(b))
	for i, v := range b {
		out[i] = decodeFP8(v, fp8E4M3)
	}
	return out
}

// EncodeFP8E5M2 converts float32 values to FP8 E5M2 bytes.
func EncodeFP8E5M2(data []float32) []byte {
	out := make([]byte, len(data))
	for i, v := range data {
		out[i] = encodeFP8(v, fp8E5M2)
	}
	return out
}

// DecodeFP8E5M2 converts FP8 E5M2 bytes back to float32.
func DecodeFP8E5M2(b []byte) []float32 {
	out := make([]float32, len(b))
	for i, v := range b {
		out[i] = decodeFP8(v, fp8E5M2)
	}
	return out
}

// IsFiniteScale returns an error if scale is not a positive finite number,
// guarding against NaN/Inf scales poisoning quantized tensors.
func IsFiniteScale(scale float32) error {
	if math.IsNaN(float64(scale)) || math.IsInf(float64(scale), 0) {
		return errors.New("tensor: scale is NaN or Inf")
	}
	if scale <= 0 {
		return errors.New("tensor: scale must be positive")
	}
	return nil
}

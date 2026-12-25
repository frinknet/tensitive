package tensor

import (
	"errors"
	"fmt"
)

// QuantizedLinear applies y = dequant(weight) * x^T + b where weight is stored
// as INT8 or INT4 packed bytes in []float32.
// x is [* , in] F32, weight is [out, in] quantized, bias is [out] F32 (optional).
// Output is [*, out] F32.
//
// Supported weight dtypes: "F32", "INT8", "INT4".
// INT4 values are stored as two signed [-8,7] values per byte, low nibble first,
// biased by +8 during storage; dequantized as (nibble-8)*scale.
func QuantizedLinear(x, weight *Tensor, weightDType string, weightScale float32, bias *Tensor) (*Tensor, error) {
	if x == nil || weight == nil {
		return nil, errors.New("tensor: quantized linear requires non-nil x and weight")
	}
	if weight.Rank() != 2 {
		return nil, fmt.Errorf("tensor: quantized linear weight must be rank 2, got %d", weight.Rank())
	}

	in := x.shape[x.Rank()-1]
	out := weight.shape[0]
	if weight.shape[1] != in {
		return nil, fmt.Errorf("tensor: quantized linear mismatch: x last dim %d, weight in dim %d", in, weight.shape[1])
	}

	if bias != nil {
		if bias.Rank() != 1 || bias.shape[0] != out {
			return nil, fmt.Errorf("tensor: quantized linear bias shape %v does not match out dim %d", bias.shape, out)
		}
	}

	batch := len(x.data) / int(in)
	outData := make([]float32, batch*int(out))
	inI := int(in)
	outI := int(out)

	wData := weight.data
	dt := weightDType

	switch dt {
	case "F32":
		runBatch := func(lo, hi int) {
			for b := lo; b < hi; b++ {
				xBase := b * inI
				yBase := b * outI
				for o := range outI {
					sum := dotF32(x.data[xBase:xBase+inI], wData[o*inI:(o+1)*inI])
					if bias != nil {
						sum += bias.data[o]
					}
					outData[yBase+o] = sum
				}
			}
		}
		runBatch(0, batch)
	case "INT8":
		if len(wData) < outI*inI {
			return nil, fmt.Errorf("tensor: quantized linear INT8 short weight: len=%d need %d", len(wData), outI*inI)
		}
		for b := range batch {
			xBase := b * inI
			yBase := b * outI
			for o := range outI {
				wBase := o * inI
				var sum float32
				for k := range inI {
					sum += x.data[xBase+k] * float32(int8(wData[wBase+k])) * weightScale
				}
				if bias != nil {
					sum += bias.data[o]
				}
				outData[yBase+o] = sum
			}
		}
	case "INT4":
		if len(wData) < (outI*inI+1)/2 {
			return nil, fmt.Errorf("tensor: quantized linear INT4 short weight: len=%d need %d", len(wData), (outI*inI+1)/2)
		}
		for b := range batch {
			xBase := b * inI
			yBase := b * outI
			for o := range outI {
				wBase := o * inI
				var sum float32
				for k := range inI {
					ab := int8(wData[(wBase+k)/2])
					var nib byte
					if k%2 == 0 {
						nib = byte(ab >> 4)
					} else {
						nib = byte(ab & 0x0f)
					}
					sum += x.data[xBase+k] * float32(int(nib)-8) * weightScale
				}
				if bias != nil {
					sum += bias.data[o]
				}
				outData[yBase+o] = sum
			}
		}
	default:
		return nil, fmt.Errorf("tensor: quantized linear unsupported weight dtype %q", dt)
	}

	outShape := make([]int64, x.Rank())
	copy(outShape, x.shape)
	outShape[x.Rank()-1] = out
	return NewOwned(outData, outShape), nil
}

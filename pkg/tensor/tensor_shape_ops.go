package tensor

import (
	"errors"
	"fmt"
)

func strideFromDim(shape []int64, dim int) int64 {
	stride := int64(1)
	for d := dim + 1; d < len(shape); d++ {
		stride *= shape[d]
	}
	return stride
}

// Narrow slices the tensor along a single dimension.
func (t *Tensor) Narrow(dim int, start, length int64) (*Tensor, error) {
	if t == nil {
		return nil, errors.New("tensor: narrow on nil tensor")
	}

	dim, err := normalizeDim(dim, len(t.shape))
	if err != nil {
		return nil, fmt.Errorf("tensor: narrow: %w", err)
	}

	if start < 0 || length < 0 || start+length > t.shape[dim] {
		return nil, fmt.Errorf("tensor: narrow: range [%d:%d] out of bounds for dim %d size %d", start, start+length, dim, t.shape[dim])
	}

	outShape := append([]int64(nil), t.shape...)
	outShape[dim] = length

	if dim == len(t.shape)-1 {
		out, err := Zeros(outShape)
		if err != nil {
			return nil, err
		}
		rows := int64(1)
		for i := 0; i < dim; i++ {
			rows *= t.shape[i]
		}
		rowLen := t.shape[dim]
		for r := int64(0); r < rows; r++ {
			src := t.data[r*rowLen+start : r*rowLen+start+length]
			dst := out.data[r*length : (r+1)*length]
			copy(dst, src)
		}
		return out, nil
	}

	out, err := Zeros(outShape)
	if err != nil {
		return nil, err
	}

	srcStrides := computeStrides(t.shape)
	outStrides := computeStrides(outShape)
	coord := make([]int64, len(outShape))
	srcCoord := make([]int64, len(t.shape))

	for i := range out.data {
		linearToCoord(int64(i), outShape, outStrides, coord)
		copy(srcCoord, coord)
		srcCoord[dim] += start
		srcOff := coordToLinear(srcCoord, srcStrides)
		out.data[i] = t.data[srcOff]
	}

	return out, nil
}

// Gather gathers indices along dim.
func (t *Tensor) Gather(dim int, indices []int64) (*Tensor, error) {
	if t == nil {
		return nil, errors.New("tensor: gather on nil tensor")
	}

	if len(indices) == 0 {
		return nil, errors.New("tensor: gather requires at least one index")
	}

	dim, err := normalizeDim(dim, len(t.shape))
	if err != nil {
		return nil, fmt.Errorf("tensor: gather: %w", err)
	}

	for i, idx := range indices {
		if idx < 0 || idx >= t.shape[dim] {
			return nil, fmt.Errorf("tensor: gather index %d (%d) out of range for dim %d size %d", i, idx, dim, t.shape[dim])
		}
	}

	outShape := append([]int64(nil), t.shape...)
	outShape[dim] = int64(len(indices))

	out, err := Zeros(outShape)
	if err != nil {
		return nil, err
	}

	srcStrides := computeStrides(t.shape)
	outStrides := computeStrides(outShape)
	coord := make([]int64, len(outShape))
	srcCoord := make([]int64, len(t.shape))

	for i := range out.data {
		linearToCoord(int64(i), outShape, outStrides, coord)
		copy(srcCoord, coord)
		srcCoord[dim] = indices[coord[dim]]
		srcOff := coordToLinear(srcCoord, srcStrides)
		out.data[i] = t.data[srcOff]
	}

	return out, nil
}

// Transpose swaps dim1 and dim2.
func (t *Tensor) Transpose(dim1, dim2 int) (*Tensor, error) {
	if t == nil {
		return nil, errors.New("tensor: transpose on nil tensor")
	}

	rank := len(t.shape)

	d1, err := normalizeDim(dim1, rank)
	if err != nil {
		return nil, fmt.Errorf("tensor: transpose dim1: %w", err)
	}

	d2, err := normalizeDim(dim2, rank)
	if err != nil {
		return nil, fmt.Errorf("tensor: transpose dim2: %w", err)
	}

	if d1 == d2 {
		return t.Clone(), nil
	}

	fast, ok, err := transposeFastPath(t, d1, d2)
	if ok || err != nil {
		return fast, err
	}

	outShape := append([]int64(nil), t.shape...)
	outShape[d1], outShape[d2] = outShape[d2], outShape[d1]

	out, err := Zeros(outShape)
	if err != nil {
		return nil, err
	}

	srcStrides := computeStrides(t.shape)
	outStrides := computeStrides(outShape)
	outCoord := make([]int64, rank)
	srcCoord := make([]int64, rank)

	for i := range out.data {
		linearToCoord(int64(i), outShape, outStrides, outCoord)
		copy(srcCoord, outCoord)
		srcCoord[d1], srcCoord[d2] = outCoord[d2], outCoord[d1]
		srcOff := coordToLinear(srcCoord, srcStrides)
		out.data[i] = t.data[srcOff]
	}

	return out, nil
}

func transposeFastPath(t *Tensor, d1, d2 int) (*Tensor, bool, error) {
	if t.Rank() == 4 && ((d1 == 1 && d2 == 2) || (d1 == 2 && d2 == 1)) {
		return transposeRank4Swap12(t)
	}

	return nil, false, nil
}

func transposeRank4Swap12(t *Tensor) (*Tensor, bool, error) {
	shape := t.shape
	b := int(shape[0])
	tLen := int(shape[1])
	h := int(shape[2])
	d := int(shape[3])

	out, err := Zeros([]int64{shape[0], shape[2], shape[1], shape[3]})
	if err != nil {
		return nil, true, err
	}

	src := t.data
	dst := out.data
	srcBTStride := h * d
	srcBStride := tLen * srcBTStride
	dstHBStride := tLen * d
	dstBStride := h * dstHBStride

	for bi := range b {
		srcBBase := bi * srcBStride
		dstBBase := bi * dstBStride

		for ti := range tLen {
			srcTBase := srcBBase + ti*srcBTStride
			for hi := range h {
				srcOff := srcTBase + hi*d
				dstOff := dstBBase + hi*dstHBStride + ti*d
				copy(dst[dstOff:dstOff+d], src[srcOff:srcOff+d])
			}
		}
	}

	return out, true, nil
}

// Pad pads a tensor with a constant value along each dimension.
// padding is a list of [before, after] pairs for each dimension.
func Pad(x *Tensor, padding []int64, value float32) (*Tensor, error) {
	if x == nil {
		return nil, errors.New("tensor: pad requires non-nil x")
	}
	if len(padding) != 2*x.Rank() {
		return nil, fmt.Errorf("tensor: pad requires %d padding values (2 per dim), got %d", 2*x.Rank(), len(padding))
	}

	outShape := make([]int64, x.Rank())
	for i := 0; i < x.Rank(); i++ {
		outShape[i] = x.shape[i] + padding[2*i] + padding[2*i+1]
	}

	total := int64(1)
	for _, d := range outShape {
		total *= d
	}
	out := make([]float32, total)
	for i := range out {
		out[i] = value
	}

	switch x.Rank() {
	case 1:
		for i := 0; i < int(x.shape[0]); i++ {
			out[int64(i)+padding[0]] = x.data[i]
		}
	case 2:
		for i := 0; i < int(x.shape[0]); i++ {
			for j := 0; j < int(x.shape[1]); j++ {
				out[(int64(i)+padding[0])*outShape[1]+int64(j)+padding[2]] = x.data[int64(i)*x.shape[1]+int64(j)]
			}
		}
	case 3:
		for i := 0; i < int(x.shape[0]); i++ {
			for j := 0; j < int(x.shape[1]); j++ {
				for k := 0; k < int(x.shape[2]); k++ {
					out[((int64(i)+padding[0])*outShape[1]+int64(j)+padding[2])*outShape[2]+int64(k)+padding[3]] = x.data[int64(i)*x.shape[1]*x.shape[2]+int64(j)*x.shape[2]+int64(k)]
				}
			}
		}
	case 4:
		for i := 0; i < int(x.shape[0]); i++ {
			for j := 0; j < int(x.shape[1]); j++ {
				for k := 0; k < int(x.shape[2]); k++ {
					for l := 0; l < int(x.shape[3]); l++ {
						out[(((int64(i)+padding[0])*outShape[1]+int64(j)+padding[2])*outShape[2]+int64(k)+padding[3])*outShape[3]+int64(l)+padding[4]] = x.data[(int64(i)*x.shape[1]+int64(j))*x.shape[2]*x.shape[3]+int64(j)*x.shape[2]*x.shape[3]+int64(k)*x.shape[3]+int64(l)]
					}
				}
			}
		}
	default:
		return nil, fmt.Errorf("tensor: pad supports rank 1-4, got rank %d", x.Rank())
	}

	return NewOwned(out, outShape), nil
}

// Roll rolls tensor elements along a given axis by shift positions.
func Roll(x *Tensor, axis, shift int) (*Tensor, error) {
	if x == nil {
		return nil, errors.New("tensor: roll requires non-nil x")
	}
	if x.Rank() == 0 {
		return x.Clone(), nil
	}

	dim, err := normalizeDim(axis, x.Rank())
	if err != nil {
		return nil, fmt.Errorf("tensor: roll: %w", err)
	}

	axisSize := int(x.shape[dim])
	if axisSize == 0 {
		return x.Clone(), nil
	}

	shift = ((shift % axisSize) + axisSize) % axisSize
	if shift == 0 {
		return x.Clone(), nil
	}

	out := make([]float32, len(x.data))
	stride := strideFromDim(x.shape, dim)

	for i := range x.data {
		pos := int64(i) / stride % int64(axisSize)
		srcPos := (pos - int64(shift) + int64(axisSize)) % int64(axisSize)
		srcIdx := int64(i) - pos*stride + srcPos*stride
		out[i] = x.data[srcIdx]
	}

	outShape := make([]int64, x.Rank())
	copy(outShape, x.shape)
	return NewOwned(out, outShape), nil
}

// Shift shifts tensor elements along an axis by shift positions.
func Shift(x *Tensor, axis, shift int, fillValue float32) (*Tensor, error) {
	if x == nil {
		return nil, errors.New("tensor: shift requires non-nil x")
	}
	if x.Rank() == 0 {
		return x.Clone(), nil
	}

	dim, err := normalizeDim(axis, x.Rank())
	if err != nil {
		return nil, fmt.Errorf("tensor: shift: %w", err)
	}

	axisSize := int(x.shape[dim])
	if axisSize == 0 {
		return x.Clone(), nil
	}

	out := make([]float32, len(x.data))
	for i := range out {
		out[i] = fillValue
	}

	stride := strideFromDim(x.shape, dim)

	for i := range x.data {
		pos := int64(i) / stride % int64(axisSize)
		srcPos := pos - int64(shift)
		if srcPos >= 0 && srcPos < int64(axisSize) {
			srcIdx := int64(i) - pos*stride + srcPos*stride
			out[i] = x.data[srcIdx]
		}
	}

	outShape := make([]int64, x.Rank())
	copy(outShape, x.shape)
	return NewOwned(out, outShape), nil
}

// Flip reverses the order of elements along the given axis.
func Flip(x *Tensor, axis int) (*Tensor, error) {
	if x == nil {
		return nil, errors.New("tensor: flip requires non-nil x")
	}
	if x.Rank() == 0 {
		return x.Clone(), nil
	}

	dim, err := normalizeDim(axis, x.Rank())
	if err != nil {
		return nil, fmt.Errorf("tensor: flip: %w", err)
	}

	axisSize := int(x.shape[dim])
	if axisSize <= 1 {
		return x.Clone(), nil
	}

	out := make([]float32, len(x.data))
	stride := strideFromDim(x.shape, dim)

	for i := range x.data {
		pos := int64(i) / stride % int64(axisSize)
		srcPos := axisSize - 1 - int(pos)
		srcIdx := int64(i) - pos*stride + int64(srcPos)*stride
		out[i] = x.data[srcIdx]
	}

	outShape := make([]int64, x.Rank())
	copy(outShape, x.shape)
	return NewOwned(out, outShape), nil
}

// Reverse reverses the order of elements along all axes.
func Reverse(x *Tensor) (*Tensor, error) {
	if x == nil {
		return nil, errors.New("tensor: reverse requires non-nil x")
	}

	out := make([]float32, len(x.data))

	for i := range x.data {
		idx := int64(i)
		srcIdx := int64(0)
		multiplier := int64(1)
		for d := x.Rank() - 1; d >= 0; d-- {
			dimSize := x.shape[d]
			pos := idx / multiplier % dimSize
			srcPos := dimSize - 1 - pos
			srcIdx += srcPos * multiplier
			multiplier *= dimSize
		}
		out[i] = x.data[srcIdx]
	}

	outShape := make([]int64, x.Rank())
	copy(outShape, x.shape)
	return NewOwned(out, outShape), nil
}

// OneHot converts integer indices to one-hot encoded vectors.
// x is [N] integer indices, numClasses is the number of classes.
// Output is [N, numClasses] where out[i, x[i]] = 1 and others = 0.
func OneHot(x *Tensor, numClasses int) (*Tensor, error) {
	if x == nil {
		return nil, errors.New("tensor: onehot requires non-nil x")
	}
	if x.Rank() != 1 {
		return nil, fmt.Errorf("tensor: onehot requires rank 1 input [N], got rank %d", x.Rank())
	}

	N := int(x.shape[0])
	out := make([]float32, N*numClasses)

	for i := 0; i < N; i++ {
		idx := int(x.data[i])
		if idx < 0 || idx >= numClasses {
			return nil, fmt.Errorf("tensor: onehot index %d out of range [0,%d)", idx, numClasses)
		}
		out[i*numClasses+idx] = 1.0
	}

	return NewOwned(out, []int64{int64(N), int64(numClasses)}), nil
}

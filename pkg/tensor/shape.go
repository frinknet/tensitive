package tensor

import (
	"errors"
	"fmt"
)

// ---------- View ----------
// View returns a new Tensor sharing the same underlying data but with a
// different shape. Total element count must match.
func View(t *Tensor, shape []int64) (*Tensor, error) {
	if t == nil {
		return nil, errors.New("tensor: view on nil tensor")
	}
	total, err := ShapeElemCount(shape)
	if err != nil {
		return nil, err
	}
	if total != len(t.data) {
		return nil, fmt.Errorf("tensor: view shape %v has %d elements, tensor has %d", shape, total, len(t.data))
	}
	return &Tensor{shape: append([]int64(nil), shape...), data: t.data}, nil
}

// ---------- Flatten ----------
// Flatten collapses all dimensions into one.
func Flatten(t *Tensor) (*Tensor, error) {
	if t == nil {
		return nil, errors.New("tensor: flatten on nil tensor")
	}
	return &Tensor{shape: []int64{int64(len(t.data))}, data: t.data}, nil
}

// ---------- Squeeze ----------
// Squeeze removes dimensions of size 1. If dims is nil, all size-1 dims are
// removed. Otherwise only the specified dims are squeezed.
func Squeeze(t *Tensor, dims []int) (*Tensor, error) {
	if t == nil {
		return nil, errors.New("tensor: squeeze on nil tensor")
	}

	rank := len(t.shape)
	if dims == nil {
		outShape := make([]int64, 0, rank)
		for _, d := range t.shape {
			if d != 1 {
				outShape = append(outShape, d)
			}
		}
		return &Tensor{shape: outShape, data: t.data}, nil
	}

	outShape := make([]int64, 0, rank)
	squeezeSet := make(map[int]bool)
	for _, d := range dims {
		nd, err := normalizeDim(d, rank)
		if err != nil {
			return nil, fmt.Errorf("tensor: squeeze: %w", err)
		}
		if t.shape[nd] != 1 {
			return nil, fmt.Errorf("tensor: squeeze dim %d has size %d, not 1", d, t.shape[nd])
		}
		squeezeSet[nd] = true
	}
	for i, d := range t.shape {
		if !squeezeSet[i] {
			outShape = append(outShape, d)
		}
	}
	return &Tensor{shape: outShape, data: t.data}, nil
}

// ---------- Unsqueeze ----------
// Unsqueeze inserts a dimension of size 1 at the given position.
func Unsqueeze(t *Tensor, dim int) (*Tensor, error) {
	if t == nil {
		return nil, errors.New("tensor: unsqueeze on nil tensor")
	}
	rank := len(t.shape)
	nd, err := normalizeDim(dim, rank+1)
	if err != nil {
		return nil, fmt.Errorf("tensor: unsqueeze: %w", err)
	}
	outShape := make([]int64, 0, rank+1)
	outShape = append(outShape, t.shape[:nd]...)
	outShape = append(outShape, 1)
	outShape = append(outShape, t.shape[nd:]...)
	return &Tensor{shape: outShape, data: t.data}, nil
}

// ---------- Permute ----------
// Permute rearranges dimensions according to the given permutation.
func Permute(t *Tensor, dims []int) (*Tensor, error) {
	if t == nil {
		return nil, errors.New("tensor: permute on nil tensor")
	}
	rank := len(t.shape)
	if len(dims) != rank {
		return nil, fmt.Errorf("tensor: permute dims length %d != rank %d", len(dims), rank)
	}

	// Validate permutation
	seen := make(map[int]bool)
	for _, d := range dims {
		nd, err := normalizeDim(d, rank)
		if err != nil {
			return nil, fmt.Errorf("tensor: permute: %w", err)
		}
		if seen[nd] {
			return nil, fmt.Errorf("tensor: permute dim %d repeated", d)
		}
		seen[nd] = true
	}

	outShape := make([]int64, rank)
	for i, d := range dims {
		outShape[i] = t.shape[d]
	}

	srcStrides := computeStrides(t.shape)
	outStrides := computeStrides(outShape)
	out := make([]float32, len(t.data))
	outCoord := make([]int64, rank)
	srcCoord := make([]int64, rank)

	for i := range out {
		linearToCoord(int64(i), outShape, outStrides, outCoord)
		for j := 0; j < rank; j++ {
			srcCoord[dims[j]] = outCoord[j]
		}
		srcOff := coordToLinear(srcCoord, srcStrides)
		out[i] = t.data[srcOff]
	}

	return NewOwned(out, outShape), nil
}

// ---------- BroadcastTo ----------
// BroadcastTo broadcasts x to the given shape. Shape must be broadcastable
// with x.shape (right-aligned, dims must match or one of them is 1).
func BroadcastTo(x *Tensor, shape []int64) (*Tensor, error) {
	if x == nil {
		return nil, errors.New("tensor: broadcast_to on nil tensor")
	}

	xRank := len(x.shape)
	sRank := len(shape)
	if sRank < xRank {
		return nil, fmt.Errorf("tensor: broadcast_to target rank %d < source rank %d", sRank, xRank)
	}

	// Check broadcast compatibility (right-aligned)
	for i := 0; i < xRank; i++ {
		sDim := shape[sRank-xRank+i]
		xDim := x.shape[i]
		if sDim != xDim && xDim != 1 {
			return nil, fmt.Errorf("tensor: broadcast_to dim %d: cannot broadcast %d to %d", sRank-xRank+i, xDim, sDim)
		}
	}

	total := int64(1)
	for _, d := range shape {
		total *= d
	}

	out := make([]float32, total)
	xData := x.Data()
	xStrides := computeStrides(x.shape)

	// Compute broadcasted strides: dims of size 1 have stride 0
	bStrides := make([]int64, sRank)
	stride := int64(1)
	for i := sRank - 1; i >= 0; i-- {
		if shape[i] == 1 {
			bStrides[i] = 0
		} else {
			bStrides[i] = stride
			stride *= shape[i]
		}
	}

	xOffsetDims := sRank - xRank

	// Elementwise implementation
	for i := int64(0); i < total; i++ {
		coord := make([]int64, sRank)
		linearToCoord(i, shape, bStrides, coord)
		var xOff int64
		for j := 0; j < xRank; j++ {
			xOff += coord[xOffsetDims+j] * xStrides[j]
		}
		out[i] = xData[xOff]
	}

	return NewOwned(out, shape), nil
}

// ---------- Expand ----------
// Expand is an alias for BroadcastTo (PyTorch-compatible name).
func Expand(x *Tensor, shape []int64) (*Tensor, error) {
	return BroadcastTo(x, shape)
}

// ---------- Repeat ----------
// Repeat repeats the tensor along each dimension according to repeats.
func Repeat(x *Tensor, repeats []int64) (*Tensor, error) {
	if x == nil {
		return nil, errors.New("tensor: repeat on nil tensor")
	}
	rank := len(x.shape)
	if len(repeats) != rank {
		return nil, fmt.Errorf("tensor: repeat repeats length %d != rank %d", len(repeats), rank)
	}

	outShape := make([]int64, rank)
	for i := 0; i < rank; i++ {
		if repeats[i] < 0 {
			return nil, fmt.Errorf("tensor: repeat dim %d: negative repeat %d", i, repeats[i])
		}
		outShape[i] = x.shape[i] * repeats[i]
	}

	total := int64(1)
	for _, d := range outShape {
		total *= d
	}

	out := make([]float32, total)
	xData := x.Data()
	xStrides := computeStrides(x.shape)
	outStrides := computeStrides(outShape)

	for i := int64(0); i < total; i++ {
		coord := make([]int64, rank)
		linearToCoord(i, outShape, outStrides, coord)
		var xOff int64
		for j := 0; j < rank; j++ {
			xOff += (coord[j] % x.shape[j]) * xStrides[j]
		}
		out[i] = xData[xOff]
	}

	return NewOwned(out, outShape), nil
}

// ---------- Tile ----------
// Tile repeats the tensor according to the given multiples (same as Repeat).
func Tile(x *Tensor, multiples []int64) (*Tensor, error) {
	return Repeat(x, multiples)
}

// ---------- Slice ----------
// Slice extracts a sub-tensor using start/end/step for each dimension.
// dims, starts, ends, steps are optional per-dimension; omitted dims use
// full range with step 1.
func Slice(x *Tensor, starts, ends, steps []int64) (*Tensor, error) {
	if x == nil {
		return nil, errors.New("tensor: slice on nil tensor")
	}
	rank := len(x.shape)

	if starts == nil {
		starts = make([]int64, rank)
	}
	if ends == nil {
		ends = make([]int64, rank)
		for i := 0; i < rank; i++ {
			ends[i] = x.shape[i]
		}
	}
	if steps == nil {
		steps = make([]int64, rank)
		for i := 0; i < rank; i++ {
			steps[i] = 1
		}
	}

	if len(starts) != rank || len(ends) != rank || len(steps) != rank {
		return nil, errors.New("tensor: slice starts/ends/steps must match rank")
	}

	outShape := make([]int64, rank)
	for i := 0; i < rank; i++ {
		if steps[i] == 0 {
			return nil, fmt.Errorf("tensor: slice dim %d: step must not be 0", i)
		}
		if starts[i] < 0 {
			starts[i] += x.shape[i]
		}
		if ends[i] < 0 {
			ends[i] += x.shape[i]
		}
		if starts[i] < 0 {
			starts[i] = 0
		}
		if ends[i] > x.shape[i] {
			ends[i] = x.shape[i]
		}
		if steps[i] > 0 {
			if starts[i] >= ends[i] {
				outShape[i] = 0
			} else {
				outShape[i] = (ends[i] - starts[i] + steps[i] - 1) / steps[i]
			}
		} else {
			if starts[i] <= ends[i] {
				outShape[i] = 0
			} else {
				outShape[i] = (starts[i] - ends[i] + (-steps[i]) - 1) / (-steps[i])
			}
		}
	}

	total := int64(1)
	for _, d := range outShape {
		total *= d
	}
	if total == 0 {
		return NewOwned([]float32{}, outShape), nil
	}

	out := make([]float32, total)
	xData := x.Data()
	srcStrides := computeStrides(x.shape)

	var idx int64
	var dims [8]int64
	if rank > 8 {
		return nil, errors.New("tensor: slice supports rank <= 8")
	}
	for i := 0; i < rank; i++ {
		dims[i] = outShape[i]
	}

	var recurse func(d int, coord []int64)
	recurse = func(d int, coord []int64) {
		if d == rank {
			var srcOff int64
			for j := 0; j < rank; j++ {
				srcOff += coord[j] * srcStrides[j]
			}
			out[idx] = xData[srcOff]
			idx++
			return
		}
		start := starts[d]
		step := steps[d]
		for c := int64(0); c < dims[d]; c++ {
			coord[d] = start + c*step
			recurse(d+1, coord)
		}
	}
	recurse(0, make([]int64, rank))

	outShape = outShape[:rank]
	return NewOwned(out, outShape), nil
}

// ---------- GatherND ----------
// GatherND gathers slices from x using n-dimensional indices.
// indices is [..., n] where n <= rank(x). Output shape is indices.shape[:-1] + x.shape[n:].
func GatherND(x *Tensor, indices *Tensor) (*Tensor, error) {
	if x == nil {
		return nil, errors.New("tensor: gather_nd on nil tensor")
	}
	if indices == nil {
		return nil, errors.New("tensor: gather_nd requires non-nil indices")
	}

	xRank := len(x.shape)
	idxRank := len(indices.shape)
	if idxRank < 1 {
		return nil, errors.New("tensor: gather_nd indices must have rank >= 1")
	}
	n := int(indices.shape[idxRank-1])
	if n > xRank {
		return nil, fmt.Errorf("tensor: gather_nd index depth %d > x rank %d", n, xRank)
	}

	idxDims := indices.shape[:idxRank-1]
	outShape := append([]int64(nil), idxDims...)
	outShape = append(outShape, x.shape[n:]...)

	idxData := indices.RawData()
	xData := x.Data()
	xStrides := computeStrides(x.shape)

	idxTotal := int64(1)
	for _, d := range idxDims {
		idxTotal *= d
	}
	xRemainTotal := int64(1)
	for _, d := range x.shape[n:] {
		xRemainTotal *= d
	}

	outTotal := idxTotal * xRemainTotal
	out := make([]float32, outTotal)

	for i := int64(0); i < idxTotal; i++ {
		// Read n-d index
		var srcBase int64
		for j := 0; j < n; j++ {
			idxVal := int64(idxData[i*int64(n)+int64(j)])
			if idxVal < 0 || int64(idxVal) >= x.shape[j] {
				return nil, fmt.Errorf("tensor: gather_nd index %d out of range for dim %d size %d", idxVal, j, x.shape[j])
			}
			srcBase += idxVal * xStrides[j]
		}
		for k := int64(0); k < xRemainTotal; k++ {
			out[i*xRemainTotal+k] = xData[srcBase+k]
		}
	}

	return NewOwned(out, outShape), nil
}

// ---------- IndexSelect ----------
// IndexSelect selects elements along dim at the given indices.
func IndexSelect(x *Tensor, dim int, indices []int64) (*Tensor, error) {
	if x == nil {
		return nil, errors.New("tensor: index_select on nil tensor")
	}
	nd, err := normalizeDim(dim, len(x.shape))
	if err != nil {
		return nil, fmt.Errorf("tensor: index_select: %w", err)
	}

	if len(indices) == 0 {
		return nil, errors.New("tensor: index_select requires at least one index")
	}

	for _, idx := range indices {
		if idx < 0 || idx >= x.shape[nd] {
			return nil, fmt.Errorf("tensor: index_select index %d out of range for dim %d size %d", idx, nd, x.shape[nd])
		}
	}

	outShape := append([]int64(nil), x.shape...)
	outShape[nd] = int64(len(indices))

	out := make([]float32, len(x.data))
	xData := x.Data()

	// Stride of the selected dim in x
	srcStrides := computeStrides(x.shape)

	// For each output element, compute the source offset
	outRank := len(outShape)
	outStrides := computeStrides(outShape)
	coord := make([]int64, outRank)
	srcCoord := make([]int64, len(x.shape))

	for i := range out {
		linearToCoord(int64(i), outShape, outStrides, coord)
		copy(srcCoord, coord)
		srcCoord[nd] = indices[coord[nd]]
		var srcOff int64
		for j := 0; j < len(x.shape); j++ {
			srcOff += srcCoord[j] * srcStrides[j]
		}
		out[i] = xData[srcOff]
	}

	return NewOwned(out, outShape), nil
}

// ---------- Scatter ----------
// Scatter writes values into x along dim at the given indices.
func Scatter(x *Tensor, dim int, indices []int64, values []float32) (*Tensor, error) {
	if x == nil {
		return nil, errors.New("tensor: scatter on nil tensor")
	}
	nd, err := normalizeDim(dim, len(x.shape))
	if err != nil {
		return nil, fmt.Errorf("tensor: scatter: %w", err)
	}

	if len(indices) != len(values) {
		return nil, fmt.Errorf("tensor: scatter indices (%d) and values (%d) length mismatch", len(indices), len(values))
	}

	out := x.Clone()
	outData := out.RawData()
	elemPerDim := len(outData) / int(x.shape[nd])

	for i, idx := range indices {
		if idx < 0 || idx >= x.shape[nd] {
			return nil, fmt.Errorf("tensor: scatter index %d out of range for dim %d size %d", idx, nd, x.shape[nd])
		}
		base := int64(idx) * int64(elemPerDim)
		outData[base+int64(i%elemPerDim)] = values[i]
	}

	return out, nil
}

// ---------- ScatterAdd ----------
// ScatterAdd adds values into x along dim at the given indices.
func ScatterAdd(x *Tensor, dim int, indices []int64, values []float32) (*Tensor, error) {
	if x == nil {
		return nil, errors.New("tensor: scatter_add on nil tensor")
	}
	nd, err := normalizeDim(dim, len(x.shape))
	if err != nil {
		return nil, fmt.Errorf("tensor: scatter_add: %w", err)
	}

	if len(indices) != len(values) {
		return nil, fmt.Errorf("tensor: scatter_add indices (%d) and values (%d) length mismatch", len(indices), len(values))
	}

	out := x.Clone()
	outData := out.RawData()
	elemPerDim := len(outData) / int(x.shape[nd])

	for i, idx := range indices {
		if idx < 0 || idx >= x.shape[nd] {
			return nil, fmt.Errorf("tensor: scatter_add index %d out of range for dim %d size %d", idx, nd, x.shape[nd])
		}
		base := int64(idx) * int64(elemPerDim)
		outData[base+int64(i%elemPerDim)] += values[i]
	}

	return out, nil
}

// ---------- ScatterMax ----------
// ScatterMax takes the max of existing and values into x along dim at indices.
func ScatterMax(x *Tensor, dim int, indices []int64, values []float32) (*Tensor, error) {
	if x == nil {
		return nil, errors.New("tensor: scatter_max on nil tensor")
	}
	nd, err := normalizeDim(dim, len(x.shape))
	if err != nil {
		return nil, fmt.Errorf("tensor: scatter_max: %w", err)
	}

	if len(indices) != len(values) {
		return nil, fmt.Errorf("tensor: scatter_max indices (%d) and values (%d) length mismatch", len(indices), len(values))
	}

	out := x.Clone()
	outData := out.RawData()
	elemPerDim := len(outData) / int(x.shape[nd])

	for i, idx := range indices {
		if idx < 0 || idx >= x.shape[nd] {
			return nil, fmt.Errorf("tensor: scatter_max index %d out of range for dim %d size %d", idx, nd, x.shape[nd])
		}
		base := int64(idx) * int64(elemPerDim)
		pos := base + int64(i%elemPerDim)
		if values[i] > outData[pos] {
			outData[pos] = values[i]
		}
	}

	return out, nil
}

// ---------- MaskedFill ----------
// MaskedFill fills elements where mask is non-zero with value.
func MaskedFill(x *Tensor, mask *Tensor, value float32) (*Tensor, error) {
	if x == nil {
		return nil, errors.New("tensor: masked_fill on nil tensor")
	}
	if mask == nil {
		return nil, errors.New("tensor: masked_fill requires non-nil mask")
	}
	if len(mask.RawData()) != len(x.RawData()) {
		return nil, fmt.Errorf("tensor: masked_fill mask size %d != tensor size %d", len(mask.RawData()), len(x.RawData()))
	}

	out := x.Clone()
	outData := out.RawData()
	maskData := mask.RawData()
	for i := range outData {
		if maskData[i] != 0 {
			outData[i] = value
		}
	}
	return out, nil
}

// ---------- MaskedSelect ----------
// MaskedSelect returns elements where mask is non-zero, flattened.
func MaskedSelect(x *Tensor, mask *Tensor) ([]float32, error) {
	if x == nil {
		return nil, errors.New("tensor: masked_select on nil tensor")
	}
	if mask == nil {
		return nil, errors.New("tensor: masked_select requires non-nil mask")
	}
	if len(mask.RawData()) != len(x.RawData()) {
		return nil, fmt.Errorf("tensor: masked_select mask size %d != tensor size %d", len(mask.RawData()), len(x.RawData()))
	}

	xData := x.RawData()
	maskData := mask.RawData()
	var out []float32
	for i, m := range maskData {
		if m != 0 {
			out = append(out, xData[i])
		}
	}
	return out, nil
}

// ---------- NonZero ----------
// NonZero returns the indices of non-zero elements as [numNonZero, rank].
func NonZero(x *Tensor) (*Tensor, error) {
	if x == nil {
		return nil, errors.New("tensor: nonzero on nil tensor")
	}

	rank := len(x.shape)
	xData := x.RawData()
	var indices []int64
	for i, v := range xData {
		if v != 0 {
			coord := make([]int64, rank)
			linearToCoord(int64(i), x.shape, computeStrides(x.shape), coord)
			indices = append(indices, coord...)
		}
	}

	if len(indices) == 0 {
		return NewOwned([]float32{}, []int64{0, int64(rank)}), nil
	}

	out := make([]float32, len(indices))
	for i, v := range indices {
		out[i] = float32(v)
	}
	return NewOwned(out, []int64{int64(len(indices) / rank), int64(rank)}), nil
}

// ---------- Diag ----------
// Diag extracts or constructs a diagonal tensor.
// If x is 1D, returns a 2D diagonal matrix with x on the diagonal.
// If x is 2D, returns the diagonal as a 1D tensor.
func Diag(x *Tensor) (*Tensor, error) {
	if x == nil {
		return nil, errors.New("tensor: diag on nil tensor")
	}

	if x.Rank() == 1 {
		n := x.shape[0]
		out := make([]float32, n*n)
		xData := x.Data()
		for i := int64(0); i < n; i++ {
			out[i*n+i] = xData[i]
		}
		return NewOwned(out, []int64{n, n}), nil
	}

	if x.Rank() == 2 {
		if x.shape[0] != x.shape[1] {
			return nil, fmt.Errorf("tensor: diag requires square 2D tensor, got %v", x.shape)
		}
		n := x.shape[0]
		out := make([]float32, n)
		xData := x.Data()
		for i := int64(0); i < n; i++ {
			out[i] = xData[i*n+i]
		}
		return NewOwned(out, []int64{n}), nil
	}

	return nil, fmt.Errorf("tensor: diag supports rank 1 or 2, got rank %d", x.Rank())
}

// ---------- Triu ----------
// Triu returns the upper triangular part of x (2D), zeroing below the diagonal.
// k=0 keeps the main diagonal, k>0 keeps diagonals above, k<0 includes below.
func Triu(x *Tensor, k int64) (*Tensor, error) {
	if x == nil {
		return nil, errors.New("tensor: triu on nil tensor")
	}
	if x.Rank() != 2 {
		return nil, fmt.Errorf("tensor: triu requires rank 2, got rank %d", x.Rank())
	}

	n := x.shape[0]
	m := x.shape[1]
	out := make([]float32, n*m)
	xData := x.Data()

	for i := int64(0); i < n; i++ {
		for j := int64(0); j < m; j++ {
			if j-i >= k {
				out[i*m+j] = xData[i*m+j]
			}
		}
	}
	return NewOwned(out, []int64{n, m}), nil
}

// ---------- Tril ----------
// Tril returns the lower triangular part of x (2D), zeroing above the diagonal.
func Tril(x *Tensor, k int64) (*Tensor, error) {
	if x == nil {
		return nil, errors.New("tensor: tril on nil tensor")
	}
	if x.Rank() != 2 {
		return nil, fmt.Errorf("tensor: tril requires rank 2, got rank %d", x.Rank())
	}

	n := x.shape[0]
	m := x.shape[1]
	out := make([]float32, n*m)
	xData := x.Data()

	for i := int64(0); i < n; i++ {
		for j := int64(0); j < m; j++ {
			if j-i <= k {
				out[i*m+j] = xData[i*m+j]
			}
		}
	}
	return NewOwned(out, []int64{n, m}), nil
}

// ---------- Eye ----------
// Eye returns a 2D identity matrix with ones on the diagonal.
func Eye(n, m int64) *Tensor {
	if n <= 0 {
		n = 1
	}
	if m <= 0 {
		m = n
	}
	out := make([]float32, n*m)
	for i := int64(0); i < n && i < m; i++ {
		out[i*m+i] = 1
	}
	t := NewOwned(out, []int64{n, m})
	return t
}

// ---------- Trace ----------
// Trace returns the sum of diagonal elements of a 2D tensor.
func Trace(x *Tensor) (float32, error) {
	if x == nil {
		return 0, errors.New("tensor: trace on nil tensor")
	}
	if x.Rank() != 2 {
		return 0, fmt.Errorf("tensor: trace requires rank 2, got rank %d", x.Rank())
	}
	if x.shape[0] != x.shape[1] {
		return 0, fmt.Errorf("tensor: trace requires square 2D tensor, got %v", x.shape)
	}

	n := x.shape[0]
	xData := x.Data()
	var s float32
	for i := int64(0); i < n; i++ {
		s += xData[i*n+i]
	}
	return s, nil
}

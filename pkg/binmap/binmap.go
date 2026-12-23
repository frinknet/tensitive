// Package binmap provides a mmap-friendly tensor binary format: a human-
// readable text header followed by a binary index + data blob. Works with
// plain []byte (wasm-safe) or os.File, and tensors are located by name via
// the index without parsing the whole file.
//
// Format:
//
//	Text header:
//	  <TYPE>: <version>     (TYPE one word, uppercased; version always a float)
//	  <comment line>
//	  <comment line>
//	  ...
//
//	  (blank line = two newlines)
//	Binary blob:
//	  uvarint tensorCount
//	  per tensor:
//	    uvarint nameLen, name bytes
//	    uint8   dtype        (0=F32, 1=INT8, 2=INT4 packed)
//	    uvarint shapeLen, shape dims (uvarint each)
//	    float32 LE scale     (quantized scale; 1.0 for F32)
//	    uint64 LE dataOffset (blob-relative offset of raw data)
//	    uint64 LE dataLen
//	  data section: raw tensor bytes concatenated
//
// The text header and binary blob are split on the first "\n\n".
// Offsets in the index are relative to the blob start, so you can mmap the
// file, skip the header, and index tensors directly into the blob.
package binmap

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"os"
	"sort"
	"strings"
)

var (
	errNoSeparator = errors.New("binmap: header/blob separator not found")
	errBadHeader   = errors.New("binmap: malformed text header")
)

const (
	version   = 1.0
	dtypeF32  = 0
	dtypeINT8 = 1
	dtypeINT4 = 2
)

// Tensor describes one mapped tensor. Layer, when non-empty, names the
// logical layer (e.g. a transformer layer or voice entry) this tensor
// belongs to; callers can group tensors by layer with Layers/TensorsByLayer.
type Tensor struct {
	Name   string
	Shape  []int64
	DType  string    // "F32", "INT8", "INT4"
	Layer  string    // logical layer/group name; empty when not layered
	Scale  float32   // per-tensor scale (used when len(Scales)==0)
	Scales []float32 // per-channel scales (one per output row)
	Offset uint64    // offset within blob of raw data
	Len    uint64    // raw data length in bytes
}

// File is an open binmap archive backed by a byte slice (mmap-safe).
type File struct {
	header string // raw text header (everything before "\n\n")
	blob   []byte // binary blob (everything after "\n\n")
	index  []Tensor
	names  []string
	mmap   []byte // mmap'd region, if opened via OpenMmap
}

// Open parses binmap data from a byte slice (wasm-safe; no os.File needed).
func Open(data []byte) (*File, error) {
	sep := strings.Index(string(data), "\n\n")
	if sep < 0 {
		return nil, errNoSeparator
	}
	header := string(data[:sep])
	blob := data[sep+2:]

	f := &File{header: header, blob: blob}
	if err := f.parseHeader(); err != nil {
		return nil, err
	}
	tensors, names, err := parseIndex(blob)
	if err != nil {
		return nil, err
	}
	f.index = tensors
	f.names = names
	return f, nil
}

// OpenFile reads path and parses it as binmap (works on mmap'd files too).
func OpenFile(path string) (*File, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	return Open(data)
}

// Close is a no-op for []byte-backed files; kept for API symmetry.
func (f *File) Close() error { return nil }

// Header returns the raw text header.
func (f *File) Header() string { return f.header }

// Type returns the TYPE token from the header (uppercased, one word).
func (f *File) Type() string {
	lines := strings.SplitN(f.header, "\n", 2)
	if len(lines) == 0 {
		return ""
	}
	parts := strings.SplitN(strings.TrimSpace(lines[0]), ":", 2)
	if len(parts) < 2 {
		return strings.ToUpper(strings.TrimSpace(lines[0]))
	}
	return strings.ToUpper(strings.TrimSpace(parts[0]))
}

// Version returns the version float from the header, or 0 if absent.
func (f *File) Version() float64 {
	lines := strings.SplitN(f.header, "\n", 2)
	if len(lines) == 0 {
		return 0
	}
	parts := strings.SplitN(strings.TrimSpace(lines[0]), ":", 2)
	if len(parts) < 2 {
		return 0
	}
	var v float64
	fmt.Sscanf(strings.TrimSpace(parts[1]), "%f", &v)
	return v
}

// Comment returns the comment block (everything after the first line, before blank line).
func (f *File) Comment() string {
	lines := strings.SplitN(f.header, "\n", 2)
	if len(lines) < 2 {
		return ""
	}
	return strings.TrimSpace(lines[1])
}

// Names returns all tensor names in sorted order.
func (f *File) Names() []string {
	out := make([]string, len(f.names))
	copy(out, f.names)
	return out
}

// Tensor returns the tensor descriptor for name, or nil if absent.
func (f *File) Tensor(name string) *Tensor {
	for i := range f.index {
		if f.index[i].Name == name {
			return &f.index[i]
		}
	}
	return nil
}

// Has reports whether name exists.
func (f *File) Has(name string) bool {
	return f.Tensor(name) != nil
}

// Layers returns the sorted unique layer names present in the archive.
// Tensors with an empty Layer are excluded.
func (f *File) Layers() []string {
	seen := make(map[string]struct{})
	for _, t := range f.index {
		if t.Layer == "" {
			continue
		}
		seen[t.Layer] = struct{}{}
	}
	out := make([]string, 0, len(seen))
	for l := range seen {
		out = append(out, l)
	}
	sort.Strings(out)
	return out
}

// TensorsByLayer returns the tensors belonging to layer, in index order.
// Returns nil when no tensors belong to layer.
func (f *File) TensorsByLayer(layer string) []*Tensor {
	var out []*Tensor
	for i := range f.index {
		if f.index[i].Layer == layer {
			out = append(out, &f.index[i])
		}
	}
	return out
}

// Data reads the raw bytes for name into a newly allocated slice.
func (f *File) Data(name string) ([]byte, error) {
	t := f.Tensor(name)
	if t == nil {
		return nil, fmt.Errorf("binmap: tensor %q not found", name)
	}
	if t.Offset+t.Len > uint64(len(f.blob)) {
		return nil, fmt.Errorf("binmap: %q data out of range", name)
	}
	buf := make([]byte, t.Len)
	copy(buf, f.blob[t.Offset:t.Offset+t.Len])
	return buf, nil
}

// Float32 returns the dequantized float32 values for name.
// F32 tensors are decoded directly; INT8/INT4 are dequantized by scale.
// Per-channel scales (Tensor.Scales) apply per output row for 2D tensors.
func (f *File) Float32(name string) ([]float32, error) {
	t := f.Tensor(name)
	if t == nil {
		return nil, fmt.Errorf("binmap: tensor %q not found", name)
	}
	raw, err := f.Data(name)
	if err != nil {
		return nil, err
	}
	return decodeTensor(raw, t)
}

// parseHeader validates the first line of the header.
func (f *File) parseHeader() error {
	lineEnd := strings.IndexByte(f.header, '\n')
	var firstLine string
	if lineEnd < 0 {
		firstLine = f.header
	} else {
		firstLine = f.header[:lineEnd]
	}
	parts := strings.SplitN(strings.TrimSpace(firstLine), ":", 2)
	if len(parts) < 2 {
		return errBadHeader
	}
	if strings.ToUpper(strings.TrimSpace(parts[0])) == "" {
		return errBadHeader
	}
	return nil
}

// parseIndex parses the binary index section of the blob.
func parseIndex(blob []byte) ([]Tensor, []string, error) {
	off := 0
	count, n := readUvarint(blob, off)
	if n <= 0 {
		return nil, nil, errors.New("binmap: read tensor count")
	}
	off += n

	tensors := make([]Tensor, 0, count)
	names := make([]string, 0, count)
	for i := uint64(0); i < count; i++ {
		nameLen, n := readUvarint(blob, off)
		if n <= 0 {
			return nil, nil, fmt.Errorf("binmap: read name len for tensor %d", i)
		}
		off += n
		if off+int(nameLen) > len(blob) {
			return nil, nil, fmt.Errorf("binmap: truncated name for tensor %d", i)
		}
		name := string(blob[off : off+int(nameLen)])
		off += int(nameLen)

		if off >= len(blob) {
			return nil, nil, fmt.Errorf("binmap: truncated dtype for %q", name)
		}
		dtype := dtypeString(blob[off])
		off++

		layerLen, n := readUvarint(blob, off)
		if n <= 0 {
			return nil, nil, fmt.Errorf("binmap: read layer len for %q", name)
		}
		off += n
		layer := ""
		if layerLen > 0 {
			if off+int(layerLen) > len(blob) {
				return nil, nil, fmt.Errorf("binmap: truncated layer for %q", name)
			}
			layer = string(blob[off : off+int(layerLen)])
			off += int(layerLen)
		}

		scaleCount, n := readUvarint(blob, off)
		if n <= 0 {
			return nil, nil, fmt.Errorf("binmap: read scale count for %q", name)
		}
		off += n
		scales := make([]float32, scaleCount)
		for i := uint64(0); i < scaleCount; i++ {
			if off+4 > len(blob) {
				return nil, nil, fmt.Errorf("binmap: truncated scale %d for %q", i, name)
			}
			scales[i] = math.Float32frombits(binary.LittleEndian.Uint32(blob[off:]))
			off += 4
		}

		shapeLen, n := readUvarint(blob, off)
		if n <= 0 {
			return nil, nil, fmt.Errorf("binmap: read shape len for %q", name)
		}
		off += n
		shape := make([]int64, shapeLen)
		for j := uint64(0); j < shapeLen; j++ {
			d, n := readUvarint(blob, off)
			if n <= 0 {
				return nil, nil, fmt.Errorf("binmap: read shape dim for %q", name)
			}
			off += n
			shape[j] = int64(d)
		}

		if off+8 > len(blob) {
			return nil, nil, fmt.Errorf("binmap: truncated data offset for %q", name)
		}
		dataOffset := binary.LittleEndian.Uint64(blob[off:])
		off += 8

		if off+8 > len(blob) {
			return nil, nil, fmt.Errorf("binmap: truncated data len for %q", name)
		}
		dataLen := binary.LittleEndian.Uint64(blob[off:])
		off += 8

		tensors = append(tensors, Tensor{
			Name:   name,
			Shape:  shape,
			DType:  dtype,
			Layer:  layer,
			Scale:  scaleFrom(scales),
			Scales: scales,
			Offset: dataOffset,
			Len:    dataLen,
		})
		names = append(names, name)
	}

	sort.Strings(names)
	sort.Slice(tensors, func(i, j int) bool { return tensors[i].Name < tensors[j].Name })

	return tensors, names, nil
}

func dtypeString(v byte) string {
	switch v {
	case dtypeF32:
		return "F32"
	case dtypeINT8:
		return "INT8"
	case dtypeINT4:
		return "INT4"
	default:
		return "UNKNOWN"
	}
}

// scaleFrom returns the first scale if per-tensor, or 0 if per-channel.
// Per-channel scales are accessed via Tensor.Scales.
func scaleFrom(scales []float32) float32 {
	if len(scales) > 0 {
		return scales[0]
	}
	return 1.0
}

func readUvarint(b []byte, off int) (uint64, int) {
	var v uint64
	var shift uint
	for i := off; i < len(b); i++ {
		bb := b[i]
		if bb < 0x80 {
			return v | uint64(bb)<<shift, i - off + 1
		}
		v |= uint64(bb&0x7f) << shift
		shift += 7
		if shift > 63 {
			return 0, 0
		}
	}
	return 0, 0
}

func decodeTensor(raw []byte, t *Tensor) ([]float32, error) {
	n, err := ElemCount(t.Shape)
	if err != nil {
		return nil, err
	}

	// scaleFor returns the quantization scale for element index i.
	// Per-channel: element i maps to output row i / inner for 2D, or i for 1D.
	inner := int64(1)
	if len(t.Shape) > 1 {
		inner = t.Shape[len(t.Shape)-1]
	}
	scaleFor := func(i int64) float32 {
		if len(t.Scales) > 0 {
			row := i / inner
			if row >= int64(len(t.Scales)) {
				row = int64(len(t.Scales) - 1)
			}
			return t.Scales[row]
		}
		return t.Scale
	}

	switch t.DType {
	case "F32":
		if int64(len(raw)) < n*4 {
			return nil, fmt.Errorf("binmap: %q F32 data too short", t.Name)
		}
		out := make([]float32, n)
		for i := range out {
			out[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[i*4:]))
		}
		return out, nil
	case "INT8":
		if int64(len(raw)) < n {
			return nil, fmt.Errorf("binmap: %q INT8 data too short", t.Name)
		}
		out := make([]float32, n)
		for i := range out {
			out[i] = float32(int8(raw[i])) * scaleFor(int64(i))
		}
		return out, nil
	case "INT4":
		if int64(len(raw)) < (n+1)/2 {
			return nil, fmt.Errorf("binmap: %q INT4 data too short", t.Name)
		}
		out := make([]float32, n)
		for i := int64(0); i < n; i++ {
			b := raw[i/2]
			var nib byte
			if i%2 == 0 {
				nib = b >> 4
			} else {
				nib = b & 0x0f
			}
			out[i] = float32(int(nib)-8) * scaleFor(i)
		}
		return out, nil
	default:
		return nil, fmt.Errorf("binmap: %q unsupported dtype %q", t.Name, t.DType)
	}
}

// ElemCount returns the total element count for a shape.
func ElemCount(shape []int64) (int64, error) {
	var total int64 = 1
	for _, d := range shape {
		if d < 0 {
			return 0, fmt.Errorf("negative dimension %d", d)
		}
		if d == 0 {
			return 0, nil
		}
		if total > (1<<62)/d {
			return 0, fmt.Errorf("shape %v overflows element count", shape)
		}
		total *= d
	}
	return total, nil
}

// MetaPrefix names tensors that hold string metadata instead of weight data.
// binmap is tensor-native, so non-tensor payloads (tokenizer JSON, model
// config, voice entry meanings) are stored as F32 byte tensors under
// __meta__/<key>, where each float32 value holds one byte (0-255, exact in
// float32) and the raw bytes decode as UTF-8.
const MetaPrefix = "__meta__/"

// MetaName builds the reserved tensor name for a metadata key.
func MetaName(key string) string {
	return MetaPrefix + key
}

// IsMeta reports whether name is a reserved metadata tensor.
func IsMeta(name string) bool {
	return strings.HasPrefix(name, MetaPrefix)
}

// MetaString decodes a reserved __meta__/<key> F32 byte tensor as its UTF-8
// string value. Each float32 value holds one byte (0-255). Returns an error
// when the tensor is not F32 or missing.
func (f *File) MetaString(name string) (string, error) {
	t := f.Tensor(name)
	if t == nil {
		return "", fmt.Errorf("binmap: meta tensor %q not found", name)
	}
	if t.DType != "F32" {
		return "", fmt.Errorf("binmap: meta tensor %q has dtype %q, want F32", name, t.DType)
	}
	vals, err := f.Float32(name)
	if err != nil {
		return "", err
	}
	out := make([]byte, len(vals))
	for i, v := range vals {
		out[i] = byte(v)
	}
	return string(out), nil
}

// MetaBytes returns the raw bytes of a reserved __meta__/<key> tensor.
func (f *File) MetaBytes(name string) ([]byte, error) {
	t := f.Tensor(name)
	if t == nil {
		return nil, fmt.Errorf("binmap: meta tensor %q not found", name)
	}
	if t.DType != "F32" {
		return nil, fmt.Errorf("binmap: meta tensor %q has dtype %q, want F32", name, t.DType)
	}
	vals, err := f.Float32(name)
	if err != nil {
		return nil, err
	}
	out := make([]byte, len(vals))
	for i, v := range vals {
		out[i] = byte(v)
	}
	return out, nil
}

type QTensor struct {
	Name   string
	Shape  []int64
	DType  string    // "F32", "INT8", "INT4"
	Layer  string    // logical layer/group name; empty when not layered
	Scale  float32   // per-tensor scale (set when len(Scales)==0)
	Scales []float32 // per-channel scales (one per output row)
	Values []float32
}

// CreateBytes serializes tensors to a binmap byte slice (wasm-safe).
// Offsets in the index are relative to the blob start (everything after the
// "\n\n" header separator), so you can mmap the file, skip the header, and
// index tensors directly into the blob.
func CreateBytes(comment string, tensors []QTensor) ([]byte, error) {
	sorted := make([]QTensor, len(tensors))
	copy(sorted, tensors)
	sort.Slice(sorted, func(i, j int) bool { return sorted[i].Name < sorted[j].Name })

	// Build data section first so we know data offsets and sizes.
	dataBuf := make([]byte, 0, 1<<20)
	dataLens := make([]uint64, len(sorted))
	allScales := make([][]float32, len(sorted))
	dtypes := make([]string, len(sorted))
	layers := make([]string, len(sorted))
	shapes := make([][]int64, len(sorted))
	names := make([]string, len(sorted))

	for i, t := range sorted {
		names[i] = t.Name
		layers[i] = t.Layer
		shapes[i] = t.Shape
		dtypes[i] = t.DType

		raw, scaleList, err := encodeValues(t)
		if err != nil {
			return nil, fmt.Errorf("binmap: encode %q: %w", t.Name, err)
		}
		dataBuf = append(dataBuf, raw...)
		dataLens[i] = uint64(len(raw))
		allScales[i] = scaleList
	}

	// Compute index section size (deterministic with fixed 8-byte offsets).
	idxSize := putUvarintSize(uint64(len(sorted)))
	for i := range sorted {
		idxSize += putUvarintSize(uint64(len(names[i]))) + len(names[i])
		idxSize += 1                                                       // dtype
		idxSize += putUvarintSize(uint64(len(layers[i]))) + len(layers[i]) // layer
		idxSize += putUvarintSize(uint64(len(allScales[i])))               // scale count
		for range allScales[i] {
			idxSize += 4 // each scale float32
		}
		idxSize += putUvarintSize(uint64(len(shapes[i])))
		for _, d := range shapes[i] {
			idxSize += putUvarintSize(uint64(d))
		}
		idxSize += 8 // dataOffset (uint64 LE, blob-relative)
		idxSize += 8 // dataLen (uint64 LE)
	}

	// Write index section with blob-relative offsets.
	idxBuf := make([]byte, 0, idxSize)
	idxBuf = putUvarint(idxBuf, uint64(len(sorted)))
	dataBase := uint64(idxSize) // data starts right after index within blob
	for i := range sorted {
		idxBuf = putUvarint(idxBuf, uint64(len(names[i])))
		idxBuf = append(idxBuf, names[i]...)
		idxBuf = append(idxBuf, byte(dtypeCode(dtypes[i])))
		idxBuf = putUvarint(idxBuf, uint64(len(layers[i])))
		idxBuf = append(idxBuf, layers[i]...)
		idxBuf = putUvarint(idxBuf, uint64(len(allScales[i])))
		for _, s := range allScales[i] {
			idxBuf = binary.LittleEndian.AppendUint32(idxBuf, math.Float32bits(s))
		}
		idxBuf = putUvarint(idxBuf, uint64(len(shapes[i])))
		for _, d := range shapes[i] {
			idxBuf = putUvarint(idxBuf, uint64(d))
		}
		// dataOffset is blob-relative: dataBase + offset within dataBuf.
		dataOff := dataBase
		for j := 0; j < i; j++ {
			dataOff += dataLens[j]
		}
		idxBuf = binary.LittleEndian.AppendUint64(idxBuf, dataOff)
		idxBuf = binary.LittleEndian.AppendUint64(idxBuf, dataLens[i])
	}

	blob := append(idxBuf, dataBuf...)

	// Text header.
	header := fmt.Sprintf("TENSOR: %.1f\n%s\n\n", version, comment)
	out := make([]byte, 0, len(header)+len(blob))
	out = append(out, header...)
	out = append(out, blob...)
	return out, nil
}

// putUvarintSize returns the number of bytes putUvarint would write for v.
func putUvarintSize(v uint64) int {
	n := 1
	for v >= 0x80 {
		v >>= 7
		n++
	}
	return n
}

// Create writes a binmap file to disk.
func Create(path, comment string, tensors []QTensor) error {
	data, err := CreateBytes(comment, tensors)
	if err != nil {
		return err
	}
	return os.WriteFile(path, data, 0o644)
}

func dtypeCode(dt string) byte {
	switch dt {
	case "F32":
		return dtypeF32
	case "INT8":
		return dtypeINT8
	case "INT4":
		return dtypeINT4
	default:
		panic(fmt.Sprintf("binmap: unknown dtype %q", dt))
	}
}

func encodeValues(t QTensor) ([]byte, []float32, error) {
	n, err := ElemCount(t.Shape)
	if err != nil {
		return nil, nil, err
	}
	if int64(len(t.Values)) != n {
		return nil, nil, fmt.Errorf("binmap: %q has %d values, shape expects %d", t.Name, len(t.Values), n)
	}

	// inner = size of the last dimension (elements per output row for 2D).
	inner := int64(1)
	if len(t.Shape) > 1 {
		inner = t.Shape[len(t.Shape)-1]
	}
	nChannels := n / inner
	if nChannels == 0 {
		nChannels = 1
	}

	switch t.DType {
	case "F32":
		out := make([]byte, n*4)
		for i, v := range t.Values {
			binary.LittleEndian.PutUint32(out[i*4:], math.Float32bits(v))
		}
		return out, []float32{1.0}, nil
	case "INT8":
		scales := make([]float32, nChannels)
		for c := int64(0); c < nChannels; c++ {
			var maxAbs float32
			for i := c * inner; i < (c+1)*inner && i < n; i++ {
				if a := float32(math.Abs(float64(t.Values[i]))); a > maxAbs {
					maxAbs = a
				}
			}
			if maxAbs > 0 {
				scales[c] = maxAbs / 127.0
			} else {
				scales[c] = 1.0
			}
		}
		out := make([]byte, n)
		for i, v := range t.Values {
			s := scales[int64(i)/inner]
			q := int(math.Round(float64(v) / float64(s)))
			if q > 127 {
				q = 127
			}
			if q < -128 {
				q = -128
			}
			out[i] = byte(q)
		}
		return out, scales, nil
	case "INT4":
		scales := make([]float32, nChannels)
		for c := int64(0); c < nChannels; c++ {
			var maxAbs float32
			for i := c * inner; i < (c+1)*inner && i < n; i++ {
				if a := float32(math.Abs(float64(t.Values[i]))); a > maxAbs {
					maxAbs = a
				}
			}
			if maxAbs > 0 {
				scales[c] = maxAbs / 7.0
			} else {
				scales[c] = 1.0
			}
		}
		out := make([]byte, (n+1)/2)
		for i, v := range t.Values {
			s := scales[int64(i)/inner]
			q := int(math.Round(float64(v) / float64(s)))
			if q > 7 {
				q = 7
			}
			if q < -8 {
				q = -8
			}
			biased := byte(q + 8)
			if i%2 == 0 {
				out[i/2] |= biased << 4
			} else {
				out[i/2] |= biased
			}
		}
		return out, scales, nil
	default:
		return nil, nil, fmt.Errorf("binmap: unknown dtype %q", t.DType)
	}
}

func putUvarint(buf []byte, v uint64) []byte {
	for v >= 0x80 {
		buf = append(buf, byte(v)|0x80)
		v >>= 7
	}
	buf = append(buf, byte(v))
	return buf
}

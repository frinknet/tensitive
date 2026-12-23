package binmap

import (
	"bytes"
	"math"
	"testing"
)

func TestCreateOpenRoundTrip(t *testing.T) {
	tensors := []QTensor{
		{Name: "layer1.weight", Shape: []int64{2, 3}, DType: "F32", Values: []float32{0.1, 0.2, 0.3, 0.4, 0.5, 0.6}},
		{Name: "layer1.bias", Shape: []int64{3}, DType: "INT8", Values: []float32{1.0, -2.0, 3.0}},
		{Name: "layer2.weight", Shape: []int64{4}, DType: "INT4", Values: []float32{1.5, -2.5, 3.5, -4.5}},
		{Name: "empty", Shape: []int64{0}, DType: "F32", Values: []float32{}},
		// 2D per-channel: [2 out, 4 in]
		{Name: "fc.weight", Shape: []int64{2, 4}, DType: "INT8", Values: []float32{
			1.0, 2.0, 3.0, 4.0, // row 0
			-10.0, -20.0, -30.0, -40.0, // row 1 (different scale)
		}},
	}

	data, err := CreateBytes("round-trip test comment", tensors)
	if err != nil {
		t.Fatalf("CreateBytes: %v", err)
	}

	// Verify header structure
	if !bytes.HasPrefix(data, []byte("TENSOR: 1.0\n")) {
		t.Fatalf("bad header start: %q", data[:20])
	}
	sep := bytes.Index(data, []byte("\n\n"))
	if sep < 0 {
		t.Fatal("no header/blob separator")
	}

	f, err := Open(data)
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	defer f.Close()

	if f.Type() != "TENSOR" {
		t.Fatalf("Type=%q want TENSOR", f.Type())
	}
	if f.Version() != 1.0 {
		t.Fatalf("Version=%f want 1.0", f.Version())
	}
	if f.Comment() != "round-trip test comment" {
		t.Fatalf("Comment=%q want round-trip test comment", f.Comment())
	}

	wantNames := []string{"empty", "fc.weight", "layer1.bias", "layer1.weight", "layer2.weight"}
	gotNames := f.Names()
	for i, n := range wantNames {
		if gotNames[i] != n {
			t.Fatalf("Names[%d]=%q want %q", i, gotNames[i], n)
		}
	}

	// Verify each tensor round-trips
	for _, tt := range tensors {
		if !f.Has(tt.Name) {
			t.Fatalf("missing tensor %q", tt.Name)
		}
		td := f.Tensor(tt.Name)
		if td.DType != tt.DType {
			t.Fatalf("%s DType=%q want %q", tt.Name, td.DType, tt.DType)
		}
		if len(td.Shape) != len(tt.Shape) {
			t.Fatalf("%s shape len %d want %d", tt.Name, len(td.Shape), len(tt.Shape))
		}
		for i, d := range tt.Shape {
			if td.Shape[i] != d {
				t.Fatalf("%s shape[%d]=%d want %d", tt.Name, i, td.Shape[i], d)
			}
		}
		// Per-channel scales for 2D INT8
		if tt.Name == "fc.weight" {
			if len(td.Scales) != 2 {
				t.Fatalf("fc.weight scales=%d want 2", len(td.Scales))
			}
		}
		vals, err := f.Float32(tt.Name)
		if err != nil {
			t.Fatalf("%s Float32: %v", tt.Name, err)
		}
		if len(vals) != len(tt.Values) {
			t.Fatalf("%s got %d values want %d", tt.Name, len(vals), len(tt.Values))
		}
		tol := 0.01
		if tt.DType == "INT4" {
			tol = 0.5
		}
		if tt.DType == "INT8" && len(tt.Shape) == 2 {
			tol = 0.5 // per-channel quantization error
		}
		for i, v := range tt.Values {
			if math.Abs(float64(vals[i]-v)) > tol {
				t.Fatalf("%s vals[%d]=%f want %f", tt.Name, i, vals[i], v)
			}
		}
	}
}

func TestOpenFileNotFound(t *testing.T) {
	_, err := OpenFile("/nonexistent/path.binmap")
	if err == nil {
		t.Fatal("expected error for missing file")
	}
}

func TestNoSeparator(t *testing.T) {
	_, err := Open([]byte("no header here"))
	if err == nil {
		t.Fatal("expected error for missing separator")
	}
}

func TestLayers(t *testing.T) {
	tensors := []QTensor{
		{Name: "layers.0.attn.w", Shape: []int64{2, 2}, DType: "F32", Layer: "layers.0", Values: []float32{1, 2, 3, 4}},
		{Name: "layers.0.mlp.w", Shape: []int64{2}, DType: "F32", Layer: "layers.0", Values: []float32{5, 6}},
		{Name: "layers.1.attn.w", Shape: []int64{2, 2}, DType: "F32", Layer: "layers.1", Values: []float32{7, 8, 9, 10}},
		{Name: "unlayered.bias", Shape: []int64{2}, DType: "F32", Values: []float32{11, 12}},
	}

	data, err := CreateBytes("layered archive", tensors)
	if err != nil {
		t.Fatalf("CreateBytes: %v", err)
	}

	f, err := Open(data)
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	defer f.Close()

	wantLayers := []string{"layers.0", "layers.1"}
	if got := f.Layers(); !slicesEqual(got, wantLayers) {
		t.Fatalf("Layers=%v want %v", got, wantLayers)
	}

	l0 := f.TensorsByLayer("layers.0")
	if len(l0) != 2 {
		t.Fatalf("TensorsByLayer(layers.0)=%d want 2", len(l0))
	}
	l1 := f.TensorsByLayer("layers.1")
	if len(l1) != 1 || l1[0].Name != "layers.1.attn.w" {
		t.Fatalf("TensorsByLayer(layers.1)=%v want [layers.1.attn.w]", l1)
	}
	// Unlayered tensor still reachable by name.
	if f.Tensor("unlayered.bias") == nil {
		t.Fatal("unlayered.bias missing")
	}
	// Non-existent layer yields nil.
	if got := f.TensorsByLayer("missing"); got != nil {
		t.Fatalf("TensorsByLayer(missing)=%v want nil", got)
	}
}

func slicesEqual(a, b []string) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

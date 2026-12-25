package safetensors

import (
	"math"
	"os"
	"path/filepath"
	"testing"
)

func makeTensor(name string, data []float32, shape []int64) SafetensorsTensor {
	return SafetensorsTensor{Name: name, Data: data, Shape: shape}
}

func roundTrip(t *testing.T, tensors []SafetensorsTensor, metadata map[string]string) {
	var err error
	var data []byte
	if metadata != nil {
		data, err = EncodeTensorsWithMetadata(tensors, metadata)
	} else {
		data, err = EncodeTensors(tensors)
	}
	if err != nil {
		t.Fatalf("EncodeTensors: %v", err)
	}

	store, err := OpenStoreFromBytes(data, StoreOptions{})
	if err != nil {
		t.Fatalf("OpenStoreFromBytes: %v", err)
	}
	defer store.Close()

	names := store.Names()
	if len(names) != len(tensors) {
		t.Fatalf("got %d names, want %d: %v", len(names), len(tensors), names)
	}

	for _, ts := range tensors {
		got, err := store.Tensor(ts.Name)
		if err != nil {
			t.Fatalf("store.Tensor(%q): %v", ts.Name, err)
		}
		if len(got.Data) != len(ts.Data) {
			t.Fatalf("tensor %q: got %d elements, want %d", ts.Name, len(got.Data), len(ts.Data))
		}
		for i := range ts.Data {
			if got.Data[i] != ts.Data[i] {
				t.Fatalf("tensor %q[%d]: got %v, want %v", ts.Name, i, got.Data[i], ts.Data[i])
			}
		}
		if len(got.Shape) != len(ts.Shape) {
			t.Fatalf("tensor %q: shape rank %d, want %d", ts.Name, len(got.Shape), len(ts.Shape))
		}
		for i := range ts.Shape {
			if got.Shape[i] != ts.Shape[i] {
				t.Fatalf("tensor %q: shape[%d]=%d, want %d", ts.Name, i, got.Shape[i], ts.Shape[i])
			}
		}
	}

	if metadata != nil {
		md := store.Metadata()
		if md == nil {
			t.Fatal("expected non-nil metadata")
		}
		for k, v := range metadata {
			if got, ok := md[k]; !ok || got != v {
				t.Fatalf("metadata %q: got %v (%v), want %v", k, got, ok, v)
			}
		}
	}
}

func TestEncodeDecodeRoundTrip(t *testing.T) {
	tensors := []SafetensorsTensor{
		makeTensor("a.weight", []float32{1, 2, 3, 4}, []int64{2, 2}),
		makeTensor("b.bias", []float32{0.5, -0.5}, []int64{2}),
		makeTensor("c.scalar", []float32{3.14}, []int64{1}),
	}
	roundTrip(t, tensors, nil)
}

func TestEncodeDecodeWithMetadata(t *testing.T) {
	tensors := []SafetensorsTensor{
		makeTensor("x", []float32{1, 2}, []int64{2}),
	}
	metadata := map[string]string{"model": "pocket-tts", "version": "1.0"}
	roundTrip(t, tensors, metadata)
}

func TestEncodeEmptyFails(t *testing.T) {
	if _, err := EncodeTensors(nil); err == nil {
		t.Fatal("expected error for empty tensors")
	}
	if _, err := EncodeTensors([]SafetensorsTensor{}); err == nil {
		t.Fatal("expected error for empty slice")
	}
}

func TestEncodeDuplicateNameFails(t *testing.T) {
	tensors := []SafetensorsTensor{
		makeTensor("x", []float32{1}, []int64{1}),
		makeTensor("x", []float32{2}, []int64{1}),
	}
	if _, err := EncodeTensors(tensors); err == nil {
		t.Fatal("expected error for duplicate tensor name")
	}
}

func TestEncodeEmptyNameFails(t *testing.T) {
	tensors := []SafetensorsTensor{
		makeTensor("", []float32{1}, []int64{1}),
	}
	if _, err := EncodeTensors(tensors); err == nil {
		t.Fatal("expected error for empty tensor name")
	}
}

func TestEncodeDataLengthMismatchFails(t *testing.T) {
	tensors := []SafetensorsTensor{
		makeTensor("x", []float32{1, 2, 3}, []int64{2}), // shape says 2, data has 3
	}
	if _, err := EncodeTensors(tensors); err == nil {
		t.Fatal("expected error for data/shape length mismatch")
	}
}

func TestEncodeI64(t *testing.T) {
	tensors := []SafetensorsTensor{
		{Name: "ids", DType: "I64", Data: []float32{1, 2, 3}, Shape: []int64{3}},
	}
	data, err := EncodeTensors(tensors)
	if err != nil {
		t.Fatalf("EncodeTensors(I64): %v", err)
	}

	store, err := OpenStoreFromBytes(data, StoreOptions{})
	if err != nil {
		t.Fatalf("OpenStoreFromBytes: %v", err)
	}
	defer store.Close()

	got, err := store.Tensor("ids")
	if err != nil {
		t.Fatalf("store.Tensor(ids): %v", err)
	}
	for i, v := range []float32{1, 2, 3} {
		if got.Data[i] != v {
			t.Fatalf("got[%d]=%v, want %v", i, got.Data[i], v)
		}
	}
}

func TestLoadFirstTensorFromBytes(t *testing.T) {
	tensors := []SafetensorsTensor{
		makeTensor("first", []float32{10, 20}, []int64{2}),
		makeTensor("second", []float32{30, 40}, []int64{2}),
	}
	data, err := EncodeTensors(tensors)
	if err != nil {
		t.Fatalf("EncodeTensors: %v", err)
	}

	got, err := LoadFirstTensorFromBytes(data)
	if err != nil {
		t.Fatalf("LoadFirstTensorFromBytes: %v", err)
	}
	if got.Name != "first" {
		t.Fatalf("got name %q, want %q", got.Name, "first")
	}
	if len(got.Data) != 2 || got.Data[0] != 10 || got.Data[1] != 20 {
		t.Fatalf("got data %v, want [10 20]", got.Data)
	}
}

func TestLoadFirstTensorEmptyFails(t *testing.T) {
	if _, err := LoadFirstTensorFromBytes([]byte{}); err == nil {
		t.Fatal("expected error for empty data")
	}
}

func TestWriteReadFileRoundTrip(t *testing.T) {
	tensors := []SafetensorsTensor{
		makeTensor("w", []float32{1, 2, 3, 4, 5, 6}, []int64{2, 3}),
	}
	tmp := t.TempDir()
	path := filepath.Join(tmp, "model.safetensors")

	if err := WriteFile(path, tensors); err != nil {
		t.Fatalf("WriteFile: %v", err)
	}

	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("ReadFile: %v", err)
	}

	store, err := OpenStoreFromBytes(data, StoreOptions{})
	if err != nil {
		t.Fatalf("OpenStoreFromBytes: %v", err)
	}
	defer store.Close()

	got, err := store.Tensor("w")
	if err != nil {
		t.Fatalf("store.Tensor(w): %v", err)
	}
	for i := range tensors[0].Data {
		if got.Data[i] != tensors[0].Data[i] {
			t.Fatalf("got[%d]=%v, want %v", i, got.Data[i], tensors[0].Data[i])
		}
	}
}

func TestOpenStoreFileRoundTrip(t *testing.T) {
	tensors := []SafetensorsTensor{
		makeTensor("w", []float32{1, 2, 3, 4, 5, 6}, []int64{2, 3}),
	}
	tmp := t.TempDir()
	path := filepath.Join(tmp, "model.safetensors")

	if err := WriteFile(path, tensors); err != nil {
		t.Fatalf("WriteFile: %v", err)
	}

	store, err := OpenStore(path, StoreOptions{})
	if err != nil {
		t.Fatalf("OpenStore: %v", err)
	}
	defer store.Close()

	got, err := store.Tensor("w")
	if err != nil {
		t.Fatalf("store.Tensor(w): %v", err)
	}
	for i := range tensors[0].Data {
		if got.Data[i] != tensors[0].Data[i] {
			t.Fatalf("got[%d]=%v, want %v", i, got.Data[i], tensors[0].Data[i])
		}
	}
}

func TestOpenStoreMissingFileFails(t *testing.T) {
	if _, err := OpenStore("/nonexistent/model.safetensors", StoreOptions{}); err == nil {
		t.Fatal("expected error for missing file")
	}
}



func TestKeyMapper(t *testing.T) {
	tensors := []SafetensorsTensor{
		makeTensor("old.name.weight", []float32{1, 2}, []int64{2}),
	}
	data, err := EncodeTensors(tensors)
	if err != nil {
		t.Fatalf("EncodeTensors: %v", err)
	}

	store, err := OpenStoreFromBytes(data, StoreOptions{
		KeyMapper: func(name string) (string, bool) {
			return "remapped." + name, true
		},
	})
	if err != nil {
		t.Fatalf("OpenStoreFromBytes with mapper: %v", err)
	}
	defer store.Close()

	names := store.Names()
	if len(names) != 1 || names[0] != "remapped.old.name.weight" {
		t.Fatalf("got names %v, want [remapped.old.name.weight]", names)
	}
}

func TestKeyMapperReject(t *testing.T) {
	tensors := []SafetensorsTensor{
		makeTensor("keep.me", []float32{1}, []int64{1}),
		makeTensor("drop.me", []float32{2}, []int64{1}),
	}
	data, err := EncodeTensors(tensors)
	if err != nil {
		t.Fatalf("EncodeTensors: %v", err)
	}

	store, err := OpenStoreFromBytes(data, StoreOptions{
		KeyMapper: func(name string) (string, bool) {
			return name, name == "keep.me"
		},
		RemapMode: RemapLenient,
	})
	if err != nil {
		t.Fatalf("OpenStoreFromBytes: %v", err)
	}
	defer store.Close()

	names := store.Names()
	if len(names) != 1 || names[0] != "keep.me" {
		t.Fatalf("got names %v, want [keep.me]", names)
	}
}

func TestEncodeNaN(t *testing.T) {
	tensors := []SafetensorsTensor{
		makeTensor("nan", []float32{float32(math.NaN())}, []int64{1}),
	}
	data, err := EncodeTensors(tensors)
	if err != nil {
		t.Fatalf("EncodeTensors(NaN): %v", err)
	}

	store, err := OpenStoreFromBytes(data, StoreOptions{})
	if err != nil {
		t.Fatalf("OpenStoreFromBytes: %v", err)
	}
	defer store.Close()

	got, err := store.Tensor("nan")
	if err != nil {
		t.Fatalf("store.Tensor(nan): %v", err)
	}
	if !math.IsNaN(float64(got.Data[0])) {
		t.Fatal("got data should be NaN")
	}
}

func TestStoreTensorMissing(t *testing.T) {
	tensors := []SafetensorsTensor{
		makeTensor("a", []float32{1}, []int64{1}),
	}
	data, err := EncodeTensors(tensors)
	if err != nil {
		t.Fatalf("EncodeTensors: %v", err)
	}

	store, err := OpenStoreFromBytes(data, StoreOptions{})
	if err != nil {
		t.Fatalf("OpenStoreFromBytes: %v", err)
	}
	defer store.Close()

	if _, err := store.Tensor("nonexistent"); err == nil {
		t.Fatal("expected error for missing tensor")
	}
}

func TestDtypeUppercase(t *testing.T) {
	tensors := []SafetensorsTensor{
		{Name: "x", DType: "f32", Data: []float32{1, 2}, Shape: []int64{2}},
	}
	data, err := EncodeTensors(tensors)
	if err != nil {
		t.Fatalf("EncodeTensors(lowercase f32): %v", err)
	}

	store, err := OpenStoreFromBytes(data, StoreOptions{})
	if err != nil {
		t.Fatalf("OpenStoreFromBytes: %v", err)
	}
	defer store.Close()

	got, err := store.Tensor("x")
	if err != nil {
		t.Fatalf("store.Tensor(x): %v", err)
	}
	if got.Data[0] != 1 || got.Data[1] != 2 {
		t.Fatalf("got %v, want [1 2]", got.Data)
	}
}

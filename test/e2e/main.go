package main

import (
	"fmt"
	"math"
	"os"

	"github.com/frinknet/tensitive/pkg/binmap"
	"github.com/frinknet/tensitive/pkg/safetensors"
	"github.com/frinknet/tensitive/pkg/tensor"
)

func check(err error, msg string) {
	if err != nil {
		fmt.Fprintf(os.Stderr, "E2E FAIL: %s: %v\n", msg, err)
		os.Exit(1)
	}
}

func closeEnough(a, b float32, tol float64) bool {
	return math.Abs(float64(a-b)) <= tol
}

func main() {
	fmt.Println("=== e2e: tensor ops round-trip ===")
	// Create a tensor, run a chain of ops, verify results.
	x, err := tensor.NewTensor([]float32{1, 2, 3, 4, 5, 6}, []int64{2, 3})
	check(err, "NewTensor")
	y, err := tensor.Mean(x)
	check(err, "Mean")
	got := y.Data()
	want := []float32{2, 5}
	for i := range want {
		if !closeEnough(got[i], want[i], 1e-4) {
			fmt.Fprintf(os.Stderr, "E2E FAIL: Mean[%d]=%v, want %v\n", i, got[i], want[i])
			os.Exit(1)
		}
	}
	fmt.Println("  Mean ok:", got)

	// Softmax along dim 1: each row sums to 1.
	s, err := tensor.Softmax(x, 1)
	check(err, "Softmax")
	sd := s.Data()
	for row := 0; row < 2; row++ {
		var rsum float32
		for col := 0; col < 3; col++ {
			rsum += sd[row*3+col]
		}
		if !closeEnough(rsum, 1, 1e-4) {
			fmt.Fprintf(os.Stderr, "E2E FAIL: Softmax row %d sum=%v, want 1\n", row, rsum)
			os.Exit(1)
		}
	}
	fmt.Println("  Softmax row sums ok")

	// LayerNorm row 0 -> mean ~0, variance ~1.
	ln, err := tensor.LayerNorm(x, nil, nil, 1e-5)
	check(err, "LayerNorm")
	lnd := ln.Data()
	// Row 0: [1, 2, 3] -> normalized should have mean ~0
	r0mean := (lnd[0] + lnd[1] + lnd[2]) / 3
	if !closeEnough(r0mean, 0, 1e-4) {
		fmt.Fprintf(os.Stderr, "E2E FAIL: LayerNorm row0 mean=%v, want ~0\n", r0mean)
		os.Exit(1)
	}
	// Row 1: [4, 5, 6] -> normalized should have mean ~0
	r1mean := (lnd[3] + lnd[4] + lnd[5]) / 3
	if !closeEnough(r1mean, 0, 1e-4) {
		fmt.Fprintf(os.Stderr, "E2E FAIL: LayerNorm row1 mean=%v, want ~0\n", r1mean)
		os.Exit(1)
	}
	fmt.Println("  LayerNorm row means ~0 ok:", lnd[:6])

	fmt.Println("=== e2e: quantization round-trip ===")
	data := []float32{-3, -1.5, 0, 1.5, 3, 7, -7, 100}
	q, scale, err := tensor.QuantizeSymmetric(data)
	check(err, "QuantizeSymmetric")
	dq := tensor.DequantizeSymmetric(q, scale)
	for i := range data {
		tol := float64(scale/2 + 1e-4)
		if !closeEnough(dq[i], data[i], tol) {
			fmt.Fprintf(os.Stderr, "E2E FAIL: Q%d round-trip out=%v, want %v (scale=%v)\n", i, dq[i], data[i], scale)
			os.Exit(1)
		}
	}
	fmt.Println("  QuantizeSymmetric round-trip ok, scale=", scale)

	// INT4 block-packed round-trip.
	blocks, scales, err := tensor.QuantizeSymmetricINT4(data, tensor.Q4BlockSize)
	check(err, "QuantizeSymmetricINT4")
	dq4, err := tensor.DequantizeINT4(blocks, scales, tensor.Q4BlockSize)
	check(err, "DequantizeINT4")
	nBlocks := (len(data) + tensor.Q4BlockSize - 1) / tensor.Q4BlockSize
	if len(dq4) != nBlocks*tensor.Q4BlockSize {
		fmt.Fprintf(os.Stderr, "E2E FAIL: INT4 out len=%d, want %d\n", len(dq4), nBlocks*tensor.Q4BlockSize)
		os.Exit(1)
	}
	for nb := 0; nb < nBlocks; nb++ {
		s := tensor.DecodeFP16([]uint16{scales[nb]})[0]
		for i := 0; i < tensor.Q4BlockSize; i++ {
			idx := nb*tensor.Q4BlockSize + i
			tol := float64(s/2 + 1e-4)
			if idx < len(data) {
				if !closeEnough(dq4[idx], data[idx], tol) {
					fmt.Fprintf(os.Stderr, "E2E FAIL: INT4 block%d idx%d out=%v, want %v\n", nb, idx, dq4[idx], data[idx])
					os.Exit(1)
				}
			} else if dq4[idx] != 0 {
				fmt.Fprintf(os.Stderr, "E2E FAIL: INT4 tail idx%d=%v, want 0\n", idx, dq4[idx])
				os.Exit(1)
			}
		}
	}
	fmt.Println("  INT4 block-pack round-trip ok, blocks=", len(blocks), "scales=", len(scales))

	fmt.Println("=== e2e: FFT round-trip ===")
	sig := []float32{1, 2, 3, 4, 3, 2, 1, 0}
	X := tensor.FFT(sig)
	if len(X) != 8 {
		fmt.Fprintf(os.Stderr, "E2E FAIL: FFT len=%d, want 8\n", len(X))
		os.Exit(1)
	}
	rec := tensor.IFFT(X)
	for i := range sig {
		if !closeEnough(rec[i], sig[i], 1e-3) {
			fmt.Fprintf(os.Stderr, "E2E FAIL: FFT/IFFT[%d]=%v, want %v\n", i, rec[i], sig[i])
			os.Exit(1)
		}
	}
	mag := tensor.FFTMag(sig)
	if len(mag) != 8 {
		fmt.Fprintf(os.Stderr, "E2E FAIL: FFTMag len=%d, want 8\n", len(mag))
		os.Exit(1)
	}
	fmt.Println("  FFT/IFFT round-trip ok, mag[0]=", mag[0])

	fmt.Println("=== e2e: safetensors encode/decode round-trip ===")
	st := []safetensors.SafetensorsTensor{
		{Name: "layer1.weight", Data: []float32{1, 2, 3, 4}, Shape: []int64{2, 2}},
		{Name: "layer1.bias", Data: []float32{0.5, -0.5}, Shape: []int64{2}},
	}
	sfData, err := safetensors.EncodeTensors(st)
	check(err, "EncodeTensors")
	store, err := safetensors.OpenStoreFromBytes(sfData, safetensors.StoreOptions{})
	check(err, "OpenStoreFromBytes")
	w, err := store.Tensor("layer1.weight")
	check(err, "store.Tensor(layer1.weight)")
	if len(w.Data) != 4 || w.Data[0] != 1 || w.Data[3] != 4 {
		fmt.Fprintf(os.Stderr, "E2E FAIL: safetensors weight data=%v\n", w.Data)
		os.Exit(1)
	}
	fmt.Println("  safetensors round-trip ok, names=", store.Names())

	fmt.Println("=== e2e: binmap QTensor lifecycle ===")
	qt := []binmap.QTensor{
		{Name: "qt.weight", Shape: []int64{2, 2}, DType: "F32", Scale: 1.0, Values: []float32{1, 2, 3, 4}},
	}
	tmp := os.TempDir()
	binmapPath := tmp + "/e2e_test.binmap"
	if err := binmap.Create(binmapPath, "e2e round-trip", qt); err != nil {
		check(err, "binmap.Create")
	}
	f, err := binmap.OpenFile(binmapPath)
	check(err, "binmap.OpenFile")
	defer f.Close()
	gotNames := f.Names()
	if len(gotNames) != 1 || gotNames[0] != "qt.weight" {
		fmt.Fprintf(os.Stderr, "E2E FAIL: binmap names=%v, want [qt.weight]\n", gotNames)
		os.Exit(1)
	}
	vals, err := f.Float32("qt.weight")
	check(err, "binmap.Float32(qt.weight)")
	if len(vals) != 4 || vals[0] != 1 || vals[3] != 4 {
		fmt.Fprintf(os.Stderr, "E2E FAIL: binmap weight data=%v\n", vals)
		os.Exit(1)
	}
	fmt.Println("  binmap round-trip ok, names=", gotNames)

	fmt.Println("=== e2e: all passed ===")
}

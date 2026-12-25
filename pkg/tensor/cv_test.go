package tensor

import (
	"math"
	"testing"
)

func TestColorConvertRGB2BGR(t *testing.T) {
	x := NewOwned([]float32{
		1, 2, 3, // pixel 0: R=1,G=2,B=3
		4, 5, 6, // pixel 1: R=4,G=5,B=6
	}, []int64{1, 1, 2, 3})

	out, err := ColorConvert(x, RGB, BGR)
	if err != nil {
		t.Fatalf("ColorConvert RGB->BGR: %v", err)
	}
	data := out.RawData()
	// pixel 0: B=3,G=2,R=1 -> [3,2,1]
	if data[0] != 3 || data[1] != 2 || data[2] != 1 {
		t.Fatalf("pixel0=%v, want [3 2 1]", data[:3])
	}
	// pixel 1: B=6,G=5,R=4 -> [6,5,4]
	if data[3] != 6 || data[4] != 5 || data[5] != 4 {
		t.Fatalf("pixel1=%v, want [6 5 4]", data[3:6])
	}
}

func TestColorConvertBGR2RGB(t *testing.T) {
	x := NewOwned([]float32{
		3, 2, 1, // pixel 0: B=3,G=2,R=1
		6, 5, 4, // pixel 1: B=6,G=5,R=4
	}, []int64{1, 1, 2, 3})

	out, err := ColorConvert(x, BGR, RGB)
	if err != nil {
		t.Fatalf("ColorConvert BGR->RGB: %v", err)
	}
	data := out.RawData()
	if data[0] != 1 || data[1] != 2 || data[2] != 3 {
		t.Fatalf("pixel0=%v, want [1 2 3]", data[:3])
	}
	if data[3] != 4 || data[4] != 5 || data[5] != 6 {
		t.Fatalf("pixel1=%v, want [4 5 6]", data[3:6])
	}
}

func TestColorConvertRGB2Gray(t *testing.T) {
	x := NewOwned([]float32{
		1, 2, 3, // R=1,G=2,B=3
	}, []int64{1, 1, 1, 3})

	out, err := ColorConvert(x, RGB, Grayscale)
	if err != nil {
		t.Fatalf("ColorConvert RGB->Grayscale: %v", err)
	}
	data := out.RawData()
	// 0.299*1 + 0.587*2 + 0.114*3 = 0.299 + 1.174 + 0.342 = 1.815
	exp := 0.299*1 + 0.587*2 + 0.114*3
	if math.Abs(float64(data[0])-exp) > 1e-4 {
		t.Fatalf("data[0]=%v, want %v", data[0], exp)
	}
}

func TestColorConvertGray2RGB(t *testing.T) {
	x := NewOwned([]float32{
		5, // single gray pixel
	}, []int64{1, 1, 1, 1})

	out, err := ColorConvert(x, Grayscale, RGB)
	if err != nil {
		t.Fatalf("ColorConvert Grayscale->RGB: %v", err)
	}
	data := out.RawData()
	if data[0] != 5 || data[1] != 5 || data[2] != 5 {
		t.Fatalf("data=%v, want [5 5 5]", data[:3])
	}
}

func TestColorConvertRGB2HSV(t *testing.T) {
	// Red pixel: R=1,G=0,B=0 -> H=0,S=1,V=1
	x := NewOwned([]float32{1, 0, 0}, []int64{1, 1, 1, 3})
	out, err := ColorConvert(x, RGB, HSV)
	if err != nil {
		t.Fatalf("ColorConvert RGB->HSV: %v", err)
	}
	data := out.RawData()
	if math.Abs(float64(data[0])) > 1e-4 || math.Abs(float64(data[1]-1)) > 1e-4 || math.Abs(float64(data[2]-1)) > 1e-4 {
		t.Fatalf("data=%v, want [0 1 1]", data[:3])
	}
}

func TestColorConvertHSV2RGB(t *testing.T) {
	// H=0,S=1,V=1 -> R=1,G=0,B=0
	x := NewOwned([]float32{0, 1, 1}, []int64{1, 1, 1, 3})
	out, err := ColorConvert(x, HSV, RGB)
	if err != nil {
		t.Fatalf("ColorConvert HSV->RGB: %v", err)
	}
	data := out.RawData()
	if math.Abs(float64(data[0]-1)) > 1e-4 || math.Abs(float64(data[1])) > 1e-4 || math.Abs(float64(data[2])) > 1e-4 {
		t.Fatalf("data=%v, want [1 0 0]", data[:3])
	}
}

func TestColorConvertRGB2YCbCr(t *testing.T) {
	// R=1,G=1,B=1 -> Y=1,Cb=128,Cr=128
	x := NewOwned([]float32{1, 1, 1}, []int64{1, 1, 1, 3})
	out, err := ColorConvert(x, RGB, YCbCr)
	if err != nil {
		t.Fatalf("ColorConvert RGB->YCbCr: %v", err)
	}
	data := out.RawData()
	if math.Abs(float64(data[0]-1)) > 1e-4 || math.Abs(float64(data[1]-128)) > 1e-4 || math.Abs(float64(data[2]-128)) > 1e-4 {
		t.Fatalf("data=%v, want [1 128 128]", data[:3])
	}
}

func TestColorConvertErrors(t *testing.T) {
	if _, err := ColorConvert(nil, RGB, BGR); err == nil {
		t.Fatal("expected error for nil x")
	}
	rank3 := NewOwned([]float32{1, 2, 3}, []int64{3})
	if _, err := ColorConvert(rank3, RGB, BGR); err == nil {
		t.Fatal("expected error for rank 3 input")
	}
	// Wrong channel count for RGB
	x := NewOwned([]float32{1, 2}, []int64{1, 1, 1, 2})
	if _, err := ColorConvert(x, RGB, BGR); err == nil {
		t.Fatal("expected error for wrong channel count")
	}
	// Unsupported conversion
	x = NewOwned([]float32{1, 2, 3}, []int64{1, 1, 1, 3})
	if _, err := ColorConvert(x, Grayscale, YCbCr); err == nil {
		t.Fatal("expected error for unsupported Grayscale->YCbCr")
	}
}

func TestNMSBasic(t *testing.T) {
	dets := []Detection{
		{X1: 0, Y1: 0, X2: 10, Y2: 10, Score: 0.9, Class: 0},
		{X1: 1, Y1: 1, X2: 11, Y2: 11, Score: 0.8, Class: 0},       // overlaps with 0
		{X1: 100, Y1: 100, X2: 110, Y2: 110, Score: 0.7, Class: 0}, // far away
		{X1: 0, Y1: 0, X2: 10, Y2: 10, Score: 0.6, Class: 1},       // same box, diff class
	}
	keep := NMS(dets, 0.5)
	// Box 0 (score 0.9) keeps; box 1 suppressed (IoU>0.5); box 2 kept; box 3 kept (diff class)
	if len(keep) != 3 {
		t.Fatalf("len(keep)=%d, want 3", len(keep))
	}
}

func TestNMSDifferentClasses(t *testing.T) {
	dets := []Detection{
		{X1: 0, Y1: 0, X2: 10, Y2: 10, Score: 0.9, Class: 0},
		{X1: 1, Y1: 1, X2: 11, Y2: 11, Score: 0.8, Class: 1}, // overlaps but diff class -> keep both
	}
	keep := NMS(dets, 0.5)
	if len(keep) != 2 {
		t.Fatalf("len(keep)=%d, want 2 (different classes)", len(keep))
	}
}

func TestNMSLowIoU(t *testing.T) {
	dets := []Detection{
		{X1: 0, Y1: 0, X2: 10, Y2: 10, Score: 0.9, Class: 0},
		{X1: 20, Y1: 20, X2: 30, Y2: 30, Score: 0.8, Class: 0}, // no overlap
	}
	keep := NMS(dets, 0.5)
	if len(keep) != 2 {
		t.Fatalf("len(keep)=%d, want 2 (no overlap)", len(keep))
	}
}

func TestArgsort(t *testing.T) {
	vals := []float32{3, 1, 2}
	idx := Argsort(vals)
	if len(idx) != 3 || idx[0] != 1 || idx[1] != 2 || idx[2] != 0 {
		t.Fatalf("idx=%v, want [1 2 0]", idx)
	}
}

func TestRadixSort(t *testing.T) {
	vals := []float32{3, -1, 2, 0, -5, 4}
	RadixSort(vals)
	exp := []float32{-5, -1, 0, 2, 3, 4}
	for i := range vals {
		if vals[i] != exp[i] {
			t.Fatalf("vals[%d]=%v, want %v", i, vals[i], exp[i])
		}
	}
}

func TestRadixSortEmpty(t *testing.T) {
	vals := []float32{}
	RadixSort(vals)
	if len(vals) != 0 {
		t.Fatalf("vals=%v, want empty", vals)
	}
}

func TestQuaternionToRotMat(t *testing.T) {
	// Identity quaternion [1,0,0,0] -> identity matrix
	m, err := QuaternionToRotMat([]float32{1, 0, 0, 0})
	if err != nil {
		t.Fatalf("QuaternionToRotMat: %v", err)
	}
	exp := []float32{1, 0, 0, 0, 1, 0, 0, 0, 1}
	for i := range m {
		if math.Abs(float64(m[i]-exp[i])) > 1e-4 {
			t.Fatalf("m[%d]=%v, want %v", i, m[i], exp[i])
		}
	}
}

func TestQuaternionToRotMatErrors(t *testing.T) {
	if _, err := QuaternionToRotMat([]float32{1, 0, 0}); err == nil {
		t.Fatal("expected error for 3-component quaternion")
	}
	if _, err := QuaternionToRotMat([]float32{0, 0, 0, 0}); err == nil {
		t.Fatal("expected error for zero quaternion")
	}
}

func TestCovariance3D(t *testing.T) {
	// Two points: [0,0,0] and [2,2,2] -> mean [1,1,1], cov = [[1,1,1],[1,1,1],[1,1,1]]
	pts := []float32{0, 0, 0, 2, 2, 2}
	m, err := Covariance3D(pts)
	if err != nil {
		t.Fatalf("Covariance3D: %v", err)
	}
	exp := []float32{1, 1, 1, 1, 1, 1, 1, 1, 1}
	for i := range m {
		if math.Abs(float64(m[i]-exp[i])) > 1e-4 {
			t.Fatalf("m[%d]=%v, want %v", i, m[i], exp[i])
		}
	}
}

func TestCovariance3DErrors(t *testing.T) {
	if _, err := Covariance3D([]float32{}); err == nil {
		t.Fatal("expected error for empty points")
	}
	if _, err := Covariance3D([]float32{1, 2}); err == nil {
		t.Fatal("expected error for incomplete point")
	}
}

func TestOpticalFlowWarp(t *testing.T) {
	// 1x1 image with value 5, zero flow -> output should be 5
	img := NewOwned([]float32{5}, []int64{1, 1, 1, 1})
	flow := NewOwned([]float32{0, 0}, []int64{1, 1, 1, 2})
	out, err := OpticalFlowWarp(img, flow)
	if err != nil {
		t.Fatalf("OpticalFlowWarp: %v", err)
	}
	if out.RawData()[0] != 5 {
		t.Fatalf("out=%v, want 5", out.RawData()[0])
	}
}

func TestOpticalFlowWarpErrors(t *testing.T) {
	if _, err := OpticalFlowWarp(nil, nil); err == nil {
		t.Fatal("expected error for nil img and flow")
	}
	img := NewOwned([]float32{1}, []int64{1, 1, 1, 1})
	badFlow := NewOwned([]float32{0, 0, 0}, []int64{1, 1, 1, 3})
	if _, err := OpticalFlowWarp(img, badFlow); err == nil {
		t.Fatal("expected error for flow with wrong channels")
	}
}

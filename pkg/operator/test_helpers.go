package operator

import (
	"math"
	"testing"

	"github.com/frinknet/tensitive/pkg/tensor"
)

func mustTensor(t *testing.T, data []float32, shape []int64) *tensor.Tensor {
	t.Helper()
	tt, err := tensor.NewTensor(data, shape)
	if err != nil {
		t.Fatalf("tensor.NewTensor: %v", err)
	}
	return tt
}

func closeEnough(a, b float32, tol float64) bool {
	d := math.Abs(float64(a - b))
	return d <= tol
}

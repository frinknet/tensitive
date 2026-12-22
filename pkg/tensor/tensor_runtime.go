package tensor

import (
	"runtime"
	"sync"
	"sync/atomic"
)

// workers controls goroutine parallelism for tensor math kernels such as
// Linear and MatMul. Values <= 1 disable parallel execution.
//
// Default: min(4, GOMAXPROCS). The autoregressive loop is batch-1 with
// tiny hidden dims, so more than ~4 workers mostly adds synchronization
// latency on small GEMMs; kernels below their FMA threshold stay
// sequential regardless. Callers can override with SetWorkers.
var workers = newDefaultWorkers()

func newDefaultWorkers() *atomic.Int32 {
	w := new(atomic.Int32)
	n := runtime.GOMAXPROCS(0)
	if n > 4 {
		n = 4
	}
	if n < 1 {
		n = 1
	}
	w.Store(int32(n))

	return w
}

// SetWorkers sets the maximum number of goroutines used by tensor kernels.
// n <= 1 disables kernel parallelism.
func SetTensorWorkers(n int) {
	const maxInt32 = int(^uint32(0) >> 1)

	if n < 1 {
		n = 1
	}

	if n > maxInt32 {
		n = maxInt32
	}

	workers.Store(int32(n))
}

func getWorkers() int {
	n := int(workers.Load())
	if n < 1 {
		return 1
	}

	return n
}

// Workers returns the currently configured tensor-kernel worker count.
func TensorWorkersCount() int {
	return getWorkers()
}

// ParallelRange splits the range [0, n) into chunks and runs fn(lo, hi)
// concurrently. When workers <= 1 the call is sequential.
func ParallelRange(n, workers int, fn func(lo, hi int)) {
	if workers <= 1 || n <= 1 {
		fn(0, n)
		return
	}
	if workers > n {
		workers = n
	}
	var wg sync.WaitGroup
	chunk := (n + workers - 1) / workers
	for lo := 0; lo < n; lo += chunk {
		hi := lo + chunk
		if hi > n {
			hi = n
		}
		wg.Add(1)
		go func(lo, hi int) {
			defer wg.Done()
			fn(lo, hi)
		}(lo, hi)
	}
	wg.Wait()
}

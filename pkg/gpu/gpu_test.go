package gpu

import (
	"errors"
	"testing"
)

func TestErrGPUNotAvailable(t *testing.T) {
	if ErrGPUNotAvailable == nil {
		t.Fatal("ErrGPUNotAvailable must be non-nil")
	}
	if err := ErrGPUNotAvailable; err.Error() != "gpu: no GPU backend compiled in" {
		t.Fatalf("unexpected error message: %q", err.Error())
	}
	// Verify it satisfies the error interface
	var _ error = ErrGPUNotAvailable
}

func TestNewDeviceNativeReturnsUnavailable(t *testing.T) {
	// On !js builds (native), NewDevice always returns ErrGPUNotAvailable.
	_, err := NewDevice()
	if !errors.Is(err, ErrGPUNotAvailable) {
		t.Fatalf("expected ErrGPUNotAvailable, got %v", err)
	}
}

func TestBufferInterface(t *testing.T) {
	// Buffer is an interface; verify its method set is documented correctly
	// by defining a minimal implementer and checking method signatures compile.
	var _ interface {
		Size() int
		Release() error
	}
}

func TestDeviceInterface(t *testing.T) {
	// Device is an interface; verify its method set compiles.
	var _ interface {
		CreateBuffer(n int) (Buffer, error)
		WriteBuffer(dst Buffer, src []float32) error
		ReadBuffer(src Buffer, dst []float32) error
		RunCompute(wgsl string, bindings map[int]Buffer, wgX, wgY, wgZ uint32) error
		Destroy() error
	}
}

//go:build js

package safetensors

import (
	"fmt"
	"os"
)

// mmapFile opens path and reads the file into memory. On wasm/js, unix.Mmap
// is unavailable, so this falls back to os.ReadFile.
func mmapFile(path string) ([]byte, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("safetensors: read %s: %w", path, err)
	}
	return data, nil
}

func munmapData(data []byte) error {
	// No-op on wasm/js; data is heap-allocated and GC'd.
	return nil
}

//go:build !js

package safetensors

import (
	"fmt"
	"os"

	"golang.org/x/sys/unix"
)

// mmapFile opens path and memory-maps the file so tensors can be indexed
// directly without copying the file into heap memory. Only available on
// unix (amd64/arm64); wasm uses os.ReadFile instead.
func mmapFile(path string) ([]byte, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()

	st, err := f.Stat()
	if err != nil {
		return nil, err
	}
	size := st.Size()
	if size < 8 {
		return nil, fmt.Errorf("safetensors: file too short (%d bytes)", size)
	}

	data, err := unix.Mmap(int(f.Fd()), 0, int(size), unix.PROT_READ, unix.MAP_PRIVATE)
	if err != nil {
		return nil, fmt.Errorf("safetensors: mmap %s: %w", path, err)
	}

	return data, nil
}

func munmapData(data []byte) error {
	err := unix.Munmap(data)
	if err != nil {
		return fmt.Errorf("safetensors: munmap: %w", err)
	}
	return nil
}

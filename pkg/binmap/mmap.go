//go:build !js

package binmap

import (
	"fmt"
	"os"

	"golang.org/x/sys/unix"
)

// OpenMmap opens path and memory-maps the file so tensors can be indexed
// directly without copying the file into heap memory. Only available on
// unix (amd64/arm64); wasm uses Open() with []byte instead.
func OpenMmap(path string) (*File, error) {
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
	if size < 10 {
		return nil, fmt.Errorf("binmap: file too short (%d bytes)", size)
	}

	data, err := unix.Mmap(int(f.Fd()), 0, int(size), unix.PROT_READ, unix.MAP_PRIVATE)
	if err != nil {
		return nil, fmt.Errorf("binmap: mmap %s: %w", path, err)
	}

	f2, err := Open(data)
	if err != nil {
		unix.Munmap(data)
		return nil, err
	}
	f2.mmap = data
	return f2, nil
}

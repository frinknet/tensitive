//go:build js

package gpu

import (
	"errors"
	"fmt"
	"runtime"
	"sync"
	"unsafe"

	"github.com/frinknet/tensitive/pkg/unjail"
)

// jsDevice is the WASM backend. It talks to navigator.gpu through the
// js(p, l, ...args) jailbreak import exposed by www/loadWASM.js.
//
// JS object references (GPUDevice, GPUBuffer, etc.) are kept on the JS side
// in a Map keyed by uint32 IDs. Go only holds the IDs and passes them back
// in subsequent jailbreak calls.
//
// Read results come back through scratchBuf, a pinned slice whose backing
// array lives in WASM linear memory. JS writes result bytes there; Go reads
// them back. Go's GC is non-moving, so the pointer stays valid for the
// life of the package.
type jsDevice struct {
	mu      sync.Mutex
	nextID  uint32
	buffers map[uint32]int // id -> size in float32 elements
	active  bool
}

// scratchBuf is pinned in WASM linear memory. JS writes read-back results
// here; Go reads them out.
var scratchBuf []byte
var scratchPtr uint32

func init() {
	scratchBuf = make([]byte, 65536)
	scratchPtr = uint32(uintptr(unsafe.Pointer(&scratchBuf[0])))
	runtime.KeepAlive(scratchBuf)
}

// jailbreak evaluates jsSrc in the JS context with this bound to the WASM
// instance. It is fire-and-forget; errors surface on the next operation.
func jailbreak(jsSrc string) {
	unjail.Jailbreak(jsSrc)
}

// NewDevice creates a WASM GPU device by initializing navigator.gpu through
// the jailbreak import.
func NewDevice() (Device, error) {
	d := &jsDevice{
		buffers: make(map[uint32]int),
	}

	jsSrc := `
	const mem = this.exports.memory.buffer;
	(async () => {
	  const gpu = globalThis.navigator?.gpu;
	  if (!gpu) { globalThis.__tensitiveError = 'navigator.gpu not available'; return; }
	  const adapter = await gpu.requestAdapter();
	  if (!adapter) { globalThis.__tensitiveError = 'no WebGPU adapter'; return; }
	  const device = await adapter.requestDevice();
	  globalThis.__tensitiveGPU = device;
	  globalThis.__tensitiveBuffers = new Map();
	  globalThis.__tensitiveError = null;
	})();
	`
	jailbreak(jsSrc)

	d.active = true
	return d, nil
}

func (d *jsDevice) CreateBuffer(n int) (Buffer, error) {
	if n <= 0 {
		return nil, fmt.Errorf("gpu: buffer size must be > 0, got %d", n)
	}
	d.mu.Lock()
	id := d.nextID
	d.nextID++
	d.buffers[id] = n
	d.mu.Unlock()

	jsSrc := fmt.Sprintf(`
	const mem = this.exports.memory.buffer;
	(async () => {
	  const device = globalThis.__tensitiveGPU;
	  if (!device) { globalThis.__tensitiveError = 'no GPU device'; return; }
	  const buffer = device.createBuffer({
	    size: %d,
	    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST
	  });
	  globalThis.__tensitiveBuffers.set(%d, buffer);
	  globalThis.__tensitiveError = null;
	})();
	`, n*4, id)
	jailbreak(jsSrc)

	return &jsBuffer{id: id, size: n}, nil
}

func (d *jsDevice) WriteBuffer(dst Buffer, data []float32) error {
	b, ok := dst.(*jsBuffer)
	if !ok {
		return errors.New("gpu: buffer not created by this device")
	}
	if len(data) > b.size {
		return fmt.Errorf("gpu: source %d elements larger than buffer %d", len(data), b.size)
	}

	// Copy float32 data into scratchBuf as little-endian bytes.
	for i, v := range data {
		u := float32Bits(v)
		scratchBuf[i*4] = byte(u)
		scratchBuf[i*4+1] = byte(u >> 8)
		scratchBuf[i*4+2] = byte(u >> 16)
		scratchBuf[i*4+3] = byte(u >> 24)
	}

	jsSrc := fmt.Sprintf(`
	const mem = this.exports.memory.buffer;
	(async () => {
	  const device = globalThis.__tensitiveGPU;
	  if (!device) { globalThis.__tensitiveError = 'no GPU device'; return; }
	  const buffer = globalThis.__tensitiveBuffers.get(%d);
	  const srcBytes = new Uint8Array(mem, %d, %d);
	  device.queue.writeBuffer(buffer, 0, srcBytes);
	  globalThis.__tensitiveError = null;
	})();
	`, b.id, scratchPtr, len(data)*4)
	jailbreak(jsSrc)

	return nil
}

func (d *jsDevice) ReadBuffer(src Buffer, data []float32) error {
	b, ok := src.(*jsBuffer)
	if !ok {
		return errors.New("gpu: buffer not created by this device")
	}
	if len(data) > b.size {
		return fmt.Errorf("gpu: destination %d elements larger than buffer %d", len(data), b.size)
	}

	byteSize := len(data) * 4
	jsSrc := fmt.Sprintf(`
	const mem = this.exports.memory.buffer;
	(async () => {
	  const device = globalThis.__tensitiveGPU;
	  if (!device) { globalThis.__tensitiveError = 'no GPU device'; return; }
	  const buffer = globalThis.__tensitiveBuffers.get(%d);
	  const readback = await device.queue.readBuffer(buffer, 0, %d);
	  new Uint8Array(mem, %d, %d).set(readback);
	  globalThis.__tensitiveError = null;
	})();
	`, b.id, byteSize, scratchPtr, byteSize)
	jailbreak(jsSrc)

	for i := 0; i < len(data); i++ {
		u := uint32(scratchBuf[i*4]) |
			uint32(scratchBuf[i*4+1])<<8 |
			uint32(scratchBuf[i*4+2])<<16 |
			uint32(scratchBuf[i*4+3])<<24
		data[i] = float32FromBits(u)
	}
	return nil
}

func (d *jsDevice) RunCompute(wgsl string, bindings map[int]Buffer, wgX, wgY, wgZ uint32) error {
	if !d.active {
		return errors.New("gpu: device not active")
	}

	bindArgs := ""
	for i, buf := range bindings {
		b, ok := buf.(*jsBuffer)
		if !ok {
			return fmt.Errorf("gpu: binding %d not created by this device", i)
		}
		if bindArgs != "" {
			bindArgs += ","
		}
		bindArgs += fmt.Sprintf("%d: globalThis.__tensitiveBuffers.get(%d)", i, b.id)
	}

	jsSrc := fmt.Sprintf(`
	const mem = this.exports.memory.buffer;
	(async () => {
	  const device = globalThis.__tensitiveGPU;
	  if (!device) { globalThis.__tensitiveError = 'no GPU device'; return; }
	  const shader = device.createShaderModule({ code: %q });
	  const pipeline = device.createComputePipeline({
	    layout: 'auto',
	    compute: { module: shader, entryPoint: 'main' }
	  });
	  const bindings = { %s };
	  const bindGroup = device.createBindGroup({
	    layout: pipeline.getBindGroupLayout(0),
	    entries: Object.entries(bindings).map(([slot, buffer]) => ({
	      binding: parseInt(slot),
	      resource: { buffer }
	    }))
	  });
	  const commandEncoder = device.createCommandEncoder();
	  const pass = commandEncoder.beginComputePass();
	  pass.setPipeline(pipeline);
	  pass.setBindGroup(0, bindGroup);
	  pass.dispatchWorkgroups(%d, %d, %d);
	  pass.end();
	  device.queue.submit([commandEncoder.finish()]);
	  globalThis.__tensitiveError = null;
	})();
	`, wgsl, bindArgs, wgX, wgY, wgZ)
	jailbreak(jsSrc)

	return nil
}

func (d *jsDevice) Destroy() error {
	d.mu.Lock()
	defer d.mu.Unlock()
	for id := range d.buffers {
		delete(d.buffers, id)
	}
	d.active = false
	return nil
}

type jsBuffer struct {
	id   uint32
	size int
}

func (b *jsBuffer) Size() int {
	return b.size
}

func (b *jsBuffer) Release() error {
	return nil
}

// float32Bits returns the IEEE 754 binary representation of f.
func float32Bits(f float32) uint32 {
	return *(*uint32)(unsafe.Pointer(&f))
}

// float32FromBits returns the float32 corresponding to the IEEE 754 binary
// representation b.
func float32FromBits(b uint32) float32 {
	return *(*float32)(unsafe.Pointer(&b))
}

var _ Device = (*jsDevice)(nil)
var _ Buffer = (*jsBuffer)(nil)

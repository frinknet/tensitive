//go:build js

// Package unjail provides the WASM jailbreak escape hatch: Go code running
// inside WASM calls `js(ptr, len)` — an env import exposed verbatim by
// www/loadWASM.js (jaclibc pattern) — to eval JS source stored in WASM
// linear memory. No syscall/js, no wasm_exec.js, no globalThis.
package unjail

import (
	"runtime"
	"unsafe"
)

//go:wasmimport env js
func wasmJS(ptr, len uint32)

// Jailbreak copies src into Go memory (WASM linear memory) and calls
// js(ptr, len), which evals the source with the WASM instance as `this`.
func Jailbreak(src string) {
	buf := append([]byte(src), 0)
	ptr := uint32(uintptr(unsafe.Pointer(&buf[0])))
	length := uint32(len(buf))
	runtime.KeepAlive(buf)
	wasmJS(ptr, length)
}

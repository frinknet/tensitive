#!/bin/sh
# test/e2e.sh — end-to-end tests for tensitive
# Run with: sh test/e2e.sh
#
# Exercises real workflows (tensor ops, quant round-trips, FFT, safetensors,
# binmap lifecycle) across every build variant: default, -tags nogpu,
# -tags nocpu.
set -e

CACHE=/mod
export GOCACHE=/mod/gocache

run_e2e() {
	tag="$1"
	shift
	echo "=== e2e: build tag '$tag' ==="
	if [ "$tag" = "default" ]; then
		timeout 120 docker run --rm -v "$PWD":/src -w /src -v caddy-sf-mod:/mod -e GOCACHE=/mod/gocache \
			golang:1.22-alpine go run ./test/e2e/
	else
		timeout 120 docker run --rm -v "$PWD":/src -w /src -v caddy-sf-mod:/mod -e GOCACHE=/mod/gocache \
			golang:1.22-alpine go run -tags "$tag" ./test/e2e/
	fi
	echo "=== e2e: build tag '$tag' passed ==="
}

run_e2e default
run_e2e nogpu
run_e2e nocpu

echo "=== e2e: all build tags passed ==="

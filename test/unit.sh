#!/bin/sh
# test/unit.sh — unit tests for tensitive
# Run with: sh test/unit.sh
set -e

echo "=== unit: default build ==="
go build ./...
go test ./... -count=1

echo "=== unit: nogpu build ==="
go build -tags nogpu ./...
go test -tags nogpu ./... -count=1

echo "=== unit: nocpu build ==="
go build -tags nocpu ./...
echo "nocpu build ok (tests require GPU - skipped)"

echo "=== unit: all passed ==="

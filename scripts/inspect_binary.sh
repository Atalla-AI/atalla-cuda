#!/usr/bin/env bash
# Inspect a library WE built (do not run ldd on untrusted binaries).
set -euo pipefail
lib=$1
echo "== sha256";           sha256sum "$lib" | cut -d' ' -f1
echo "== device code";      cuobjdump --list-elf "$lib"
cuobjdump --list-elf "$lib" | grep -q 'sm_120\.' || { echo "no sm_120 code in $lib" >&2; exit 1; }
if cuobjdump --list-elf "$lib" | grep -o 'sm_[0-9a-z]*' | grep -qv '^sm_120$'; then
  echo "unexpected architectures in $lib" >&2; exit 1
fi
echo "== needed";           readelf -d "$lib" | grep -E 'NEEDED|RPATH|RUNPATH' || true
echo "== highest glibc";    { readelf -V "$lib" | grep -o 'GLIBC_[0-9.]*' | sort -uV | tail -1; } || true
echo "== highest glibcxx";  { readelf -V "$lib" | grep -o 'GLIBCXX_[0-9.]*' | sort -uV | tail -1; } || true
echo "== exported symbols"; nm -D --defined-only "$lib" | grep ' atalla_' || true

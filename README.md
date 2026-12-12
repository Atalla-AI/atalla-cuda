# atalla-cuda

Optional native kernels for [Atalla](https://github.com/Atalla-AI/atalla),
targeting NVIDIA Blackwell compute capability 12.0 (`sm_120`).

**Status: experimental.** The semantics are tested on the CPU through a host
reference that shares `include/atalla/core.h`. The CUDA kernels have **not been
run on a GPU** by this project. Compilation status is shown by the `build-sm120`
workflow; a compiled library is not a validated one.

| Operation | Contract |
| --- | --- |
| `atalla_row_fingerprint` | 64-bit hash per row over int32/64, uint32/64, float32/64 columns with Arrow validity bitmaps |
| `atalla_numeric_quality_scan` | counts of nulls, NaN, ±inf and out-of-range values |

## Encoding

Signed integers sign-extend to 64 bits. Floats widen to double; `-0.0` equals
`+0.0`; all NaNs are equal. A null is a distinct marker, not a value. Equal rows
give equal fingerprints; unequal rows may collide, so **compare the rows before
removing anything**.

## Memory and streams

Pointers are device memory owned by the caller; nothing is copied or retained.
`row_fingerprint` is asynchronous on the given stream. `numeric_quality_scan`
synchronizes the stream and returns a small host struct.

## Build and test

    python3.13 -m pytest                      # CPU only, needs g++
    scripts/preflight.py                      # compiler, driver, glibc
    scripts/build_sm120.sh                    # needs nvcc
    python3 scripts/package_artifact.py build-sm120/libatalla_cuda.so

On a CC 12.0 GPU with CuPy:

    export ATALLA_CUDA_LIBRARY=$PWD/build-sm120/libatalla_cuda.so
    ATALLA_GPU_TESTS=1 python3 -m pytest

## Which binary is this? (library identity)

`ATALLA_CUDA_LIBRARY` is read on every load, one handle is kept per resolved path, and a file that
changes on disk after it was loaded is refused (the old code would stay mapped). Earlier versions cached
the first library for the life of the process, so a rebuilt library could silently be ignored.
`atalla_cuda.library_info()` returns the file name, SHA-256 and ABI of the binary actually in use; quote it
with any test or benchmark result. Never overwrite a loaded library: build to a new path.

## Validating on a GPU (founder-run, opt-in)

    ATALLA_GPU_VALIDATION=1 ATALLA_CUDA_LIBRARY=$PWD/build-sm120/libatalla_cuda.so \
        python3 benchmarks/molab_validate_native.py --out native-validation

It runs CPU, native and cuDF roles in separate interpreters (RAPIDS and the native library never share a
process), checks exact count equality and "equal rows have equal fingerprints", and records p50/p95 with
explicit synchronization, memory and the library hash. It measures; it does not declare the library valid.
The roles `native` and `cudf` have **not** been run on a GPU yet.

### Same binary for build, smoke and correctness

The 2026-12-12 molab archive built one library (notebook 06) and tested a different one (notebook 07), so the
`sm_120` result stays **experimental**. To close that gap, run notebooks 06 and 07 of `atalla-notebooks` in one
session without rebuilding in between, then run its notebook 19 on both evidence files: it reports `SAME_BINARY` only
when the recorded library SHA-256 values *and* source commits are equal. A matching hash proves identical bytes, not a
reproducible or signed build; nothing here is a release until that evidence exists. Native CUDA is optional for the
Atalla alpha; the RAPIDS worker does not use this library.

## Portability

The required glibc is whatever the build host's toolchain pulls in; every
package records it. Builds from Debian 13 (glibc 2.41) must not be assumed to run
on Ubuntu 24.04 (glibc 2.39); build there, or in the CI job, for portability.
The wheel contains only Python bindings; no manylinux claim is made for the
native library.

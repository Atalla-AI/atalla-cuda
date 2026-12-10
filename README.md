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

## Portability

The required glibc is whatever the build host's toolchain pulls in; every
package records it. Builds from Debian 13 (glibc 2.41) must not be assumed to run
on Ubuntu 24.04 (glibc 2.39); build there, or in the CI job, for portability.
The wheel contains only Python bindings; no manylinux claim is made for the
native library.

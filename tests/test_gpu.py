"""Run ONLY on a compatible GPU:  ATALLA_GPU_TESTS=1 ATALLA_CUDA_LIBRARY=... pytest"""

import os

import pytest

if os.environ.get("ATALLA_GPU_TESTS") != "1":
    pytest.skip("GPU tests are opt-in (ATALLA_GPU_TESTS=1 on a CC 12.0 GPU)", allow_module_level=True)

import cupy

import atalla_cuda
from test_reference import build, fingerprints, library  # noqa: F401  host reference


@pytest.mark.parametrize("rows", [0, 1, 255, 256, 257, 1_000_003])
def test_fingerprint_matches_host(library, rows):  # noqa: F811
    values = [None if i % 11 == 0 else float(i % 97) for i in range(rows)]
    host = build(values, 5)
    device = cupy.asarray([0.0 if v is None else v for v in values], dtype=cupy.float64)
    bits = cupy.asarray(bytearray(host[1][1]), dtype=cupy.uint8)
    column = atalla_cuda.column_from_interface(device, validity=bits, length=rows)
    out = atalla_cuda.row_fingerprint([column], cupy.zeros(rows, dtype=cupy.uint64))
    cupy.cuda.get_current_stream().synchronize()
    assert out.get().tolist() == fingerprints(library, [host])


def test_scan_special_values_and_stream():
    values = cupy.asarray([float("nan"), float("inf"), float("-inf"), -1.0, 11.0, 5.0] * 100_000)
    stream = cupy.cuda.Stream()
    with stream:
        column = atalla_cuda.column_from_interface(values)
        result = atalla_cuda.numeric_quality_scan(column, 0, 10, stream=stream.ptr)
    assert result["rows"] == 600_000 and result["nans"] == 100_000
    assert result["below_minimum"] == 200_000 and result["above_maximum"] == 200_000

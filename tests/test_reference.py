"""CPU-only: compile the host reference with g++ and compare it with pure Python."""

import ctypes
import math
import random
import shutil
import struct
import subprocess
from pathlib import Path

import pytest

import atalla_cuda
from atalla_cuda import Column, Summary

ROOT = Path(__file__).resolve().parents[1]
MASK = (1 << 64) - 1
SEED, NULL, NAN = 0x9E3779B97F4A7C15, 0xD1B54A32D192ED03, 0x7FF8000000000000
CTYPE = {0: ctypes.c_int32, 1: ctypes.c_int64, 2: ctypes.c_uint32, 3: ctypes.c_uint64,
         4: ctypes.c_float, 5: ctypes.c_double}


@pytest.fixture(scope="module")
def library(tmp_path_factory):
    compiler = shutil.which("g++")
    if not compiler:
        pytest.skip("g++ is not installed")
    out = tmp_path_factory.mktemp("build") / "libref.so"
    subprocess.run([compiler, "-std=c++17", "-Wall", "-Wextra", "-Werror", "-fPIC", "-shared",
                    "-I", str(ROOT / "include"), str(ROOT / "cpu_reference/reference.cpp"), "-o", str(out)],
                   check=True)
    lib = ctypes.CDLL(str(out))
    lib.atalla_cpu_row_fingerprint.argtypes = [ctypes.POINTER(Column), ctypes.c_int32, ctypes.c_void_p]
    lib.atalla_cpu_numeric_quality_scan.argtypes = [
        ctypes.POINTER(Column), ctypes.c_double, ctypes.c_double, ctypes.POINTER(Summary)]
    return lib


def build(values, kind, offset=0, length=None):
    """values may contain None. Returns (Column, keepalive)."""
    data = (CTYPE[kind] * max(1, len(values)))(*[0 if v is None else v for v in values])
    bits = bytearray((len(values) + 7) // 8 or 1)
    for i, v in enumerate(values):
        if v is not None:
            bits[i // 8] |= 1 << (i % 8)
    bitmap = (ctypes.c_uint8 * len(bits))(*bits)
    rows = len(values) - offset if length is None else length
    column = Column(ctypes.addressof(data), ctypes.addressof(bitmap), offset, rows, kind)
    return column, (data, bitmap)


def mix(x):
    x ^= x >> 30
    x = x * 0xBF58476D1CE4E5B9 & MASK
    x ^= x >> 27
    x = x * 0x94D049BB133111EB & MASK
    return x ^ (x >> 31)


def word(value, kind):
    if kind <= 3:
        return value & MASK
    if kind == 4:
        value = ctypes.c_float(value).value
    if math.isnan(value):
        return NAN
    return 0 if value == 0 else struct.unpack("<Q", struct.pack("<d", value))[0]


def expected_fingerprint(row, kinds):
    h = SEED
    for k, (value, kind) in enumerate(zip(row, kinds)):
        part = NULL if value is None else mix((word(value, kind) + SEED) & MASK)
        h = mix((h * 0x100000001B3 + part + k) & MASK)
    return h


def fingerprints(library, columns):
    array = (Column * len(columns))(*[c for c, _ in columns])
    rows = columns[0][0].length
    out = (ctypes.c_uint64 * max(1, rows))()
    assert library.atalla_cpu_row_fingerprint(array, len(columns), out) == 0
    return list(out)[:rows]


def test_fingerprint_matches_independent_reference(library):
    rng = random.Random(0)
    generators = {
        0: lambda: rng.randrange(-2**31, 2**31), 1: lambda: rng.randrange(-2**63, 2**63),
        2: lambda: rng.randrange(2**32), 3: lambda: rng.randrange(2**64),
        4: lambda: rng.choice([0.0, -0.0, 1.5, float("nan"), float("inf"), rng.random()]),
        5: lambda: rng.choice([0.0, -0.0, float("nan"), float("-inf"), rng.random() * 1e12]),
    }
    kinds = list(generators)
    table = [[None if rng.random() < 0.15 else generators[k]() for _ in range(1000)] for k in kinds]
    got = fingerprints(library, [build(col, k) for col, k in zip(table, kinds)])
    assert got == [expected_fingerprint(row, kinds) for row in zip(*table)]


def test_null_zero_and_nan_rules(library):
    nan_payload = struct.unpack("<d", struct.pack("<Q", 0x7FF8000000000123))[0]
    got = fingerprints(library, [build([0.0, -0.0, None, float("nan"), nan_payload], 5)])
    assert got[0] == got[1] and got[3] == got[4] and len({got[0], got[2], got[3]}) == 3
    signed = fingerprints(library, [build([-1], 0)])
    assert signed == fingerprints(library, [build([-1], 1)])


def test_scan_counts_with_offset_and_range(library):
    values = [999, None, float("nan"), float("inf"), float("-inf"), -5.0, 5.0, 50.0]
    column, keep = build(values, 5, offset=1)
    summary = Summary()
    assert library.atalla_cpu_numeric_quality_scan(column, 0.0, 10.0, summary) == 0
    assert [getattr(summary, f) for f in atalla_cuda.SUMMARY_FIELDS] == [7, 1, 1, 1, 1, 2, 2]


def test_empty_large_and_invalid(library):
    assert fingerprints(library, [build([], 1)]) == []
    column, keep = build(list(range(100_001)), 1)
    summary = Summary()
    assert library.atalla_cpu_numeric_quality_scan(column, 0, 9, summary) == 0
    assert summary.rows == 100_001 and summary.above_maximum == 99_991
    assert library.atalla_cpu_numeric_quality_scan(column, 5, 1, summary) == 1
    for bad in (Column(None, None, 0, 4, 1), Column(column.data, None, -1, 4, 1),
                Column(column.data, None, 0, 2**62, 1), Column(column.data, None, 0, 4, 99)):
        assert library.atalla_cpu_numeric_quality_scan(bad, 0, 1, summary) == 1


class FakeArray:
    def __init__(self, shape, typestr, strides=None):
        self.__cuda_array_interface__ = {"shape": shape, "typestr": typestr, "strides": strides,
                                         "data": (4096, False)}


def test_binding_validation_without_gpu(monkeypatch):
    column = atalla_cuda.column_from_interface(FakeArray((10,), "<i8"), offset=2)
    assert (column.length, column.type) == (8, 1)
    for array, kwargs in ((FakeArray((2, 2), "<i8"), {}), (FakeArray((4,), "<i2"), {}),
                          (FakeArray((4,), "<i8", (16,)), {}), (FakeArray((4,), "<i8"), {"length": 5}),
                          (FakeArray((16,), "<i8"), {"validity": FakeArray((1,), "|u1")})):
        with pytest.raises(ValueError):
            atalla_cuda.column_from_interface(array, **kwargs)
    monkeypatch.setenv("ATALLA_CUDA_LIBRARY", "/nonexistent.so")
    with pytest.raises(atalla_cuda.AtallaCudaError, match="not found"):
        atalla_cuda.numeric_quality_scan(column)

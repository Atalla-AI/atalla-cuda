"""ctypes bindings. Importing this module loads no library and touches no GPU."""

import ctypes
import hashlib
import os
from pathlib import Path

__version__ = "0.1.0"
ABI_VERSION = 1
TYPES = {"<i4": 0, "<i8": 1, "<u4": 2, "<u8": 3, "<f4": 4, "<f8": 5}
SUMMARY_FIELDS = ("rows", "nulls", "nans", "positive_infinities", "negative_infinities",
                  "below_minimum", "above_maximum")


class Column(ctypes.Structure):
    _fields_ = [("data", ctypes.c_void_p), ("validity", ctypes.c_void_p),
                ("offset", ctypes.c_int64), ("length", ctypes.c_int64), ("type", ctypes.c_int32)]


class Summary(ctypes.Structure):
    _fields_ = [(name, ctypes.c_int64) for name in SUMMARY_FIELDS]


class AtallaCudaError(RuntimeError):
    pass


# One handle per resolved library path. A long-lived process (a notebook kernel, a test session)
# may be pointed at a rebuilt library; the first one loaded must never be reused silently.
_handles: dict[str, tuple[tuple, str, ctypes.CDLL]] = {}
_active: str | None = None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _stat_key(path: Path) -> tuple:
    status = path.stat()
    return (status.st_ino, status.st_size, status.st_mtime_ns)


def _load():
    """Return the library named by ATALLA_CUDA_LIBRARY (read on every call, not once)."""
    global _active
    configured = os.environ.get("ATALLA_CUDA_LIBRARY") or str(Path(__file__).with_name("libatalla_cuda.so"))
    path = Path(configured)
    if not path.is_file():
        raise AtallaCudaError(
            f"native library not found at {path}; build it and set ATALLA_CUDA_LIBRARY")
    resolved = path.resolve()
    key, known = _stat_key(resolved), _handles.get(str(resolved))
    if known is not None:
        if known[0] != key:
            if _sha256(resolved) != known[1]:
                raise AtallaCudaError(
                    f"{resolved.name} changed on disk after it was loaded; the old code stays mapped in "
                    "this process. Restart the process, or build to a new path.")
            _handles[str(resolved)] = (key, known[1], known[2])
        _active = str(resolved)
        return known[2]
    library = ctypes.CDLL(str(resolved))
    if library.atalla_abi_version() != ABI_VERSION:
        raise AtallaCudaError(
            f"native library ABI {library.atalla_abi_version()} does not match these bindings ({ABI_VERSION})")
    library.atalla_last_error.restype = ctypes.c_char_p
    library.atalla_row_fingerprint.argtypes = [
        ctypes.POINTER(Column), ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p]
    library.atalla_numeric_quality_scan.argtypes = [
        ctypes.POINTER(Column), ctypes.c_double, ctypes.c_double,
        ctypes.POINTER(Summary), ctypes.c_void_p]
    _handles[str(resolved)] = (key, _sha256(resolved), library)
    _active = str(resolved)
    return library


def library_info() -> dict:
    """Which binary is in use: file name, SHA-256 and ABI. For evidence; loads the library if needed."""
    _load()
    _, digest, _ = _handles[_active]
    return {"file": Path(_active).name, "sha256": digest, "abi_version": ABI_VERSION,
            "bindings_version": __version__}


def column_from_interface(array, validity=None, offset: int = 0, length: int | None = None) -> Column:
    """Describe a 1-D contiguous device array (no copy). The caller keeps it alive."""
    interface = array.__cuda_array_interface__
    shape, kind = interface["shape"], interface["typestr"]
    if len(shape) != 1 or kind not in TYPES:
        raise ValueError(f"need a 1-D array of one of {sorted(TYPES)}")
    if interface.get("strides") not in (None, (int(kind[2:]),)):
        raise ValueError("noncontiguous arrays are not supported")
    if interface.get("mask") is not None:
        raise ValueError("pass the Arrow validity bitmap as validity=")
    rows = shape[0] - offset if length is None else length
    if offset < 0 or rows < 0 or offset + rows > shape[0]:
        raise ValueError("offset and length are out of bounds")
    bitmap = None
    if validity is not None:
        view = validity.__cuda_array_interface__
        if view["typestr"] != "|u1" or view["shape"][0] * 8 < offset + rows:
            raise ValueError("validity must be a uint8 bitmap covering offset + length bits")
        bitmap = view["data"][0]
    return Column(interface["data"][0], bitmap, offset, rows, TYPES[kind])


def _check(status: int) -> None:
    if status:
        raise AtallaCudaError(f"status {status}: {_load().atalla_last_error().decode()}")


def row_fingerprint(columns: list[Column], out, stream: int | None = None):
    """Write one uint64 per row into the device array ``out`` (asynchronous)."""
    view = out.__cuda_array_interface__
    if view["typestr"] != "<u8" or not columns or view["shape"] != (columns[0].length,):
        raise ValueError("out must be a uint64 device array with one element per row")
    array = (Column * len(columns))(*columns)
    _check(_load().atalla_row_fingerprint(array, len(columns), view["data"][0], stream))
    return out


def numeric_quality_scan(column: Column, minimum: float = float("-inf"),
                         maximum: float = float("inf"), stream: int | None = None) -> dict:
    summary = Summary()
    _check(_load().atalla_numeric_quality_scan(
        ctypes.byref(column), minimum, maximum, ctypes.byref(summary), stream))
    return {name: getattr(summary, name) for name in SUMMARY_FIELDS}


def smoke_test() -> None:
    """Run both kernels on three values. Needs a GPU and CuPy."""
    import cupy

    values = cupy.asarray([1.0, float("nan"), 1.0], dtype=cupy.float64)
    column = column_from_interface(values)
    out = row_fingerprint([column], cupy.zeros(3, dtype=cupy.uint64))
    cupy.cuda.get_current_stream().synchronize()
    if not (out[0] == out[2] and out[0] != out[1]):
        raise AtallaCudaError("fingerprint smoke test failed")
    if numeric_quality_scan(column)["nans"] != 1:
        raise AtallaCudaError("numeric scan smoke test failed")

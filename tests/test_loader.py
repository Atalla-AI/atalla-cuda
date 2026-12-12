"""Loader behaviour on the CPU, using tiny stub shared libraries (no CUDA, no GPU)."""

import hashlib
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import atalla_cuda

ROOT = Path(__file__).resolve().parents[1]
STUB = r'''
extern "C" {
int atalla_abi_version(void) { return ABI; }
const char *atalla_last_error(void) { return "%s"; }
int atalla_row_fingerprint(const void *, int, unsigned long long *, void *) { return 0; }
int atalla_numeric_quality_scan(const void *, double, double, void *, void *) { return 0; }
}
'''


@pytest.fixture
def stubs(tmp_path, monkeypatch):
    compiler = shutil.which("g++")
    if not compiler:
        pytest.skip("g++ is not installed")
    monkeypatch.setattr(atalla_cuda, "_handles", {})
    monkeypatch.setattr(atalla_cuda, "_active", None)

    def make(name, tag="x", abi=1):
        source = tmp_path / f"{name}.cpp"
        source.write_text(STUB.replace("%s", tag))
        target = tmp_path / f"{name}.so"
        subprocess.run([compiler, "-shared", "-fPIC", f"-DABI={abi}", str(source), "-o", str(target)], check=True)
        return target

    return make


def test_importing_loads_no_library_and_no_gpu_package():
    code = ("import sys, atalla_cuda; "
            "assert atalla_cuda._handles == {} and not any(m.split('.')[0] in ('cupy', 'cuda', 'torch') for m in sys.modules)")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          env={"PYTHONPATH": str(ROOT / "python"), "PATH": ""})
    assert done.returncode == 0, done.stderr


def test_changing_the_environment_variable_switches_library(stubs, monkeypatch):
    """Regression: the first library used to be cached forever, whatever ATALLA_CUDA_LIBRARY said later."""
    a, b = stubs("a", "lib-A"), stubs("b", "lib-B")
    monkeypatch.setenv("ATALLA_CUDA_LIBRARY", str(a))
    assert atalla_cuda._load().atalla_last_error() == b"lib-A"
    monkeypatch.setenv("ATALLA_CUDA_LIBRARY", str(b))
    assert atalla_cuda._load().atalla_last_error() == b"lib-B"
    assert atalla_cuda.library_info()["file"] == "b.so"
    monkeypatch.setenv("ATALLA_CUDA_LIBRARY", str(a))
    assert atalla_cuda._load().atalla_last_error() == b"lib-A"


def test_library_info_reports_the_exact_binary(stubs, monkeypatch):
    lib = stubs("a", "lib-A")
    monkeypatch.setenv("ATALLA_CUDA_LIBRARY", str(lib))
    info = atalla_cuda.library_info()
    assert info["sha256"] == hashlib.sha256(lib.read_bytes()).hexdigest()
    assert info["abi_version"] == atalla_cuda.ABI_VERSION == 1


def test_a_library_replaced_after_loading_is_refused(stubs, monkeypatch, tmp_path):
    first, second = stubs("a", "lib-A"), stubs("b", "lib-B")
    monkeypatch.setenv("ATALLA_CUDA_LIBRARY", str(first))
    atalla_cuda._load()
    first.unlink()
    shutil.copy(second, first)
    with pytest.raises(atalla_cuda.AtallaCudaError, match="changed on disk"):
        atalla_cuda._load()


def test_touching_a_library_without_changing_it_is_fine(stubs, monkeypatch):
    lib = stubs("a", "lib-A")
    monkeypatch.setenv("ATALLA_CUDA_LIBRARY", str(lib))
    atalla_cuda._load()
    lib.touch()
    assert atalla_cuda._load().atalla_last_error() == b"lib-A"


def test_abi_mismatch_and_missing_library_are_explicit(stubs, monkeypatch, tmp_path):
    monkeypatch.setenv("ATALLA_CUDA_LIBRARY", str(stubs("old", abi=2)))
    with pytest.raises(atalla_cuda.AtallaCudaError, match="ABI 2 does not match"):
        atalla_cuda._load()
    monkeypatch.setenv("ATALLA_CUDA_LIBRARY", str(tmp_path / "missing.so"))
    with pytest.raises(atalla_cuda.AtallaCudaError, match="not found"):
        atalla_cuda._load()


def test_versions_agree_across_header_bindings_cmake_and_packaging():
    header = (ROOT / "include/atalla/version.h").read_text()
    abi = int(re.search(r"ATALLA_CUDA_ABI_VERSION (\d+)", header)[1])
    version = re.search(r'ATALLA_CUDA_VERSION "([^"]+)"', header)[1]
    assert abi == atalla_cuda.ABI_VERSION
    assert version == atalla_cuda.__version__
    assert re.search(rf"VERSION {re.escape(version)}", (ROOT / "CMakeLists.txt").read_text())
    assert f'version = "{version}.dev0"' in (ROOT / "pyproject.toml").read_text()
    assert f"atalla_cuda-{version}-sm120" in (ROOT / "scripts/package_artifact.py").read_text()
    assert f"atalla_cuda-{version}-sm120" in (ROOT / ".github/workflows/build-sm120.yml").read_text()

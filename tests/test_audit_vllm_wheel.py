import json
import pathlib
import sys
import zipfile

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
import audit_vllm_wheel as audit  # noqa: E402
import wheelfix  # noqa: E402

GOOD_SO = wheelfix.elf(needed=["libtorch.so", "libcudart.so.13"], soname="_C.abi3.so", glibc="2.38", sass=[120])


def make(tmp_path, files=None, **kw):
    base = {"vllm/__init__.py": b"x = 1\n", "vllm/_C.abi3.so": GOOD_SO}
    base.update(files or {})
    return wheelfix.wheel(tmp_path / "vllm-0.25.1-cp313-cp313-linux_x86_64.whl", base, **kw)


def test_clean_sm120_only_wheel(tmp_path):
    r = audit.audit(str(make(tmp_path)), expect_name="vllm", expect_version="0.25.1", expect_python_tag="cp313")
    assert r["verdict"] == "CLEAN" and r["architecture"]["verdict"] == "SM120_ONLY"
    obj = r["objects"][0]
    assert obj["needed"] == ["libcudart.so.13", "libtorch.so"] and obj["floors"]["glibc"] == "2.38" and r["glibc_floor"] == "2.38"
    assert obj["abi"] == "abi3" and r["record"]["ok"]


def test_multi_arch_is_not_called_sm120_only(tmp_path):
    other = wheelfix.elf(sass=[80, 120], ptx=[80, 90])
    r = audit.audit(str(make(tmp_path, {"vllm/_moe.abi3.so": other})))
    assert r["architecture"]["verdict"] == "MULTI_ARCH"
    assert r["architecture"]["foreign_sass"] == [80] and r["architecture"]["foreign_ptx"] == [80, 90]
    assert r["architecture"]["objects_with_foreign_sass"] == ["vllm/_moe.abi3.so"]


def test_cuda_object_without_120_is_listed(tmp_path):
    r = audit.audit(str(make(tmp_path, {"vllm/fa.abi3.so": wheelfix.elf(sass=[80])})))
    assert r["architecture"]["objects_without_120"] == ["vllm/fa.abi3.so"]


def test_unparseable_fatbin_is_unknown_not_clean(tmp_path):
    empty = wheelfix.elf(sass=[], ptx=[])  # section present, no entries
    r = audit.audit(str(make(tmp_path, {"vllm/x.abi3.so": empty})))
    assert r["architecture"]["verdict"] == "UNKNOWN"


def test_version_metadata_defect_is_found(tmp_path):
    path = wheelfix.wheel(tmp_path / "vllm-0.1.dev1+g752a3a504-cp313-cp313-linux_x86_64.whl", {"vllm/__init__.py": b""}, version="0.1.dev1+g752a3a504")
    r = audit.audit(str(path), expect_version="0.25.1")
    assert any(f.startswith("VERSION_MISMATCH") for f in r["findings"]) and r["verdict"] == "FINDINGS"


def test_tampered_record_and_unlisted_member(tmp_path):
    r = audit.audit(str(make(tmp_path, bad_record=True)))
    assert not r["record"]["ok"] and r["record"]["mismatched"] == ["vllm/__init__.py"]
    path = tmp_path / "extra.whl"
    p = make(tmp_path)
    with zipfile.ZipFile(p) as src, zipfile.ZipFile(path, "w") as dst:
        for i in src.infolist():
            dst.writestr(i, src.read(i))
        dst.writestr("vllm/evil.py", b"import os")
    assert audit.audit(str(path))["record"]["unlisted"] == ["vllm/evil.py"]


@pytest.mark.parametrize("name", ["../escape.py", "/abs/x.py", "a/../../b.py"])
def test_unsafe_member_names_reject_the_wheel(tmp_path, name):
    path = tmp_path / "bad.whl"
    wheelfix.wheel(path, {"vllm/__init__.py": b""})
    with zipfile.ZipFile(path, "a") as z:
        z.writestr(name, b"x")
    r = audit.audit(str(path))
    assert r["verdict"] == "REJECTED" and any("ZIP_UNSAFE" in f for f in r["findings"])


def test_symlink_member_rejected(tmp_path):
    path = tmp_path / "link.whl"
    wheelfix.wheel(path, {"vllm/__init__.py": b""})
    with zipfile.ZipFile(path, "a") as z:
        info = zipfile.ZipInfo("vllm/link")
        info.external_attr = 0o120777 << 16
        z.writestr(info, b"/etc/passwd")
    assert audit.audit(str(path))["verdict"] == "REJECTED"


def test_duplicate_dist_info_is_an_ownership_conflict(tmp_path):
    r = audit.audit(str(make(tmp_path, extra_dist="vllm-0.0.1.dist-info")))
    assert r["verdict"] == "REJECTED" and any(f.startswith("OWNERSHIP") for f in r["findings"])


def test_rpath_wrong_machine_and_tag_are_findings(tmp_path):
    so = wheelfix.elf(runpath="/opt/lib", machine=183, sass=[120])
    r = audit.audit(str(make(tmp_path, {"vllm/y.abi3.so": so})), expect_python_tag="cp312")
    kinds = {f.split(":")[0] for f in r["findings"]}
    assert {"RPATH", "MACHINE", "TAG_MISMATCH"} <= kinds


def test_cpython_specific_extension_abi(tmp_path):
    assert audit.extension_abi("a/_C.cpython-313-x86_64-linux-gnu.so") == "cpython-313"
    assert audit.extension_abi("a/_C.abi3.so") == "abi3" and audit.extension_abi("a/_C.so") is None


def test_baseline_conflicts_use_installed_versions(tmp_path):
    pytest.importorskip("packaging")
    p = make(tmp_path, requires=["numba==0.65.0", "numpy>=1.26", "tilelang==0.1.9", "pywin32; sys_platform == 'win32'"])
    r = audit.audit(str(p))
    got = {c["name"]: c["reason"] for c in audit.baseline_conflicts(r, {"numba": "0.68.0", "NumPy": "2.2.0"})}
    assert got == {"numba": "BASELINE_MUTATION", "tilelang": "MISSING_FROM_BASELINE"}


def test_cli_strict_exit_codes_and_deterministic_json(tmp_path):
    p = make(tmp_path)
    out1, out2 = tmp_path / "a.json", tmp_path / "b.json"
    assert audit.main([str(p), "--strict", "--require-sm120-only", "--out", str(out1)]) == 0
    audit.main([str(p), "--out", str(out2)])
    assert out1.read_bytes() == out2.read_bytes()
    q = tmp_path / "m"
    q.mkdir()
    p2 = make(q, {"vllm/m.abi3.so": wheelfix.elf(sass=[80, 120])})
    assert audit.main([str(p2), "--strict", "--require-sm120-only", "--out", str(q / "o.json")]) == 1
    assert json.loads((q / "o.json").read_text())["architecture"]["verdict"] == "MULTI_ARCH"


CUOBJ_OK = """== so-extract/vllm/_C.abi3.so
  ELF file    1: _C.abi3.1.sm_120.cubin
  ELF file    2: _C.abi3.2.sm_120.cubin
  PTX file    1: _C.abi3.1.sm_80.ptx
  PTX file    2: _C.abi3.2.sm_90.ptx
== so-extract/vllm/spinloop.abi3.so
"""


def test_cuobjdump_sass_only_120_with_older_ptx_is_not_multi_arch():
    r = audit.parse_cuobjdump(CUOBJ_OK)
    assert r["verdict"] == "SM120_SASS_ONLY_WITH_PTX" and r["sass"] == [120] and r["ptx"] == [80, 90]
    assert r["objects"]["so-extract/vllm/spinloop.abi3.so"] == {"sass": [], "ptx": []}


def test_cuobjdump_pure_sm120_and_multi_arch_sass_and_empty():
    assert audit.parse_cuobjdump("== a.so\n  ELF file    1: a.1.sm_120.cubin\n")["verdict"] == "SM120_ONLY"
    assert audit.parse_cuobjdump("== a.so\n  ELF file    1: a.1.sm_120.cubin\n  ELF file    2: a.2.sm_90.cubin\n")["verdict"] == "MULTI_ARCH_SASS"
    assert audit.parse_cuobjdump("")["verdict"] == "UNKNOWN"
    assert audit.parse_cuobjdump("== a.so\n  PTX file    1: a.1.sm_80.ptx\n")["verdict"] == "UNKNOWN"

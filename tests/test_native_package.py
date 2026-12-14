"""CPU-only: packaging is deterministic and the verifier rejects tampering. The 'library' is stand-in bytes; nothing is loaded."""
import hashlib
import io
import json
import sys
import tarfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import package_native  # noqa: E402
import verify_native_package  # noqa: E402


@pytest.fixture
def inputs(tmp_path):
    lib = tmp_path / "lib.so"; lib.write_bytes(b"\x7fELFstand-in" * 100)
    manifest = {"name": "atalla-cuda-sm120", "sha256": hashlib.sha256(lib.read_bytes()).hexdigest(), "bytes": lib.stat().st_size, "sm": ["sm_120"],
                "source_commit": "9" * 40}
    (tmp_path / "m.json").write_text(json.dumps(manifest)); (tmp_path / "r.json").write_text(json.dumps({"scope": "same-host", "nvcc": "13.4"}))
    return lib, tmp_path / "m.json", tmp_path / "r.json", tmp_path


def make(inputs, name):
    lib, m, r, tmp = inputs
    return package_native.build(lib, m, r, tmp / name)


def test_same_inputs_give_identical_archive_bytes(inputs):
    assert make(inputs, "a.tgz").read_bytes() == make(inputs, "b.tgz").read_bytes()


def test_a_consistent_package_verifies_and_is_experimental(inputs):
    path = make(inputs, "a.tgz")
    assert verify_native_package.verify(path) == []
    files = verify_native_package.read(path)
    assert json.loads(files["EVIDENCE.json"])["status"] == "EXPERIMENTAL"
    sbom = json.loads(files["SBOM.json"])
    assert any("review" in c["description"] for c in sbom["components"])        # the static CUDA runtime is flagged for license review


def test_manifest_that_does_not_describe_the_library_is_refused(inputs):
    lib, m, r, tmp = inputs
    bad = json.loads(m.read_text()); bad["sha256"] = "0" * 64; m.write_text(json.dumps(bad))
    with pytest.raises(SystemExit):
        make(inputs, "a.tgz")


def test_tampered_or_repacked_archives_are_rejected(inputs):
    import gzip
    path = make(inputs, "a.tgz")
    raw = gzip.decompress(path.read_bytes())
    for label, mutate in (("flip", lambda b: b.replace(b"stand-in", b"stand-iX", 1)), ("garbage", lambda b: b"junk")):
        out = inputs[3] / f"{label}.tgz"; out.write_bytes(gzip.compress(mutate(raw)))
        assert verify_native_package.verify(out), label
    extra = inputs[3] / "extra.tgz"
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:") as source, tarfile.open(extra, "w:gz") as sink:
        for member in source.getmembers():
            sink.addfile(member, source.extractfile(member))
        info = tarfile.TarInfo(f"{verify_native_package.PREFIX}../evil"); info.size = 1
        sink.addfile(info, io.BytesIO(b"x"))
    assert any("unsafe" in p for p in verify_native_package.verify(extra))


def test_only_sm120_is_packaged(inputs):
    lib, m, r, tmp = inputs
    data = json.loads(m.read_text()); data["sm"] = ["sm_80"]; m.write_text(json.dumps(data))
    with pytest.raises(SystemExit):
        make(inputs, "a.tgz")

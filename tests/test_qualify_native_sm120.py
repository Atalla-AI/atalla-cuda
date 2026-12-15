import json
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
import qualify_native_sm120 as q  # noqa: E402
import wheelfix  # noqa: E402

CLEAN = dict(needed=["libcuda.so.1"], soname="libatalla.so", glibc="2.34", sass=[120])


def write(tmp_path, name, blob):
    p = tmp_path / name
    p.write_bytes(blob)
    return p


def run(tmp_path, builds, **kw):
    out = tmp_path / "out.json"
    args = [a for h, p in builds for a in ("--build", f"{h}={p}")]
    for k, v in kw.items():
        args += [f"--{k.replace('_', '-')}"] + ([] if v is True else [str(v)])
    code = q.main(args + ["--out", str(out)])
    return code, json.loads(out.read_text())


def test_identical_bytes_from_two_hosts_is_reproducible_but_other_gates_stay_open(tmp_path):
    blob = wheelfix.elf(**CLEAN)
    a, b = write(tmp_path, "a.so", blob), write(tmp_path, "b.so", blob)
    code, r = run(tmp_path, [("hostA", a), ("hostB", b)])
    assert r["comparison"]["verdict"] == "REPRODUCIBLE" and r["gates"]["reproducibility"]["status"] == "PASS"
    # the synthetic ELF has no build-id and no stripped marker semantics: the release is not admissible on reproducibility alone
    assert r["release_admissible"] is False and r["gates"]["strip_and_build_id"]["status"] == "FAIL"
    assert r["gates"]["sm120_only"]["status"] == "PASS" and r["gates"]["notice_sbom"]["status"] == "OPEN"


def test_same_host_twice_is_only_repeatable(tmp_path):
    blob = wheelfix.elf(**CLEAN)
    _c, r = run(tmp_path, [("hostA", write(tmp_path, "a.so", blob)), ("hostA", write(tmp_path, "b.so", blob))])
    assert r["comparison"]["verdict"] == "REPEATABLE_SAME_HOST" and r["gates"]["reproducibility"]["status"] == "OPEN"


def test_single_build_is_insufficient(tmp_path):
    _c, r = run(tmp_path, [("hostA", write(tmp_path, "a.so", wheelfix.elf(**CLEAN)))])
    assert r["comparison"]["verdict"] == "INSUFFICIENT_BUILDS"


def test_different_bytes_name_the_sections_and_paths(tmp_path):
    a = write(tmp_path, "a.so", wheelfix.elf(**CLEAN))
    b = write(tmp_path, "b.so", wheelfix.elf(**{**CLEAN, "needed": ["libcuda.so.1", "/home/runner/work/x/libfoo.so"]}))
    code, r = run(tmp_path, [("hostA", a), ("hostB", b)], strict=True)
    assert code == 1 and r["comparison"]["verdict"] == "NOT_REPRODUCIBLE"
    assert ".dynstr" in r["comparison"]["differing_sections"]
    assert r["gates"]["no_embedded_paths"]["status"] == "FAIL"
    assert any("/home/runner" in p for p in r["comparison"]["embedded_paths_by_host"]["hostB"])


def test_foreign_architecture_rpath_and_glibc_floor_fail(tmp_path):
    blob = write(tmp_path, "a.so", wheelfix.elf(runpath="/opt/x", glibc="2.38", sass=[80, 120]))
    _c, r = run(tmp_path, [("h1", blob), ("h2", blob)])
    assert r["gates"]["sm120_only"]["status"] == "FAIL"
    assert r["gates"]["rpath_clean"]["status"] == "FAIL"
    assert r["gates"]["glibc_floor"]["status"] == "FAIL" and "2.38" in r["gates"]["glibc_floor"]["reason"]


def test_unknown_floor_is_open_not_pass(tmp_path):
    blob = write(tmp_path, "a.so", wheelfix.elf(sass=[120]))
    _c, r = run(tmp_path, [("h1", blob), ("h2", blob)])
    assert r["gates"]["glibc_floor"]["status"] == "OPEN"


def test_static_cudart_needs_a_recorded_license_review(tmp_path):
    blob_bytes = wheelfix.elf(sass=[120], glibc="2.34") + b"\0cudaRuntimeGetVersion\0"
    blob = write(tmp_path, "a.so", blob_bytes)
    _c, r = run(tmp_path, [("h1", blob), ("h2", blob)])
    assert r["gates"]["cudart_license"]["status"] == "OPEN"
    _c, r = run(tmp_path, [("h1", blob), ("h2", blob)], cudart_license_reviewed=True)
    assert r["gates"]["cudart_license"]["status"] == "PASS"


def test_notice_and_sbom_must_be_non_empty_files(tmp_path):
    blob = write(tmp_path, "a.so", wheelfix.elf(**CLEAN))
    notice, sbom = tmp_path / "NOTICE", tmp_path / "sbom.json"
    notice.write_text("n")
    sbom.write_text("")
    _c, r = run(tmp_path, [("h1", blob), ("h2", blob)], notice=notice, sbom=sbom)
    assert "SBOM" in r["gates"]["notice_sbom"]["reason"]
    sbom.write_text("{}")
    _c, r = run(tmp_path, [("h1", blob), ("h2", blob)], notice=notice, sbom=sbom)
    assert r["gates"]["notice_sbom"]["status"] == "PASS"


@pytest.mark.parametrize("bad", ["nohost", "=x.so", "bad host=x.so"])
def test_malformed_build_argument_is_refused(tmp_path, bad):
    with pytest.raises(SystemExit):
        q.main(["--build", bad])


def test_wheels_are_refused_here(tmp_path):
    w = tmp_path / "a.whl"
    w.write_bytes(b"PK")
    with pytest.raises(SystemExit):
        q.main(["--build", f"h={w}"])


def test_report_is_deterministic(tmp_path):
    blob = write(tmp_path, "a.so", wheelfix.elf(**CLEAN))
    run(tmp_path, [("h1", blob), ("h2", blob)])
    first = (tmp_path / "out.json").read_bytes()
    run(tmp_path, [("h1", blob), ("h2", blob)])
    assert first == (tmp_path / "out.json").read_bytes()

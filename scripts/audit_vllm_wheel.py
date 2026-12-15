#!/usr/bin/env python3.13
"""Static, non-executing audit of a vLLM (or any CPython extension) wheel.

Nothing inside the wheel is imported, executed or extracted to disk: the ZIP is read in memory, ELF files are parsed as bytes.
Outputs one deterministic JSON document and (with --strict) a non-zero exit when a stated expectation is not met.

What it establishes (build properties only, never run results):
  * ZIP safety: absolute / ``..`` / duplicate / symlink members, size and compression-ratio bounds
  * RECORD: every listed hash matches, no unlisted member, no listed-but-missing member
  * Ownership: exactly one ``*.dist-info``; name/version from METADATA (optionally compared with --expect-version/--expect-name)
  * WHEEL tags versus extension-module file names (abi3 vs cpython-313)
  * per shared object: ELF class/machine, SONAME, NEEDED, RPATH/RUNPATH, GLIBC/GLIBCXX/CXXABI symbol floors, embedded SASS/PTX architectures
  * verdict ``SM120_ONLY`` only when *every* CUDA-bearing object carries SASS for 120 and nothing else; otherwise ``MULTI_ARCH`` with the
    foreign architectures listed, or ``UNKNOWN`` when an object's fatbin could not be parsed.
The fatbin parser reads headers only; ``cuobjdump --list-elf --list-ptx`` on the build host is the cross-check (see ``--cuobjdump-expected``).
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import pathlib
import re
import struct
import sys
import zipfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import inspect_wheel_archs as _fatbin  # noqa: E402  (the existing, tested fatbin header parser)

MAX_MEMBER_BYTES = 1_500_000_000
MAX_RATIO = 2000          # uncompressed / compressed; a zip bomb guard
MAX_MEMBERS = 50_000
SM_TARGET = 120

_DT = {1: "NEEDED", 14: "SONAME", 15: "RPATH", 29: "RUNPATH"}
_VERSION_RE = {
    "glibc": re.compile(rb"GLIBC_(\d+)\.(\d+)(?:\.(\d+))?\0"),
    "glibcxx": re.compile(rb"GLIBCXX_(\d+)\.(\d+)(?:\.(\d+))?\0"),
    "cxxabi": re.compile(rb"CXXABI_(\d+)\.(\d+)(?:\.(\d+))?\0"),
}


def _b64(digest: bytes) -> str:
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode()


def unsafe_name(name: str) -> str | None:
    if name.startswith("/") or name.startswith("\\") or re.match(r"^[A-Za-z]:", name):
        return "absolute path"
    parts = name.replace("\\", "/").split("/")
    if ".." in parts:
        return "parent traversal"
    if "\0" in name:
        return "NUL byte"
    return None


def zip_safety(archive: zipfile.ZipFile) -> dict:
    problems, seen = [], set()
    infos = archive.infolist()
    if len(infos) > MAX_MEMBERS:
        problems.append(f"{len(infos)} members exceeds {MAX_MEMBERS}")
    for info in infos:
        why = unsafe_name(info.filename)
        if why:
            problems.append(f"{info.filename!r}: {why}")
        if info.filename in seen:
            problems.append(f"{info.filename!r}: duplicate member")
        seen.add(info.filename)
        if (info.external_attr >> 16) & 0o170000 == 0o120000:
            problems.append(f"{info.filename!r}: symlink member")
        if info.file_size > MAX_MEMBER_BYTES:
            problems.append(f"{info.filename!r}: {info.file_size} bytes exceeds the bound")
        if info.compress_size and info.file_size / info.compress_size > MAX_RATIO:
            problems.append(f"{info.filename!r}: compression ratio above {MAX_RATIO}")
    return {"members": len(infos), "problems": sorted(problems)}


def check_record(archive: zipfile.ZipFile, record_name: str) -> dict:
    listed, mismatched, missing = {}, [], []
    for row in archive.read(record_name).decode("utf-8").splitlines():
        if not row.strip():
            continue
        path, _, rest = row.rpartition(",")  # size is last; hash is second to last
        path, _, digest = path.rpartition(",")
        listed[path.strip('"')] = digest
    names = {i.filename for i in archive.infolist() if not i.filename.endswith("/")}
    for path, digest in sorted(listed.items()):
        if path == record_name:
            continue
        if path not in names:
            missing.append(path)
            continue
        if not digest:
            mismatched.append(f"{path}: no hash")
            continue
        algorithm, _, value = digest.partition("=")
        if algorithm != "sha256":
            mismatched.append(f"{path}: {algorithm}")
            continue
        h = hashlib.sha256()
        with archive.open(path) as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                h.update(chunk)
        if _b64(h.digest()) != value:
            mismatched.append(path)
    unlisted = sorted(n for n in names if n not in listed and n != record_name)
    return {"ok": not (mismatched or missing or unlisted), "mismatched": mismatched, "missing": missing, "unlisted": unlisted, "listed": len(listed)}


def parse_metadata(text: str) -> dict:
    head = text.split("\n\n", 1)[0]
    single, requires = {}, []
    for line in head.splitlines():
        key, _, value = line.partition(": ")
        if key == "Requires-Dist":
            requires.append(value)
        elif key in ("Name", "Version", "Requires-Python", "License-Expression", "License"):
            single[key] = value
    return {"name": single.get("Name"), "version": single.get("Version"), "requires_python": single.get("Requires-Python"),
            "license_expression": single.get("License-Expression") or single.get("License"), "requires_dist": sorted(requires)}


def parse_wheel_file(text: str) -> dict:
    tags = sorted(line.partition(": ")[2] for line in text.splitlines() if line.startswith("Tag: "))
    root = next((line.partition(": ")[2] for line in text.splitlines() if line.startswith("Root-Is-Purelib")), None)
    return {"tags": tags, "root_is_purelib": root}


def _sections(blob: bytes) -> list[tuple[str, int, int, int, int, int]]:
    """(name, type, offset, size, link, entsize) for each ELF64 little-endian section."""
    if blob[:4] != b"\x7fELF" or blob[4] != 2 or blob[5] != 1:
        return []
    shoff, = struct.unpack_from("<Q", blob, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", blob, 0x3A)
    if not shoff or not shnum or shoff + shentsize * shnum > len(blob):
        return []
    raw = [struct.unpack_from("<IIQQQQIIQQ", blob, shoff + i * shentsize) for i in range(shnum)]
    names_off = raw[shstrndx][4]
    out = []
    for name_off, kind, _flags, _addr, off, size, link, _info, _align, entsize in raw:
        end = blob.find(b"\0", names_off + name_off)
        out.append((blob[names_off + name_off:end].decode("latin1"), kind, off, size, link, entsize))
    return out


def _cstr(blob: bytes, offset: int) -> str:
    return blob[offset:blob.index(b"\0", offset)].decode("latin1")


def _floor(blob: bytes, key: str) -> str | None:
    best = None
    for match in _VERSION_RE[key].finditer(blob):
        version = tuple(int(g) if g else 0 for g in match.groups())
        best = version if best is None or version > best else best
    return ".".join(str(p) for p in best[: 3 if best[2] else 2]) if best else None


def elf_facts(blob: bytes) -> dict:
    if blob[:4] != b"\x7fELF":
        return {"elf": False}
    facts = {"elf": True, "class": blob[4], "little_endian": blob[5] == 1}
    if blob[4] != 2 or blob[5] != 1:
        return facts
    facts["type"], facts["machine"] = struct.unpack_from("<HH", blob, 0x10)
    sections = {s[0]: s for s in _sections(blob)}
    dynamic, needed = sections.get(".dynamic"), []
    entries: dict[str, list[str]] = {"NEEDED": [], "SONAME": [], "RPATH": [], "RUNPATH": []}
    if dynamic and ".dynstr" in sections:
        strtab = sections[".dynstr"][2]
        for pos in range(dynamic[2], dynamic[2] + dynamic[3] - 15, 16):
            tag, value = struct.unpack_from("<qQ", blob, pos)
            if tag == 0:
                break
            if tag in _DT:
                entries[_DT[tag]].append(_cstr(blob, strtab + value))
    facts.update({"needed": sorted(entries["NEEDED"]), "soname": (entries["SONAME"] or [None])[0],
                  "rpath": entries["RPATH"], "runpath": entries["RUNPATH"]})
    dynstr = sections.get(".dynstr")
    region = blob[dynstr[2]:dynstr[2] + dynstr[3]] if dynstr else b""
    facts["floors"] = {key: _floor(region, key) for key in ("glibc", "glibcxx", "cxxabi")}
    facts["has_nv_fatbin"] = ".nv_fatbin" in sections
    return facts


def classify_arch(sass: list[int], ptx: list[int], has_fatbin: bool) -> str:
    if not has_fatbin:
        return "NO_CUDA"
    if not sass and not ptx:
        return "UNKNOWN"
    if set(sass) <= {SM_TARGET} and set(ptx) <= {SM_TARGET} and SM_TARGET in sass:
        return "SM120_ONLY"
    return "MULTI_ARCH"


def extension_abi(name: str) -> str | None:
    base = pathlib.PurePosixPath(name).name
    if ".abi3." in base:
        return "abi3"
    match = re.search(r"\.(cpython-\d+)[-\w]*\.so$", base)
    return match.group(1) if match else None


def audit(path: str, *, expect_name=None, expect_version=None, expect_python_tag=None) -> dict:
    wheel_path = pathlib.Path(path)
    raw_hash = hashlib.sha256()
    with wheel_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b""):
            raw_hash.update(chunk)
    report: dict = {"schema": "atalla.wheel_audit/1", "file": wheel_path.name, "size": wheel_path.stat().st_size,
                    "sha256": raw_hash.hexdigest(), "findings": []}
    findings = report["findings"]
    with zipfile.ZipFile(wheel_path) as archive:
        safety = zip_safety(archive)
        report["zip"] = safety
        findings += [f"ZIP_UNSAFE: {p}" for p in safety["problems"]]
        if safety["problems"]:
            report["verdict"] = "REJECTED"
            return report
        dist_infos = sorted({n.split("/", 1)[0] for n in archive.namelist() if n.split("/", 1)[0].endswith(".dist-info")})
        report["dist_infos"] = dist_infos
        if len(dist_infos) != 1:
            findings.append(f"OWNERSHIP: {len(dist_infos)} dist-info directories (expected exactly 1)")
            report["verdict"] = "REJECTED"
            return report
        info = dist_infos[0]
        record = check_record(archive, f"{info}/RECORD")
        report["record"] = record
        if not record["ok"]:
            findings.append(f"RECORD_MISMATCH: {len(record['mismatched'])} bad, {len(record['missing'])} missing, {len(record['unlisted'])} unlisted")
        meta = parse_metadata(archive.read(f"{info}/METADATA").decode("utf-8"))
        report["metadata"] = meta
        report["wheel"] = parse_wheel_file(archive.read(f"{info}/WHEEL").decode("utf-8"))
        if expect_name and (meta["name"] or "").lower().replace("_", "-") != expect_name.lower().replace("_", "-"):
            findings.append(f"NAME_MISMATCH: {meta['name']} != {expect_name}")
        if expect_version and meta["version"] != expect_version:
            findings.append(f"VERSION_MISMATCH: metadata {meta['version']} != expected {expect_version}")
        if expect_version and not wheel_path.name.split("-")[1] == expect_version:
            findings.append(f"FILENAME_VERSION_MISMATCH: {wheel_path.name}")
        if expect_python_tag and not any(t.startswith(expect_python_tag + "-") for t in report["wheel"]["tags"]):
            findings.append(f"TAG_MISMATCH: {report['wheel']['tags']} lacks {expect_python_tag}")
        objects, sass_all, ptx_all, abi_set = [], set(), set(), set()
        for member in archive.infolist():
            if not member.filename.endswith(".so"):
                continue
            blob = archive.read(member)
            facts = elf_facts(blob)
            sass, ptx = _fatbin.fatbin_archs(blob) if facts.get("class") == 2 else ([], [])
            entry = {"name": member.filename, "sha256": hashlib.sha256(blob).hexdigest(), "size": len(blob), "abi": extension_abi(member.filename),
                     "sass": sass, "ptx": ptx, "arch_class": classify_arch(sass, ptx, bool(facts.get("has_nv_fatbin"))), **facts}
            objects.append(entry)
            sass_all.update(sass)
            ptx_all.update(ptx)
            abi_set.add(entry["abi"])
            if facts.get("elf") and facts.get("machine") != 62:
                findings.append(f"MACHINE: {member.filename} is not x86-64")
            if facts.get("rpath") or facts.get("runpath"):
                findings.append(f"RPATH: {member.filename} carries {facts.get('rpath') or facts.get('runpath')}")
        report["objects"] = sorted(objects, key=lambda o: o["name"])
    cuda = [o for o in objects if o["arch_class"] != "NO_CUDA"]
    classes = {o["arch_class"] for o in cuda}
    foreign_sass = sorted(sass_all - {SM_TARGET})
    foreign_ptx = sorted(ptx_all - {SM_TARGET})
    report["architecture"] = {"sass": sorted(sass_all), "ptx": sorted(ptx_all), "foreign_sass": foreign_sass, "foreign_ptx": foreign_ptx,
                              "verdict": "UNKNOWN" if "UNKNOWN" in classes else ("SM120_ONLY" if cuda and classes == {"SM120_ONLY"} else ("MULTI_ARCH" if cuda else "NO_CUDA")),
                              "objects_with_foreign_sass": sorted(o["name"] for o in cuda if set(o["sass"]) - {SM_TARGET}),
                              "objects_without_120": sorted(o["name"] for o in cuda if SM_TARGET not in o["sass"]),
                              "cross_check": "cuobjdump --list-elf --list-ptx on the build host (header parser only)"}
    floors = [o["floors"]["glibc"] for o in objects if o.get("floors") and o["floors"].get("glibc")]
    report["glibc_floor"] = max(floors, key=lambda v: tuple(int(p) for p in v.split("."))) if floors else None
    report["extension_abis"] = sorted(a for a in abi_set if a)
    report["verdict"] = "FINDINGS" if findings else "CLEAN"
    return report


def baseline_conflicts(report: dict, baseline: dict[str, str]) -> list[dict]:
    """Requires-Dist entries that the *installed baseline* does not satisfy. Requires ``packaging``; extras are evaluated as absent."""
    try:
        from packaging.requirements import Requirement
        from packaging.utils import canonicalize_name
    except ImportError:  # the audit stays stdlib-only; a missing packaging means UNKNOWN, never ACCEPT
        return [{"name": None, "reason": "UNKNOWN: packaging is not importable, dependency closure not evaluated"}]
    installed = {canonicalize_name(k): v for k, v in baseline.items()}
    out = []
    for text in report["metadata"]["requires_dist"]:
        req = Requirement(text)
        if req.marker is not None and not req.marker.evaluate({"extra": ""}):
            continue
        have = installed.get(canonicalize_name(req.name))
        if have is None:
            out.append({"name": req.name, "requires": str(req.specifier), "installed": None, "reason": "MISSING_FROM_BASELINE"})
        elif req.specifier and not req.specifier.contains(have, prereleases=True):
            out.append({"name": req.name, "requires": str(req.specifier), "installed": have, "reason": "BASELINE_MUTATION"})
    return out


def parse_cuobjdump(text: str) -> dict:
    """Authoritative per-object architectures from ``cuobjdump --list-elf --list-ptx`` output (sections start with ``== <path>``).

    Verdict: ``SM120_ONLY`` (SASS 120, no PTX), ``SM120_SASS_ONLY_WITH_PTX`` (SASS 120 only; PTX for other architectures is source text that
    compiles to nothing on its own and carries no old-architecture binary) or ``MULTI_ARCH_SASS`` (a binary for another architecture exists)."""
    import re as _re

    objects: dict[str, dict] = {}
    current = None
    for line in text.splitlines():
        if line.startswith("== "):
            current = line[3:].strip()
            objects[current] = {"sass": set(), "ptx": set()}
        elif current:
            m = _re.search(r"(ELF|PTX) file\s+\d+:\s+\S*\.sm_(\d+)[a-z]?\.(?:cubin|ptx)", line)
            if m:
                objects[current]["sass" if m.group(1) == "ELF" else "ptx"].add(int(m.group(2)))
    sass = set().union(*(o["sass"] for o in objects.values())) if objects else set()
    ptx = set().union(*(o["ptx"] for o in objects.values())) if objects else set()
    if not objects or not sass:
        verdict = "UNKNOWN"
    elif sass != {120}:
        verdict = "MULTI_ARCH_SASS"
    else:
        verdict = "SM120_SASS_ONLY_WITH_PTX" if ptx - {120} else "SM120_ONLY"
    return {"verdict": verdict, "sass": sorted(sass), "ptx": sorted(ptx),
            "objects": {k: {"sass": sorted(v["sass"]), "ptx": sorted(v["ptx"])} for k, v in sorted(objects.items())}}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("wheel")
    parser.add_argument("--expect-name")
    parser.add_argument("--expect-version")
    parser.add_argument("--expect-python-tag", default=None, help="for example cp313")
    parser.add_argument("--baseline", help="JSON {distribution: version} of the protected environment; adds a dependency-conflict section")
    parser.add_argument("--require-sm120-only", action="store_true", help="require SM120_ONLY, or with --cuobjdump also SM120_SASS_ONLY_WITH_PTX")
    parser.add_argument("--cuobjdump", help="cuobjdump --list-elf --list-ptx output of every extension: the authoritative architecture evidence")
    parser.add_argument("--strict", action="store_true", help="exit 1 on any finding or unmet requirement")
    parser.add_argument("--out")
    args = parser.parse_args(argv)
    report = audit(args.wheel, expect_name=args.expect_name, expect_version=args.expect_version, expect_python_tag=args.expect_python_tag)
    failed = report["verdict"] != "CLEAN"
    if args.baseline and "metadata" in report:
        conflicts = baseline_conflicts(report, json.loads(pathlib.Path(args.baseline).read_text()))
        report["dependency_conflicts"] = conflicts
        report["dependency_verdict"] = "BLOCKED_DEPENDENCY" if conflicts else "ACCEPT"
        failed = failed or bool(conflicts)
    if args.cuobjdump:
        report["architecture_cuobjdump"] = parse_cuobjdump(pathlib.Path(args.cuobjdump).read_text())
        report["architecture"]["header_parser_note"] = "the header parser is superseded by architecture_cuobjdump when present"
    if args.require_sm120_only:
        if args.cuobjdump:
            verdict = report["architecture_cuobjdump"]["verdict"]
            ok = verdict in ("SM120_ONLY", "SM120_SASS_ONLY_WITH_PTX")
        else:
            verdict = report.get("architecture", {}).get("verdict")
            ok = verdict == "SM120_ONLY"
        if not ok:
            failed = True
            report["findings"].append(f"NOT_SM120_ONLY: {verdict}")
    text = json.dumps(report, indent=1, sort_keys=True) + "\n"
    if args.out:
        pathlib.Path(args.out).write_text(text)
    else:
        sys.stdout.write(text)
    return 1 if (args.strict and failed) else 0


if __name__ == "__main__":
    sys.exit(main())

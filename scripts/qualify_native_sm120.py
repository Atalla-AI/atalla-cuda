#!/usr/bin/env python3.13
"""Qualify native SM120 artifacts: reproducibility across independent build hosts, plus ABI, portability and redistribution gates.

Input: two or more builds of the same source, each ``--build HOST_ID=PATH`` (a shared object, or a wheel for the vLLM recipe).
HOST_ID names the *machine/session identity* that produced it; two builds with the same HOST_ID prove repeatability only.

Verdicts (never stronger than the evidence):
  REPRODUCIBLE            >= 2 distinct host ids and every build has the same SHA-256
  REPEATABLE_SAME_HOST    identical bytes but only one host id
  NOT_REPRODUCIBLE        bytes differ; the differing ELF sections and embedded build paths are listed
  INSUFFICIENT_BUILDS     fewer than two builds
Gates (each PASS / FAIL / OPEN with a reason; a release needs none FAIL and none OPEN):
  reproducibility, strip_and_build_id, no_embedded_paths, rpath_clean, glibc_floor, libstdcxx_floor, sm120_only, cudart_license, notice_sbom

Nothing is executed or loaded. The report is deterministic JSON.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import audit_vllm_wheel as _audit  # noqa: E402
import inspect_wheel_archs as _fatbin  # noqa: E402

PATH_RE = re.compile(rb"(?:/home/[\w.-]+|/tmp/[\w./-]+|/__w/[\w./-]+|/github/workspace|/root/[\w.-]+|[A-Za-z]:\\\\)[\w./\\-]*")
GLIBC_LIMIT = (2, 35)      # the portability target we are willing to claim without a separate audit (Ubuntu 22.04)
GLIBCXX_LIMIT = (3, 4, 30)


def _ver(text: str | None) -> tuple[int, ...] | None:
    return tuple(int(p) for p in text.split(".")) if text else None


def section_hashes(blob: bytes) -> dict[str, str]:
    return {name: hashlib.sha256(blob[off:off + size]).hexdigest() for name, kind, off, size, _l, _e in _audit._sections(blob) if kind != 8 and name}


def build_id(blob: bytes) -> str | None:
    for name, kind, off, size, _l, _e in _audit._sections(blob):
        if name == ".note.gnu.build-id" and size >= 16:
            namesz, descsz, _t = (int.from_bytes(blob[off + i:off + i + 4], "little") for i in (0, 4, 8))
            start = off + 12 + ((namesz + 3) & ~3)
            return blob[start:start + descsz].hex()
    return None


def analyse(blob: bytes) -> dict:
    facts = _audit.elf_facts(blob)
    sections = {s[0] for s in _audit._sections(blob)}
    sass, ptx = _fatbin.fatbin_archs(blob) if facts.get("class") == 2 else ([], [])
    return {"sha256": hashlib.sha256(blob).hexdigest(), "size": len(blob), "elf": facts, "sass": sass, "ptx": ptx,
            "has_symtab": ".symtab" in sections, "has_debug": any(s.startswith(".debug") for s in sections), "build_id": build_id(blob),
            "embedded_paths": sorted({m.group(0).decode("latin1") for m in PATH_RE.finditer(blob)})[:20],
            "static_cudart": b"cudaRuntimeGetVersion" in blob and "libcudart" not in " ".join(facts.get("needed", [])),
            "arch_class": _audit.classify_arch(sass, ptx, bool(facts.get("has_nv_fatbin")))}


def compare(builds: dict[str, list[dict]]) -> dict:
    flat = [(host, info) for host, items in builds.items() for info in items]
    hashes = {info["sha256"] for _h, info in flat}
    hosts = sorted(builds)
    if len(flat) < 2:
        verdict = "INSUFFICIENT_BUILDS"
    elif len(hashes) == 1:
        verdict = "REPRODUCIBLE" if len(hosts) >= 2 else "REPEATABLE_SAME_HOST"
    else:
        verdict = "NOT_REPRODUCIBLE"
    out = {"verdict": verdict, "hosts": hosts, "distinct_sha256": sorted(hashes), "builds": len(flat)}
    if verdict == "NOT_REPRODUCIBLE":
        base = flat[0][1]["sections"]
        differing: set[str] = set()
        for _h, info in flat[1:]:
            other = info["sections"]
            differing |= {n for n in set(base) | set(other) if base.get(n) != other.get(n)}
        out["differing_sections"] = sorted(differing)
        out["embedded_paths_by_host"] = {h: sorted({p for i in items for p in i["embedded_paths"]}) for h, items in builds.items()}
    return out


def gate(status: str, reason: str) -> dict:
    return {"status": status, "reason": reason}


def gates(builds: dict[str, list[dict]], comparison: dict, notice: pathlib.Path | None, sbom: pathlib.Path | None, cudart_license_reviewed: bool) -> dict:
    infos = [i for items in builds.values() for i in items]
    g: dict[str, dict] = {}
    g["reproducibility"] = {"REPRODUCIBLE": gate("PASS", f"identical bytes from {len(comparison['hosts'])} hosts"),
                            "REPEATABLE_SAME_HOST": gate("OPEN", "one host only: repeatability, not reproducibility"),
                            "INSUFFICIENT_BUILDS": gate("OPEN", "fewer than two builds"),
                            "NOT_REPRODUCIBLE": gate("FAIL", "bytes differ")}[comparison["verdict"]]
    g["strip_and_build_id"] = (gate("PASS", "stripped, no debug, build-id present") if all(not i["has_symtab"] and not i["has_debug"] and i["build_id"] for i in infos)
                               else gate("FAIL", "symtab/debug sections present or build-id missing"))
    paths = sorted({p for i in infos for p in i["embedded_paths"]})
    g["no_embedded_paths"] = gate("PASS", "none") if not paths else gate("FAIL", f"build paths embedded, e.g. {paths[:3]}")
    rp = sorted({r for i in infos for r in (i["elf"].get("rpath") or []) + (i["elf"].get("runpath") or [])})
    g["rpath_clean"] = gate("PASS", "none") if not rp else gate("FAIL", f"RPATH/RUNPATH {rp}")
    for key, name, limit in (("glibc", "glibc_floor", GLIBC_LIMIT), ("glibcxx", "libstdcxx_floor", GLIBCXX_LIMIT)):
        floors = [_ver(i["elf"].get("floors", {}).get(key)) for i in infos]
        worst = max((f for f in floors if f), default=None)
        label = ".".join(map(str, worst)) if worst else None
        if worst is None:
            g[name] = gate("OPEN", "no versioned symbols found; floor unknown")
        elif worst > limit:
            g[name] = gate("FAIL", f"floor {label} exceeds the claimable {'.'.join(map(str, limit))}; portable only to hosts at or above {label}")
        else:
            g[name] = gate("PASS", f"floor {label}")
    g["sm120_only"] = (gate("PASS", "SASS 120 only") if all(i["arch_class"] == "SM120_ONLY" for i in infos)
                       else gate("FAIL", f"arch classes {sorted({i['arch_class'] for i in infos})}"))
    statics = any(i["static_cudart"] for i in infos)
    g["cudart_license"] = (gate("PASS", "no static CUDA runtime detected") if not statics else
                           gate("PASS", "static cudart; redistribution terms reviewed") if cudart_license_reviewed else
                           gate("OPEN", "static cudart detected; NVIDIA CUDA EULA redistribution attachment not recorded as reviewed"))
    have = []
    for label, path in (("NOTICE", notice), ("SBOM", sbom)):
        if path is None or not path.is_file() or path.stat().st_size == 0:
            have.append(label)
    g["notice_sbom"] = gate("PASS", "NOTICE and SBOM present") if not have else gate("OPEN", f"missing: {have}")
    return g


def release_admissible(g: dict) -> bool:
    return all(v["status"] == "PASS" for v in g.values())


def load_build(path: pathlib.Path) -> dict:
    blob = path.read_bytes()
    if path.suffix == ".whl":
        raise SystemExit("wheels are audited with audit_vllm_wheel.py; pass the extracted shared object for a bytes comparison")
    info = analyse(blob)
    info["sections"] = section_hashes(blob)
    info["file"] = path.name
    return info


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--build", action="append", required=True, metavar="HOST_ID=PATH")
    ap.add_argument("--notice", type=pathlib.Path)
    ap.add_argument("--sbom", type=pathlib.Path)
    ap.add_argument("--cudart-license-reviewed", action="store_true")
    ap.add_argument("--out")
    ap.add_argument("--strict", action="store_true", help="exit 1 unless every gate PASSes")
    args = ap.parse_args(argv)
    builds: dict[str, list[dict]] = {}
    for item in args.build:
        host, sep, path = item.partition("=")
        if not sep or not host or not re.fullmatch(r"[\w.-]{1,64}", host):
            raise SystemExit(f"--build expects HOST_ID=PATH, got {item!r}")
        builds.setdefault(host, []).append(load_build(pathlib.Path(path)))
    comparison = compare(builds)
    g = gates(builds, comparison, args.notice, args.sbom, args.cudart_license_reviewed)
    report = {"schema": "atalla.native_qualification/1", "comparison": comparison, "gates": g, "release_admissible": release_admissible(g),
              "builds": {h: [{k: v for k, v in i.items() if k != "sections"} for i in items] for h, items in sorted(builds.items())}}
    text = json.dumps(report, indent=1, sort_keys=True) + "\n"
    pathlib.Path(args.out).write_text(text) if args.out else sys.stdout.write(text)
    return 1 if (args.strict and not report["release_admissible"]) else 0


if __name__ == "__main__":
    sys.exit(main())

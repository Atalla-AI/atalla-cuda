#!/usr/bin/env python3
"""Archive a built library with its provenance. Status starts as UNVALIDATED."""

import argparse
import datetime
import hashlib
import json
import re
import subprocess
import sys
import tarfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from preflight import preflight  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
NAME = "atalla_cuda-0.1.0-sm120-linux-x86_64"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(*command) -> str:
    return subprocess.run(command, capture_output=True, text=True, check=True, cwd=ROOT).stdout.strip()


def source_digest() -> str:
    files = sorted(p for d in ("include", "src") for p in (ROOT / d).rglob("*") if p.is_file())
    digest = hashlib.sha256()
    for file in [*files, ROOT / "CMakeLists.txt"]:
        digest.update(file.relative_to(ROOT).as_posix().encode() + b"\0" + file.read_bytes())
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "dist")
    args = parser.parse_args()
    inspection = run("bash", "scripts/inspect_binary.sh", str(args.library.resolve()))
    environment = preflight()
    glibc = re.findall(r"GLIBC_([\d.]+)", inspection)
    evidence = {
        "name": NAME,
        "git_commit": run("git", "rev-parse", "HEAD"),
        "git_dirty": bool(run("git", "status", "--porcelain", "--untracked-files=no")),
        "source_sha256": source_digest(),
        "built_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "compiler": environment["nvcc"],
        "cuda_toolkit": environment["nvcc"],
        "target_architecture": "sm_120",
        "compiler_flags": "-DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120-real",
        "python_abi": "none (C ABI loaded with ctypes)",
        "os": environment["os"],
        "glibc_build_host": environment["glibc"],
        "glibc_required": glibc[-1] if glibc else None,
        "artifact_sha256": sha256(args.library),
        "binary_inspection": inspection.splitlines(),
        "gpu_validation": "UNVALIDATED",
    }
    args.output.mkdir(parents=True, exist_ok=True)
    record = args.output / f"{NAME}.evidence.json"
    record.write_text(json.dumps(evidence, indent=2) + "\n")
    with tarfile.open(args.output / f"{NAME}.tar.gz", "w:gz") as archive:
        archive.add(args.library, "libatalla_cuda.so")
        archive.add(record, "evidence.json")
        archive.add(ROOT / "LICENSE", "LICENSE")
    print(args.output / f"{NAME}.tar.gz")


if __name__ == "__main__":
    main()

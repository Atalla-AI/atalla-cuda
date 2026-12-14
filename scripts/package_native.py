#!/usr/bin/env python3
"""Package an Atalla native library as a SEPARATE linux-x86_64 artifact (never a py3-none-any wheel). Runs on any machine; it never loads the library.

The archive is deterministic (sorted members, fixed mtime, root ownership) so the same inputs give the same bytes. Status stays EXPERIMENTAL here:
promotion needs the gates in the SDK/operations release checklist, not this script.
"""
import argparse
import hashlib
import io
import json
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EPOCH = 1797279714  # source commit timestamp, fixed so the archive bytes do not depend on when it was made
SCHEMA = "atalla.native-package/1"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sbom(manifest: dict, record: dict) -> dict:
    return {
        "bomFormat": "CycloneDX", "specVersion": "1.5", "version": 1,
        "metadata": {"component": {"type": "library", "name": manifest["name"], "version": "0.1.0", "hashes": [{"alg": "SHA-256", "content": manifest["sha256"]}],
                                   "licenses": [{"license": {"id": "Apache-2.0"}}]}},
        "components": [
            {"type": "library", "name": "NVIDIA CUDA Runtime (static)", "version": record.get("nvcc_release", "13.4"),
             "description": "linked statically by nvcc (-cudart static); redistribution terms must be reviewed against the CUDA EULA before any public release",
             "licenses": [{"license": {"name": "NVIDIA CUDA Toolkit EULA (review required)"}}], "scope": "required"},
            {"type": "library", "name": "libstdc++ / libgcc_s / glibc", "description": "dynamic system dependencies, NOT bundled", "scope": "excluded"},
        ],
    }


def build(library: Path, manifest_path: Path, record_path: Path, out: Path) -> Path:
    lib = library.read_bytes()
    manifest = json.loads(manifest_path.read_text())
    record = json.loads(record_path.read_text())
    if manifest["sha256"] != sha256(lib) or manifest["bytes"] != len(lib):
        raise SystemExit("the manifest does not describe this library")
    if manifest.get("sm") != ["sm_120"]:
        raise SystemExit("only sm_120 artifacts are packaged")
    evidence = {"schema": SCHEMA, "status": "EXPERIMENTAL", "source_commit": manifest["source_commit"],
                "build_scope": record.get("scope"), "verdict": record.get("verdict"), "fatbin": record.get("fatbin"), "nvcc": record.get("nvcc"),
                "source_tarball_sha256": record.get("source_tarball_sha256"), "gpu_validation": "see the evidence index; this archive does not assert it"}
    files = {
        "libatalla_cuda.so": (lib, 0o755),
        "MANIFEST.json": (json.dumps(manifest, indent=1, sort_keys=True).encode() + b"\n", 0o644),
        "SBOM.json": (json.dumps(sbom(manifest, record), indent=1, sort_keys=True).encode() + b"\n", 0o644),
        "EVIDENCE.json": (json.dumps(evidence, indent=1, sort_keys=True).encode() + b"\n", 0o644),
        "LICENSE": ((ROOT / "LICENSE").read_bytes(), 0o644),
        "NOTICE": ((ROOT / "NOTICE").read_bytes(), 0o644),
    }
    index = {name: {"sha256": sha256(data), "bytes": len(data)} for name, (data, _) in files.items()}
    files["FILES.json"] = (json.dumps({"schema": SCHEMA, "files": index}, indent=1, sort_keys=True).encode() + b"\n", 0o644)
    out.parent.mkdir(parents=True, exist_ok=True)
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w", format=tarfile.PAX_FORMAT) as archive:
        for name in sorted(files):
            data, mode = files[name]
            info = tarfile.TarInfo(f"atalla-cuda-native-sm120-linux-x86_64/{name}")
            info.size, info.mtime, info.mode, info.uid, info.gid, info.uname, info.gname = len(data), EPOCH, mode, 0, 0, "", ""
            archive.addfile(info, io.BytesIO(data))
    import gzip
    with open(out, "wb") as handle:
        with gzip.GzipFile(filename="", fileobj=handle, mode="wb", mtime=0, compresslevel=9) as zipped:
            zipped.write(raw.getvalue())
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--record", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    path = build(arguments.library, arguments.manifest, arguments.record, arguments.output)
    print(path, sha256(path.read_bytes()))

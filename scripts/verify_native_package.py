#!/usr/bin/env python3
"""Verify a native package WITHOUT extracting it to disk or loading the library. Returns a list of problems (empty = consistent).
Consistency is not GPU validation."""
import gzip
import hashlib
import io
import json
import sys
import tarfile

PREFIX = "atalla-cuda-native-sm120-linux-x86_64/"
EXPECTED = {"libatalla_cuda.so", "MANIFEST.json", "SBOM.json", "EVIDENCE.json", "LICENSE", "NOTICE", "FILES.json"}
MAX_MEMBER = 64 * 2**20


def read(path) -> dict[str, bytes]:
    members = {}
    with tarfile.open(fileobj=io.BytesIO(gzip.decompress(open(path, "rb").read())), mode="r:") as archive:
        for member in archive.getmembers():
            name = member.name
            if not name.startswith(PREFIX) or ".." in name.split("/") or not member.isreg() or member.size > MAX_MEMBER:
                raise ValueError(f"unsafe or unexpected member {name!r}")
            if member.uid != 0 or member.gid != 0 or member.mode & 0o022:
                raise ValueError(f"member {name!r} has unsafe ownership or mode")
            members[name[len(PREFIX):]] = archive.extractfile(member).read()
    return members


def verify(path) -> list[str]:
    try:
        files = read(path)
    except (ValueError, OSError, tarfile.TarError, EOFError) as error:
        return [str(error)]
    problems = []
    if set(files) != EXPECTED:
        return [f"unexpected members: {sorted(set(files) ^ EXPECTED)}"]
    index = json.loads(files["FILES.json"])["files"]
    for name, entry in index.items():
        if name not in files or hashlib.sha256(files[name]).hexdigest() != entry["sha256"] or len(files[name]) != entry["bytes"]:
            problems.append(f"{name} does not match FILES.json")
    manifest = json.loads(files["MANIFEST.json"])
    if hashlib.sha256(files["libatalla_cuda.so"]).hexdigest() != manifest["sha256"]:
        problems.append("library hash differs from MANIFEST.json")
    if manifest["sm"] != ["sm_120"]:
        problems.append("not an sm_120 artifact")
    if json.loads(files["EVIDENCE.json"]).get("status") != "EXPERIMENTAL":
        problems.append("status is not EXPERIMENTAL")
    return problems


if __name__ == "__main__":
    found = verify(sys.argv[1])
    print("\n".join(found) or "consistent (this does not prove GPU correctness)")
    sys.exit(1 if found else 0)

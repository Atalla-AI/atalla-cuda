#!/usr/bin/env python3
"""Check an archive against its own evidence without extracting or loading it."""

import hashlib
import json
import sys
import tarfile


def verify(path: str) -> list[str]:
    problems = []
    with tarfile.open(path, "r:gz") as archive:
        names = archive.getnames()
        if sorted(names) != ["LICENSE", "evidence.json", "libatalla_cuda.so"]:
            return [f"unexpected members: {names}"]
        evidence = json.load(archive.extractfile("evidence.json"))
        library = archive.extractfile("libatalla_cuda.so").read()
    if hashlib.sha256(library).hexdigest() != evidence.get("artifact_sha256"):
        problems.append("library checksum does not match the evidence")
    if evidence.get("target_architecture") != "sm_120":
        problems.append("not an sm_120 artifact")
    if not any("sm_120." in line for line in evidence.get("binary_inspection", [])):
        problems.append("evidence does not show sm_120 device code")
    return problems


if __name__ == "__main__":
    found = verify(sys.argv[1])
    print("\n".join(found) or "consistent (this does not prove GPU correctness)")
    sys.exit(1 if found else 0)

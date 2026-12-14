"""List the CUDA architectures embedded in the shared objects of a wheel (CPU-only, no cuobjdump, nothing is loaded or executed).

Reads each .so's ELF sections and parses the .nv_fatbin entry headers (arch u32 at entry offset 28; kind 1 = PTX, 2 = ELF), the same
method used for the native library. Prints JSON: {"files": [{"name", "sha256", "elf": [...], "ptx": [...]}], "elf_archs", "ptx_archs"}.
A wheel is SM120-compiled only if every kernel library lists 120 and no other ELF arch; this is a build property, not a run result.
"""
import hashlib
import io
import json
import struct
import sys
import zipfile

MAGIC = 0xBA55ED50


def _sections(blob: bytes):
    if blob[:4] != b"\x7fELF" or blob[4] != 2 or blob[5] != 1:
        return {}
    shoff, = struct.unpack_from("<Q", blob, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", blob, 0x3A)
    headers = [struct.unpack_from("<IIQQQQIIQQ", blob, shoff + i * shentsize) for i in range(shnum)]
    names_off = headers[shstrndx][4]
    out = {}
    for h in headers:
        end = blob.index(b"\0", names_off + h[0])
        out[blob[names_off + h[0]:end].decode("latin1")] = (h[4], h[5])
    return out


def fatbin_archs(blob: bytes):
    sections = _sections(blob)
    if ".nv_fatbin" not in sections:
        return [], []
    offset, size = sections[".nv_fatbin"]
    data, elf, ptx, position = blob[offset:offset + size], set(), set(), 0
    while position + 16 <= len(data):
        magic, _version, header_size, body_size = struct.unpack_from("<IHHQ", data, position)
        if magic != MAGIC:
            break
        entry, end = position + header_size, position + header_size + body_size
        while entry + 32 <= end:
            kind, _pad, entry_header, entry_size = struct.unpack_from("<HHIQ", data, entry)
            arch, = struct.unpack_from("<I", data, entry + 28)
            (elf if kind == 2 else ptx).add(arch)
            entry += entry_header + entry_size
        position = end
    return sorted(elf), sorted(ptx)


def main(path: str) -> dict:
    files, elf_all, ptx_all = [], set(), set()
    with zipfile.ZipFile(path) as wheel:
        for info in wheel.infolist():
            if not info.filename.endswith(".so") or info.file_size > 1_500_000_000:
                continue
            blob = wheel.read(info)
            elf, ptx = fatbin_archs(blob)
            files.append({"name": info.filename, "sha256": hashlib.sha256(blob).hexdigest(), "elf": elf, "ptx": ptx})
            elf_all.update(elf)
            ptx_all.update(ptx)
    return {"wheel": path.rsplit("/", 1)[-1], "files": files, "elf_archs": sorted(elf_all), "ptx_archs": sorted(ptx_all),
            "note": "build property only; the runner has no GPU"}


if __name__ == "__main__":
    print(json.dumps(main(sys.argv[1]), indent=2))

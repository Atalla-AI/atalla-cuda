"""Synthetic wheel and ELF builders for the CPU tests. Nothing here is a real CUDA binary; the bytes only follow the layout the auditor parses."""
import base64
import hashlib
import io
import struct
import zipfile


def fatbin(sass=(), ptx=()):
    entries = b""
    for kind, archs in ((2, sass), (1, ptx)):
        for arch in archs:
            head = struct.pack("<HHIQ", kind, 0, 64, 0)
            head = head + b"\0" * (28 - len(head)) + struct.pack("<I", arch)
            entries += head + b"\0" * (64 - len(head))
    return struct.pack("<IHHQ", 0xBA55ED50, 1, 16, len(entries)) + entries


def elf(needed=(), soname=None, runpath=None, glibc=None, sass=None, ptx=(), machine=62):
    """ELF64 little-endian with .dynstr, .dynamic, optional .nv_fatbin and .shstrtab."""
    strings = b"\0"
    offsets = {}

    def add(text):
        nonlocal strings
        offsets[text] = len(strings)
        strings += text.encode() + b"\0"
    for item in list(needed) + [x for x in (soname, runpath) if x]:
        add(item)
    if glibc:
        add(f"GLIBC_{glibc}")
    dyn = b"".join(struct.pack("<qQ", 1, offsets[n]) for n in needed)
    if soname:
        dyn += struct.pack("<qQ", 14, offsets[soname])
    if runpath:
        dyn += struct.pack("<qQ", 29, offsets[runpath])
    dyn += struct.pack("<qQ", 0, 0)
    fat = fatbin(sass or (), ptx) if sass is not None else None
    names = [".dynstr", ".dynamic"] + ([".nv_fatbin"] if fat else []) + [".shstrtab"]
    shstr = b"\0"
    name_off = {}
    for n in names:
        name_off[n] = len(shstr)
        shstr += n.encode() + b"\0"
    bodies = {".dynstr": strings, ".dynamic": dyn, ".shstrtab": shstr}
    if fat:
        bodies[".nv_fatbin"] = fat
    blob = bytearray(b"\x7fELF" + bytes([2, 1, 1]) + b"\0" * 9)
    blob += struct.pack("<HHIQQQIHHHHHH", 3, machine, 1, 0, 0, 0, 0, 64, 0, 0, 64, len(names) + 1, len(names))
    place = {}
    for n in names:
        place[n] = len(blob)
        blob += bodies[n]
    while len(blob) % 8:
        blob += b"\0"
    shoff = len(blob)
    blob += b"\0" * 64
    for n in names:
        link = 1 if n == ".dynamic" else 0
        blob += struct.pack("<IIQQQQIIQQ", name_off[n], 3 if n in (".dynstr", ".shstrtab") else (6 if n == ".dynamic" else 1), 0, 0,
                            place[n], len(bodies[n]), link, 0, 8, 16 if n == ".dynamic" else 0)
    struct.pack_into("<Q", blob, 0x28, shoff)
    struct.pack_into("<HHH", blob, 0x3A, 64, len(names) + 1, len(names))
    return bytes(blob)


def wheel(path, files, name="vllm", version="0.25.1", tag="cp313-cp313-linux_x86_64", extra_dist=None, bad_record=False, requires=()):
    """Write a wheel; ``files`` maps member name -> bytes. Returns the path."""
    info = f"{name}-{version}.dist-info"
    meta = f"Metadata-Version: 2.4\nName: {name}\nVersion: {version}\n" + "".join(f"Requires-Dist: {r}\n" for r in requires) + "\n"
    members = dict(files)
    members[f"{info}/METADATA"] = meta.encode()
    members[f"{info}/WHEEL"] = f"Wheel-Version: 1.0\nRoot-Is-Purelib: false\nTag: {tag}\n".encode()
    rows = []
    for member, data in members.items():
        digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
        if bad_record and member.endswith(".py"):
            digest = "A" * 43
        rows.append(f"{member},sha256={digest},{len(data)}")
    rows.append(f"{info}/RECORD,,")
    members[f"{info}/RECORD"] = ("\n".join(rows) + "\n").encode()
    if extra_dist:
        members[f"{extra_dist}/METADATA"] = b"Name: other\n"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for member, data in members.items():
            z.writestr(member, data)
    return path

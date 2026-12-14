"""Reviewed molab-only reproducibility experiment for the SM120 data library (runs INSIDE a paired molab kernel; never on the laptop).

Builds the pinned source several times, each in a FRESH directory with a fresh TMPDIR and a fresh nvcc process (one compiler job at a time), under
three recipes, then compares bytes, ELF sections and embedded paths. It reports what it finds; it never claims more than same-host recipe repeatability
(one machine, one toolchain). Cross-host reproducibility needs a second environment and is NOT tested here. Nothing is installed or published.

  F0  the existing flags, fixed absolute path
  F1  controlled flags (prefix maps, no build-id, fixed random seed), fixed absolute path
  F2  the F1 flags at DIFFERENT absolute paths
Edit TAG for a new attempt. Pin this file's sha256 with `atalla_pair.py exec`.
"""
import hashlib, json, os, shutil, struct, subprocess, tarfile, time, urllib.request, zipfile, secrets

SHA = "9da65fcbce72312859ba624a58e84b46abab33db"
TAG = "repro1"
EPOCH = "1797279714"  # the source commit's timestamp: SOURCE_DATE_EPOCH
W = f"/tmp/atalla-repro-{TAG}"
assert not os.path.exists(W), "scratch directory must be new"
os.makedirs(W)
FIXED = f"{W}/fixed"  # reused (and deleted) between the fixed-path builds


def sh(cmd, env=None, cwd=None, timeout=900):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, env=env, cwd=cwd, timeout=timeout)
    return r.returncode, (r.stdout + r.stderr)


def h(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def sections(path):
    d = open(path, "rb").read()
    shoff, shentsize, shnum, shstrndx = struct.unpack_from("<Q", d, 40)[0], *struct.unpack_from("<HHH", d, 58)
    hdr = [struct.unpack_from("<IIQQQQIIQQ", d, shoff + i * 64) for i in range(shnum)]
    names = d[hdr[shstrndx][4]: hdr[shstrndx][4] + hdr[shstrndx][5]]
    out = {}
    for s in hdr:
        name = names[s[0]: names.index(b"\0", s[0])].decode()
        out[name] = hashlib.sha256(d[s[4]: s[4] + s[5]] if s[1] != 8 else b"").hexdigest()[:16]
    return out


def fatbin_archs(path):
    """Embedded GPU architectures from the .nv_fatbin entry headers (kind 1=PTX, 2=ELF; arch = u32 at entry offset 28). No cuobjdump needed."""
    d = open(path, "rb").read()
    shoff = struct.unpack_from("<Q", d, 40)[0]
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", d, 58)
    hdr = [struct.unpack_from("<IIQQQQIIQQ", d, shoff + i * 64) for i in range(shnum)]
    names = d[hdr[shstrndx][4]: hdr[shstrndx][4] + hdr[shstrndx][5]]
    result = {"parse_ok": False, "elf": [], "ptx": []}
    for s in hdr:
        if names[s[0]: names.index(b"\0", s[0])] != b".nv_fatbin":
            continue
        blob = d[s[4]: s[4] + s[5]]
        pos = 0
        while pos + 16 <= len(blob) and struct.unpack_from("<I", blob, pos)[0] == 0xBA55ED50:
            fat_size = struct.unpack_from("<Q", blob, pos + 8)[0]
            end, p = pos + 16 + fat_size, pos + 16
            while p + 32 <= end:
                kind, _ver, header_size, padded = struct.unpack_from("<HHIQ", blob, p)
                arch = struct.unpack_from("<I", blob, p + 28)[0]
                (result["elf"] if kind == 2 else result["ptx"] if kind == 1 else []).append(arch)
                p += header_size + padded
            pos = (end + 7) & ~7
            result["parse_ok"] = True
    result["elf"], result["ptx"] = sorted(set(result["elf"])), sorted(set(result["ptx"]))
    return result


rec = {"commit": SHA, "tag": TAG, "scope": "same-host recipe repeatability; one machine, one toolchain; NOT cross-host reproducibility"}
rec["nvcc"] = sh("nvcc --version | tail -2")[1].strip()
rec["gxx"] = sh("g++ --version | head -1")[1].strip()
tgz = f"{W}/src.tgz"
urllib.request.urlretrieve(f"https://codeload.github.com/Atalla-AI/atalla-cuda/tar.gz/{SHA}", tgz)
rec["source_tarball_sha256"] = h(tgz)
FILES = ("src/runtime/runtime.cu", "src/kernels/row_fingerprint.cu", "src/kernels/numeric_quality_scan.cu")


def build(label, recipe, where):
    shutil.rmtree(where, ignore_errors=True)
    os.makedirs(where)
    with tarfile.open(tgz) as t:
        for m in t.getmembers():
            assert not m.name.startswith("/") and ".." not in m.name.split("/") and not m.issym() and not m.islnk(), m.name
        t.extractall(where, filter="data")
    root = f"{where}/atalla-cuda-{SHA}"
    tmp = f"{W}/tmp-{label}-{secrets.token_hex(3)}"
    os.makedirs(tmp)
    out = f"{where}/libatalla_cuda.so"
    cmd = f"nvcc -std=c++17 -gencode arch=compute_120,code=sm_120 -cudart static -Xcompiler -fPIC -shared -I {root}/include "
    if recipe == "F0":
        cmd += f"-Xcompiler -ffile-prefix-map={root}=. "
    else:
        cmd += (f"-Xcompiler -ffile-prefix-map={root}=. -Xcompiler -fdebug-prefix-map={root}=. -Xcompiler -ffile-prefix-map={tmp}=/tmp/x "
                f"-Xcompiler -frandom-seed=atalla -Xlinker --build-id=none ")
    cmd += " ".join(f"{root}/{f}" for f in FILES) + f" -o {out}"
    env = dict(os.environ, SOURCE_DATE_EPOCH=EPOCH, TMPDIR=tmp, LC_ALL="C", TZ="UTC")
    t0 = time.time()
    rc, text = sh(cmd, env=env, cwd=where)
    entry = {"label": label, "recipe": recipe, "where": where, "rc": rc, "seconds": round(time.time() - t0, 1), "cmd_has_abs_root": root in cmd}
    if rc != 0:
        entry["tail"] = text[-500:]
        return entry, None
    stripped = f"{where}/libatalla_cuda.stripped.so"
    sh(f"strip --strip-unneeded -o {stripped} {out}")
    entry.update(bytes=os.path.getsize(out), sha256_unstripped=h(out), sha256_stripped=h(stripped), sections=sections(out), sections_stripped=sections(stripped),
                 path_strings={p: open(out, "rb").read().count(p.encode()) for p in ("/tmp/", "atalla-repro", "tmpxft", where.rsplit("/", 1)[-1])})
    keep = f"{W}/keep-{label}.so"
    shutil.copy(stripped, keep)
    shutil.rmtree(where, ignore_errors=True)
    shutil.rmtree(tmp, ignore_errors=True)
    return entry, (out and keep)


builds, kept = [], {}
plan = [("F0-a", "F0", FIXED), ("F0-b", "F0", FIXED), ("F1-a", "F1", FIXED), ("F1-b", "F1", FIXED), ("F2-a", "F1", f"{W}/dir-a-{secrets.token_hex(3)}"),
        ("F2-b", "F1", f"{W}/dir-b-{secrets.token_hex(3)}"), ("F2-c", "F1", f"{W}/dir-c-{secrets.token_hex(3)}")]
for label, recipe, where in plan:
    entry, keep = build(label, recipe, where)
    builds.append(entry)
    if keep:
        kept[label] = keep
rec["builds"] = builds
groups = {}
for b in builds:
    if b["rc"] == 0:
        key = b["label"].split("-")[0]
        groups.setdefault(key, []).append(b)
verdict = {}
for key, items in groups.items():
    verdict[key] = {"n": len(items), "unstripped_identical": len({i["sha256_unstripped"] for i in items}) == 1, "stripped_identical": len({i["sha256_stripped"] for i in items}) == 1,
                    "differing_sections_unstripped": sorted({s for i in items for s in i["sections"] if len({j["sections"].get(s) for j in items}) > 1}),
                    "differing_sections_stripped": sorted({s for i in items for s in i["sections_stripped"] if len({j["sections_stripped"].get(s) for j in items}) > 1})}
rec["verdict"] = verdict
first = next(iter(kept.values()), None)
if first:
    rec["fatbin"] = fatbin_archs(first)
    rec["fatbin_note"] = "header parse of .nv_fatbin (arch 120 = sm_120; kind ELF/PTX); cuobjdump was not available"
rec["all_stripped_hashes"] = sorted({b["sha256_stripped"] for b in builds if b["rc"] == 0})
os.makedirs(f"{W}/ev/x", exist_ok=True)
with zipfile.ZipFile(f"{W}/ev/x/repro-evidence.zip", "w", zipfile.ZIP_DEFLATED) as z:
    z.writestr("record.json", json.dumps(rec, indent=1))
    for label, path in kept.items():
        z.write(path, f"lib/{label}.stripped.so")
print("REPRO", json.dumps({"verdict": verdict, "hashes": rec["all_stripped_hashes"], "fatbin": rec.get("fatbin"), "rcs": [b["rc"] for b in builds]}))
print("EVIDENCE_DIR", f"{W}/ev")

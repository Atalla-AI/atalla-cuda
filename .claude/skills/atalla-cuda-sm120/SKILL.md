---
name: atalla-cuda-sm120
description: Build, test and (only after all gates) package Atalla's native CUDA library for Blackwell SM120 inside a paired molab GPU kernel, with exact hash continuity and honest scope labels. Use when changing atalla-cuda, reproducing the SM120 build, or deciding whether a native binary may be published.
---

# Native CUDA SM120 (atalla-cuda)

Never compile or run CUDA locally. All builds happen in a paired molab kernel (`atalla-molab-pair` preflight first: RTX PRO 6000 Blackwell, CC 12.0). The molab image has `nvcc` (13.4) and g++ but usually **no cmake and no cuobjdump**: use the reviewed direct-nvcc script, not an installer.

## Build + correctness (one attempt = one new scratch dir)
1. Pin the script: `sha256sum scripts/molab_direct_build.py`; run it with `python3.13 "$ATALLA_PROJECT/_scripts/atalla_pair.py" exec scripts/molab_direct_build.py --sha256 <hex>`. Bump `TAG`/`SHA` in the script via a reviewed commit for a new attempt.
2. The script records: source tarball sha, per-source sha, full nvcc command (`-gencode arch=compute_120,code=sm_120 -cudart static`, single process), compiler versions, ELF facts (`readelf -d/-V`, `nm -D`), CPU tests (12), smoke (1) and GPU correctness (7), and the library sha256 **after build, before smoke, before correctness, final** - all four must be equal; never rebuild between checks.
3. Retrieve the binary in <=200 KB base64 chunks (console output truncates), verify the size/sha locally, then **round-trip** the local copy back to a new remote directory and rerun the tests against exactly those bytes.
4. `cuobjdump` absent => architecture inspection is `NOT_RUN`; compile flags plus on-device execution are *limited* evidence, not proof of the embedded targets. Distinguish `sm_120`, `sm_120a`, PTX.

## Reproducibility and portability (measured 2026-12-15)
Same source tarball and flags produced a *different* binary hash under a different scratch path (`813cd06a...` vs `83637ce9...`): the build is **not** bit-reproducible across paths - never compare binary hashes across attempts; compare the packaged bytes only. The library needs glibc >= 2.34 and `libstdc++`/`libgcc_s`; it was built and tested on glibc 2.41 under gVisor, which is not Ubuntu 24 (glibc 2.39): do not claim manylinux portability without an audit.

## Publication gates (all required; otherwise keep a local experimental candidate)
exact packaged bytes validated on a fresh remote install/load; selector and loader regression tests (platform, SM, ABI, glibc, missing symbols, tampered or duplicate artifact, changed hash) with fail-closed behavior and explicit opt-in; license review; descriptor with source commit, recipe, compiler, platform, glibc floor, SM target, hashes, evidence scope; never under a `py3-none-any` wheel identity; no NVIDIA libraries bundled. Destinations (founder-authorized): GitHub Releases of `Atalla-AI/atalla` and the `waqasm86/Atalla-AI` Hugging Face repository, same bytes and sha, immutable revision read back. Label `experimental, molab-only` until portability is audited.

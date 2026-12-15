# Atalla-owned vLLM build for SM120

Status: **compile-only workflow; `INFERENCE_NOT_RUN`**. Nothing here is GPU or inference evidence.

- Source: vllm-project/vllm tag `v0.25.1`, commit `752a3a504485790a2e8491cacbb35c137339ad34` (Apache-2.0). The workflow refuses any other commit.
- Where: `.github/workflows/build-vllm-sm120.yml`, manual start only, one job on the standard GitHub-hosted `ubuntu-24.04` runner of this **public** repository (not billed;
  the job refuses to run if the repository becomes private). Bounded at 345 minutes, `contents: read`, seven-day artifact retention. It records `nproc`, memory and disk at run time.
- Toolchain: CUDA 13.0.2 devel image pinned by digest, `torch==2.11.0` (cu130) in a build-only venv on the runner (never the molab environment), `TORCH_CUDA_ARCH_LIST=12.0`.
- Output: a wheel, its SHA-256 and `scripts/inspect_wheel_archs.py` output (embedded SASS/PTX architectures from the fatbin headers). The wheel is not published by the workflow.
- Why a wheel alone is not enough: vLLM 0.25.1's own `requirements/cuda.txt` pins `numba==0.65.0`, `apache-tvm-ffi==0.1.9`, `nvidia-cutlass-dsl[cu13]==4.5.2`
  (plus tilelang, flashinfer and others). Installing it beside molab's baseline would change protected packages; the dependency planner reports BLOCKED, and the
  RAPIDS stack conflicts with the `numba` pin. Serving therefore belongs on a separate GPU host with its own environment, never inside the molab notebook.
- Gates before any label above `INFERENCE_NOT_RUN`: the wheel installs in an isolated serving environment on an SM120 host, serves the pinned model through the Atalla transport, and
  the record passes `atalla-actions` evidence admission (`VLLM_SM120_VALIDATED` needs engine `vllm`, an SM120 device, the Atalla serving path and passed checks).

## Run 49426073820 (2026-12-15): the runner was lost, not a compile error
The first complete attempt (3 parallel jobs, the container's default Python) ran 56 minutes in "Compile for SM120 only" and ended with
"The hosted runner lost communication with the server" (resource starvation). No build log and no artifact survived, so **nothing about this
build is evidence**: no wheel, no interpreter or ABI record, no architecture inspection. The status stays `INFERENCE_NOT_RUN` / no artifact.

Changes for the next attempt: Python 3.13 is provisioned explicitly (deadsnakes) and recorded; default `max-jobs` is 2 with `NVCC_THREADS=1`;
a memory watchdog stops the build while the runner is alive when available memory drops below 700 MiB, so the log is uploaded; the
artifact upload runs even on failure. If the build still cannot fit the free runner within its limits, the correct conclusion is
`BLOCKED_RESOURCE` (an authorized larger or separate build host is then required), not a retry loop.

## Run 49435320048 (2026-12-15): compiled, not installable in molab
Result: wheel `vllm-0.1.dev1+g752a3a504-cp313-cp313-linux_x86_64.whl`, sha256 `85faf4de42215be98d5224f55ab858b50c4e48765c276512059c72b5085821c3`,
Python 3.13.18, 115 minutes. Findings: (1) version metadata is `0.1.dev1+...` because the checkout has no tag; the recipe now sets
`SETUPTOOLS_SCM_PRETEND_VERSION=0.25.1` (takes effect on the next build). (2) `TORCH_CUDA_ARCH_LIST=12.0` did not make the wheel SM120-only: ELF 75/80/89/90/120
and PTX 75/80/89/90 are present, so vLLM's own CMake adds architectures for some kernels; an Atalla-owned patch or flag is still to be written.
(3) Its 75 requirements conflict with the protected molab baseline exactly like the PyPI wheel (numba, setuptools, apache-tvm-ffi, nvidia-cutlass-dsl), so
the status was `BLOCKED_DEPENDENCY`: it must not be installed into molab, even with `--no-deps`. Patch 0002 (2026-12-16) resolves the closure: see below.

## Recipe, patch series and tools (2026-12-16)
Everything the next build needs is versioned in `recipes/vllm-sm120/`: `recipe.json` (source commit, patch hashes, CUDA image digest, torch, build command, environment, expected wheel identity, closure verdict) and `patches/`.
`scripts/build_vllm_sm120.py plan|build` validates the recipe, the pinned commit and each patch precondition, then runs the recorded command under a timeout and a cgroup-aware memory watchdog (process-group kill, log hash, build record).
`build` is refused unless `GITHUB_ACTIONS=true` and `ATALLA_APPROVED_BUILD_HOST=github-hosted-ci` agree; it never runs on a founder machine or in molab.
`scripts/audit_vllm_wheel.py` reads a wheel as bytes (ZIP safety, RECORD, one dist-info, tags, ELF NEEDED/RPATH/glibc/libstdc++ floors, fatbin architectures, optional baseline dependency conflicts). `scripts/qualify_native_sm120.py` compares builds from independent hosts and evaluates the release gates.

**Why a patch is needed.** At the pinned commit `CMakeLists.txt` includes DeepGEMM, FMHA-SM100, FlashMLA and vllm-flash-attn unconditionally; there is no supported switch. Patch 0001 adds `ATALLA_SM120_SKIP_EXTERNALS` (default OFF, so the file is unchanged unless the recipe sets it). It applies cleanly to the pinned file (CPU-tested against the recorded SHA-256 precondition).
**Version.** The recipe sets `VLLM_VERSION_OVERRIDE=0.25.1+atalla.sm120.1`; the override also bypasses upstream's automatic `+cuNNN` suffix logic. The distribution name stays `vllm` (a rename would break every `Requires-Dist: vllm`); an installer must refuse when another `vllm` distribution exists.

**Static audit of run 49435320048 by the new tool** (wheel sha256 `85faf4de…21c3`, evidence `evidence/2026-12-16/vllm-run-49435320048-audit/`): verdict FINDINGS (version metadata `0.1.dev1+g752a3a504`), architecture `MULTI_ARCH`; the glibc floor is 2.38; 98 `Requires-Dist` lines in total (75 unconditional).
Open question, not resolved by patch 0001: the header parser reports SASS 80/89/90 inside `_C_stable_libtorch` and SASS 80 inside `_moe_C_stable_libtorch`, although only `12.0` was requested; vLLM's per-kernel lists and loose-intersection rules are the suspected cause, and the parser reports FA3 as arch 75, which is implausible for a Hopper library.
The header parser is therefore not authoritative: the workflow now records `cuobjdump --list-elf --list-ptx` per extension. No `SM120_ONLY` claim is made until that output and the audit agree. The recipe has **not** been dispatched: the runtime closure is `BLOCKED_DEPENDENCY` for molab, so a new compile would not make the wheel installable there.

## Runtime dependency closure (2026-12-16)
`scripts/analyze_import_closure.py` classifies every import of the pinned source from the AST (module level, import-error guarded, lazy, type-checking) and follows only the edges that run at import time; nothing is imported or executed. Result for vLLM 0.25.1 (1,966 modules): `numba`, `cutlass`, `quack`, `flashinfer`, `tilelang`, `tokenspeed_mla`, `torchvision`, `torchaudio` are lazy; `torchcodec` is guarded; `tvm_ffi`, `llvmlite`, `setuptools`, `pkg_resources` are not imported at all; `triton` is required at import. This is import-time evidence only, not proof that a lazy feature works.
Patch `0002-atalla-runtime-requirements.patch` turns the exact pins into ranges the protected baseline satisfies (numba >=0.65.0, apache-tvm-ffi >=0.1.9, nvidia-cutlass-dsl >=4.4.2, setuptools without the <81 cap) and drops the packages that cannot coexist with it. FlashInfer 0.6.13 needs nvidia-cutlass-dsl >=4.5.0 and therefore cannot be a dependency of this build. A pip dry run of the patched requirements against the recorded molab snapshot changes 0 baseline packages and adds 47. The features behind the relaxed or dropped pins are not claimed until a real inference run exercises them.

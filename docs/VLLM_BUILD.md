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

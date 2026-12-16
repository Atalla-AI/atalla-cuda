#!/usr/bin/env python3.13
"""Validated, bounded build driver for the Atalla-owned vLLM SM120 recipe (recipes/vllm-sm120/recipe.json).

Subcommands
  plan    validate the recipe, the pinned source tree and the patch series, then write an immutable input manifest. Builds nothing.
  build   apply the patches and run the recorded compile command under a time limit and a memory watchdog. Refused unless the host is
          explicitly approved (see APPROVED_HOSTS) - never runs on a founder machine; molab only when ATALLA_MOLAB_BUILD=1 is set by the paired session.

The driver uses only the standard library and the system interpreter that runs it. It never creates an environment, installs a package
or changes anything outside --work. The compile command itself is whatever the recipe records (pip wheel --no-deps --no-build-isolation,
a build-only flag on an isolated CI host); it says nothing about the runtime dependency closure.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import platform
import re
import signal
import subprocess
import sys
import threading
import time

# molab-gpu: the founder's own paired molab notebook (2026-12-16 order), compiling in a separate build venv under /tmp that never touches the managed Python.
APPROVED_HOSTS = {"github-hosted-ci": ("GITHUB_ACTIONS", "true"), "molab-gpu": ("ATALLA_MOLAB_BUILD", "1")}
ENV_PASSTHROUGH = ("PATH", "HOME", "LANG", "LC_ALL", "TMPDIR", "CUDA_HOME", "CCACHE_DIR")
SCRIPTS_DIR = pathlib.Path(__file__).resolve().parent
REQUIRED = ("source", "patches", "toolchain", "build", "expected_wheel", "closure")


class RecipeError(Exception):
    pass


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_recipe(path: pathlib.Path) -> dict:
    try:
        recipe = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise RecipeError(f"recipe unreadable: {exc}") from exc
    missing = [k for k in REQUIRED if k not in recipe]
    if missing:
        raise RecipeError(f"recipe lacks {missing}")
    if recipe.get("schema") != "atalla.vllm_build_recipe/1":
        raise RecipeError(f"unsupported schema {recipe.get('schema')!r}")
    commit = recipe["source"].get("commit", "")
    if len(commit) != 40 or any(c not in "0123456789abcdef" for c in commit):
        raise RecipeError("source.commit must be a full lowercase SHA-1")
    if recipe["build"]["timeout_minutes"] > 360:
        raise RecipeError("timeout above the 360-minute host limit")
    for patch in recipe["patches"]:
        if ".." in pathlib.PurePosixPath(patch["file"]).parts or patch["file"].startswith("/"):
            raise RecipeError(f"patch path escapes the recipe: {patch['file']}")
    return recipe


def git(args: list[str], cwd: pathlib.Path) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-c", "safe.directory=*", *args], cwd=cwd, capture_output=True, text=True, timeout=120)


def verify_inputs(recipe: dict, recipe_dir: pathlib.Path, source: pathlib.Path) -> list[str]:
    """Every precondition that can be checked without compiling. Returns problems (empty = ready)."""
    problems = []
    head = git(["rev-parse", "HEAD"], source)
    if head.returncode != 0 or head.stdout.strip() != recipe["source"]["commit"]:
        problems.append(f"SOURCE_COMMIT: {head.stdout.strip() or head.stderr.strip()!r} != {recipe['source']['commit']}")
    status = git(["status", "--porcelain", "--untracked-files=no"], source)
    if status.stdout.strip():
        problems.append("SOURCE_DIRTY: tracked files already differ from the pinned commit")
    for rel, want in sorted(recipe["source"]["preconditions"].items()):
        target = source / rel
        have = sha256_file(target) if target.is_file() else None
        if have != want:
            problems.append(f"PRECONDITION: {rel} is {have}, expected {want}")
    for patch in recipe["patches"]:
        path = recipe_dir / patch["file"]
        if not path.is_file():
            problems.append(f"PATCH_MISSING: {patch['file']}")
        elif sha256_file(path) != patch["sha256"]:
            problems.append(f"PATCH_HASH: {patch['file']}")
        elif git(["apply", "--check", str(path)], source).returncode != 0:
            problems.append(f"PATCH_DOES_NOT_APPLY: {patch['file']}")
    t = recipe.get("source_transform")
    if t:
        for key in ("script", "policy"):
            f = SCRIPTS_DIR / pathlib.PurePosixPath(t[key]).name
            if not f.is_file():
                problems.append(f"TRANSFORM_MISSING: {t[key]}")
            elif sha256_file(f) != t[f"{key}_sha256"]:
                problems.append(f"TRANSFORM_HASH: {t[key]}")
    return problems


def mem_available_mib(meminfo="/proc/meminfo", cgroup="/sys/fs/cgroup") -> int | None:
    """MemAvailable, reduced to the cgroup headroom when a cgroup v2 limit applies."""
    values = []
    try:
        for line in pathlib.Path(meminfo).read_text().splitlines():
            if line.startswith("MemAvailable:"):
                values.append(int(line.split()[1]) // 1024)
    except OSError:
        pass
    try:
        limit = pathlib.Path(cgroup, "memory.max").read_text().strip()
        if limit != "max":
            used = int(pathlib.Path(cgroup, "memory.current").read_text().strip())
            values.append((int(limit) - used) // (1024 * 1024))
    except (OSError, ValueError):
        pass
    return min(values) if values else None


PER_JOB_PEAK_MIB = 7168   # measured: with 14,882 MiB available, two jobs fell to 409 MiB (run 49665223259's predecessors), i.e. a heavy CUDA translation unit peaks near 7 GiB
RESERVE_MIB = 1536        # headroom for the OS, ninja, ld and the rust build that runs next to nvcc


def effective_cpus(cgroup="/sys/fs/cgroup") -> int:
    """CPUs this process may actually use: scheduler affinity, reduced by a cgroup v2 cpu.max quota. Never os.cpu_count() / nproc --all."""
    n = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    try:
        quota, period = pathlib.Path(cgroup, "cpu.max").read_text().split()[:2]
        if quota != "max":
            n = min(n, max(1, int(int(quota) / int(period))))
    except (OSError, ValueError):
        pass
    return max(1, n)


def safe_jobs(cpus: int, mem_available: int | None, allowed=(1, 2, 3, 4), per_job=PER_JOB_PEAK_MIB, reserve=RESERVE_MIB) -> int:
    """Largest allowed job count whose worst-case memory (per_job each, plus reserve) fits the memory available now; at least the smallest allowed.
    Unknown memory is treated as the smallest allowed count: a guess is never a licence to parallelise."""
    if mem_available is None:
        return min(allowed)
    by_memory = max(0, (mem_available - reserve) // per_job)
    return max(min(allowed), min(max(allowed), cpus, by_memory))


def host_facts() -> dict:
    return {"python": platform.python_version(), "implementation": platform.python_implementation(), "machine": platform.machine(),
            "system": platform.system(), "cpu_count": os.cpu_count(), "mem_available_mib": mem_available_mib(),
            "affinity": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
            "effective_cpus": effective_cpus(), "nproc_all": os.cpu_count()}


def build_env(recipe: dict, max_jobs: int, base: dict | None = None) -> dict:
    base = os.environ if base is None else base
    env = {k: base[k] for k in ENV_PASSTHROUGH if k in base}
    env.update(recipe["build"]["env"])
    env["MAX_JOBS"] = str(max_jobs)
    return env


def resolve_argv(recipe: dict, python: str, dist: pathlib.Path) -> list[str]:
    return [a.replace("{python}", python).replace("{dist}", str(dist)) for a in recipe["build"]["argv"]]


def make_plan(recipe: dict, recipe_dir: pathlib.Path, source: pathlib.Path, work: pathlib.Path, max_jobs: int, python: str) -> dict:
    if max_jobs not in recipe["build"]["max_jobs_allowed"]:
        raise RecipeError(f"max_jobs {max_jobs} not in {recipe['build']['max_jobs_allowed']}")
    inputs = {
        "recipe_sha256": sha256_file(recipe_dir / "recipe.json"),
        "source_commit": recipe["source"]["commit"],
        "patches": [{"file": p["file"], "sha256": p["sha256"]} for p in recipe["patches"]],
        "preconditions": recipe["source"]["preconditions"],
        "argv": resolve_argv(recipe, python, work / "dist"),
        "env": build_env(recipe, max_jobs, base={}),   # the recipe-controlled part only; passthrough names are recorded below
        "env_passthrough": list(ENV_PASSTHROUGH),
        "expected_wheel": recipe["expected_wheel"],
        "closure_verdict": recipe["closure"]["verdict"],
        "source_transform": ({k: recipe["source_transform"][k] for k in ("label", "script", "script_sha256", "policy", "policy_sha256")} if recipe.get("source_transform") else None),
    }
    digest = hashlib.sha256(json.dumps(inputs, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return {"schema": "atalla.vllm_build_plan/1", "plan_sha256": digest, "inputs": inputs, "host": host_facts(),
            "executed": False, "label": "PLAN_ONLY"}


def require_approved_host(label: str | None, env: dict | None = None) -> None:
    env = os.environ if env is None else env
    if label not in APPROVED_HOSTS:
        raise RecipeError(f"host {label!r} is not approved (allowed: {sorted(APPROVED_HOSTS)})")
    var, want = APPROVED_HOSTS[label]
    if env.get(var) != want or env.get("ATALLA_APPROVED_BUILD_HOST") != label:
        raise RecipeError(f"refusing to build: {var}={want!r} and ATALLA_APPROVED_BUILD_HOST={label!r} are both required")


NINJA_PROGRESS = re.compile(rb"\[(\d+)/(\d+)\]\s+(.{0,160})")


def read_progress(log_path, tail_bytes=65536) -> dict | None:
    """Last ninja step ``[done/total] action`` found in the tail of the log. A fact about the log, never an estimate of time left."""
    try:
        with open(log_path, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - tail_bytes))
            data = f.read()
    except OSError:
        return None
    found = NINJA_PROGRESS.findall(data)
    if not found:
        return None
    done, total, action = found[-1]
    return {"steps_done": int(done), "steps_total": int(total), "last_action": action.decode(errors="replace").strip()}


def run_bounded(argv, env, cwd, log_path, timeout_s, min_mem_mib, memory_reader=mem_available_mib, poll_s=2.0, progress_path=None, progress_every_s=60.0,
                emit=print) -> dict:
    """Run argv in its own process group; kill the whole group on timeout or when available memory drops below the floor."""
    start, reason, low = time.monotonic(), "EXIT", None
    stop = threading.Event()
    with open(log_path, "ab") as log:
        proc = subprocess.Popen(argv, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)

        def kill(why: str) -> None:
            nonlocal reason
            reason = why
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

        last_report = [start]

        def report(avail) -> None:
            now = time.monotonic()
            if progress_path is None or now - last_report[0] < progress_every_s:
                return
            last_report[0] = now
            info = {"elapsed_s": round(now - start), "mem_available_mib": avail, "min_mem_available_mib": low, **(read_progress(log_path) or {"steps_done": None})}
            try:
                pathlib.Path(progress_path).write_text(json.dumps(info, sort_keys=True) + "\n")
            except OSError:
                pass
            emit("progress " + json.dumps(info, sort_keys=True), flush=True)

        def watch() -> None:
            nonlocal low
            while not stop.wait(poll_s):
                avail = memory_reader()
                report(avail)
                if avail is not None:
                    low = avail if low is None else min(low, avail)
                    if avail < min_mem_mib:
                        kill("LOW_MEMORY")
                        return
                if time.monotonic() - start > timeout_s:
                    kill("TIMEOUT")
                    return
        watcher = threading.Thread(target=watch, daemon=True)
        watcher.start()
        code = proc.wait()
        stop.set()
        watcher.join(5)
        try:  # leftover children of a finished or killed leader
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    return {"exit_code": code, "reason": reason, "seconds": round(time.monotonic() - start, 1), "min_mem_available_mib": low,
            "log": str(log_path), "log_sha256": sha256_file(pathlib.Path(log_path))}


CCACHE_LAUNCHERS = "-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache"


def ccache_stats(env: dict) -> str | None:
    try:
        out = subprocess.run(["ccache", "-s"], env={**os.environ, **env}, capture_output=True, text=True, timeout=30)
        return out.stdout.strip()[-2000:] or None
    except (OSError, subprocess.SubprocessError):
        return None


def do_build(args, recipe, recipe_dir) -> int:
    require_approved_host(args.approve_host)
    source, work = pathlib.Path(args.source).resolve(), pathlib.Path(args.work).resolve()
    problems = verify_inputs(recipe, recipe_dir, source)
    if problems:
        print("\n".join(problems), file=sys.stderr)
        return 2
    work.mkdir(parents=True, exist_ok=True)
    plan = make_plan(recipe, recipe_dir, source, work, args.max_jobs, args.python)
    plan.update({"executed": True, "label": "COMPILE_ONLY_INFERENCE_NOT_RUN"})
    for patch in recipe["patches"]:
        applied = git(["apply", str(recipe_dir / patch["file"])], source)
        if applied.returncode != 0:
            print(applied.stderr, file=sys.stderr)
            return 2
    transform_report = None
    if recipe.get("source_transform"):
        sys.path.insert(0, str(SCRIPTS_DIR))
        import triton_attn_transform  # noqa: E402  (hash-verified in verify_inputs)
        transform_report = triton_attn_transform.apply_in_place(source)   # raises on an unexpected tree: no half-transformed build
        (work / "triton-attn-transform-report.json").write_text(json.dumps(transform_report, indent=1, sort_keys=True) + "\n")
        plan["source_transform"] = {"label": recipe["source_transform"]["label"], "summary": transform_report["summary"],
                                    "report_sha256": sha256_file(work / "triton-attn-transform-report.json")}
    env = build_env(recipe, args.max_jobs)
    if getattr(args, "ccache", False):
        env["CMAKE_ARGS"] = (env.get("CMAKE_ARGS", "") + " " + CCACHE_LAUNCHERS).strip()
        plan["ccache"] = {"enabled": True, "dir": env.get("CCACHE_DIR"), "cmake_args": CCACHE_LAUNCHERS}
    # written before the compile starts, so a cancelled or killed run still leaves its plan, host facts and parallelism choice behind
    plan["result"] = {"status": "RUNNING", "max_jobs": args.max_jobs, "jobs_source": getattr(args, "jobs_source", "explicit")}
    (work / "build-record.json").write_text(json.dumps(plan, indent=1, sort_keys=True) + "\n")
    result = run_bounded(plan["inputs"]["argv"], env, source, work / "build.log", recipe["build"]["timeout_minutes"] * 60,
                         recipe["build"]["min_mem_available_mib"], progress_path=work / "build-progress.json")
    if plan.get("ccache"):
        plan["ccache"]["stats"] = ccache_stats(env)
    wheels = sorted((work / "dist").glob("*.whl")) if (work / "dist").is_dir() else []
    plan["result"] = {**result, "max_jobs": args.max_jobs, "jobs_source": getattr(args, "jobs_source", "explicit"), "wheels": [{"name": w.name, "size": w.stat().st_size, "sha256": sha256_file(w)} for w in wheels]}
    plan["result"]["status"] = "BUILT" if result["exit_code"] == 0 and len(wheels) == 1 else "FAILED"
    (work / "build-record.json").write_text(json.dumps(plan, indent=1, sort_keys=True) + "\n")
    return 0 if plan["result"]["status"] == "BUILT" else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("plan", "build"):
        p = sub.add_parser(name)
        p.add_argument("--recipe", default=str(pathlib.Path(__file__).resolve().parent.parent / "recipes/vllm-sm120/recipe.json"))
        p.add_argument("--source", required=True, help="checkout of the pinned vLLM commit")
        p.add_argument("--work", required=True, help="output directory (log, dist/, records)")
        p.add_argument("--max-jobs", default=None, help="1..4, or 'auto' (effective CPUs and MemAvailable now; never nproc --all)")
        p.add_argument("--python", default=sys.executable)
        if name == "build":
            p.add_argument("--ccache", action="store_true", help="route the C/C++/CUDA compilers through ccache (CCACHE_DIR must be set) and record its statistics")
            p.add_argument("--approve-host", help=f"one of {sorted(APPROVED_HOSTS)}; the matching environment must also be set")
    args = ap.parse_args(argv)
    recipe_path = pathlib.Path(args.recipe).resolve()
    try:
        recipe = load_recipe(recipe_path)
        args.jobs_source = "explicit"
        if args.max_jobs == "auto":
            args.max_jobs = safe_jobs(effective_cpus(), mem_available_mib(), tuple(recipe["build"]["max_jobs_allowed"]))
            args.jobs_source = f"auto(effective_cpus={effective_cpus()}, mem_available_mib={mem_available_mib()}, per_job_mib={PER_JOB_PEAK_MIB})"
        elif args.max_jobs:
            args.max_jobs = int(args.max_jobs)
        else:
            args.max_jobs, args.jobs_source = recipe["build"]["max_jobs_default"], "recipe-default"
        if args.cmd == "build":
            return do_build(args, recipe, recipe_path.parent)
        problems = verify_inputs(recipe, recipe_path.parent, pathlib.Path(args.source).resolve())
        work = pathlib.Path(args.work).resolve()
        work.mkdir(parents=True, exist_ok=True)
        plan = make_plan(recipe, recipe_path.parent, pathlib.Path(args.source).resolve(), work, args.max_jobs, args.python)
        plan["input_problems"] = problems
        (work / "build-plan.json").write_text(json.dumps(plan, indent=1, sort_keys=True) + "\n")
        print(json.dumps({"plan_sha256": plan["plan_sha256"], "input_problems": problems, "closure_verdict": plan["inputs"]["closure_verdict"]}, indent=1))
        return 2 if problems else 0
    except RecipeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())

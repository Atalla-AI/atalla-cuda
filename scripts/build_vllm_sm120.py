#!/usr/bin/env python3.13
"""Validated, bounded build driver for the Atalla-owned vLLM SM120 recipe (recipes/vllm-sm120/recipe.json).

Subcommands
  plan    validate the recipe, the pinned source tree and the patch series, then write an immutable input manifest. Builds nothing.
  build   apply the patches and run the recorded compile command under a time limit and a memory watchdog. Refused unless the host is
          explicitly approved (see APPROVED_HOSTS) - never runs on a founder machine or inside molab.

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
import signal
import subprocess
import sys
import threading
import time

APPROVED_HOSTS = {"github-hosted-ci": ("GITHUB_ACTIONS", "true")}
ENV_PASSTHROUGH = ("PATH", "HOME", "LANG", "LC_ALL", "TMPDIR", "CUDA_HOME", "CCACHE_DIR")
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


def host_facts() -> dict:
    return {"python": platform.python_version(), "implementation": platform.python_implementation(), "machine": platform.machine(),
            "system": platform.system(), "cpu_count": os.cpu_count(), "mem_available_mib": mem_available_mib(),
            "affinity": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None}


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


def run_bounded(argv, env, cwd, log_path, timeout_s, min_mem_mib, memory_reader=mem_available_mib, poll_s=2.0) -> dict:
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

        def watch() -> None:
            nonlocal low
            while not stop.wait(poll_s):
                avail = memory_reader()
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
    env = build_env(recipe, args.max_jobs)
    result = run_bounded(plan["inputs"]["argv"], env, source, work / "build.log", recipe["build"]["timeout_minutes"] * 60,
                         recipe["build"]["min_mem_available_mib"])
    wheels = sorted((work / "dist").glob("*.whl")) if (work / "dist").is_dir() else []
    plan["result"] = {**result, "wheels": [{"name": w.name, "size": w.stat().st_size, "sha256": sha256_file(w)} for w in wheels]}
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
        p.add_argument("--max-jobs", type=int, default=None)
        p.add_argument("--python", default=sys.executable)
        if name == "build":
            p.add_argument("--approve-host", help=f"one of {sorted(APPROVED_HOSTS)}; the matching environment must also be set")
    args = ap.parse_args(argv)
    recipe_path = pathlib.Path(args.recipe).resolve()
    try:
        recipe = load_recipe(recipe_path)
        args.max_jobs = args.max_jobs or recipe["build"]["max_jobs_default"]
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

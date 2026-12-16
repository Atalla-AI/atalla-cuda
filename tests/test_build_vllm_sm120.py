import copy
import hashlib
import json
import os
import pathlib
import subprocess
import sys
import time

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import build_vllm_sm120 as b  # noqa: E402

REAL = ROOT / "recipes/vllm-sm120"


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def git(cwd, *args):
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=cwd, check=True, capture_output=True)


@pytest.fixture
def fake(tmp_path):
    """A tiny pinned 'source' repo, a patch for it and a recipe that points at both."""
    src, rec = tmp_path / "src", tmp_path / "recipe"
    (rec / "patches").mkdir(parents=True)
    src.mkdir()
    original = b"include(a)\ninclude(b)\n"
    (src / "CMakeLists.txt").write_bytes(original)
    git(src, "init", "-q")
    git(src, "add", ".")
    git(src, "commit", "-qm", "base")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=src, capture_output=True, text=True).stdout.strip()
    (src / "CMakeLists.txt").write_bytes(b"include(a)\nif(X)\ninclude(b)\nendif()\n")
    patch = subprocess.run(["git", "diff"], cwd=src, capture_output=True, text=True).stdout.encode()
    git(src, "checkout", "-q", ".")
    (rec / "patches/0001.patch").write_bytes(patch)
    recipe = json.loads((REAL / "recipe.json").read_text())
    recipe["source"].update({"commit": commit, "preconditions": {"CMakeLists.txt": sha(original)}})
    recipe.pop("source_transform", None)    # the transform needs a real vLLM tree; covered by test_transform_is_hash_pinned_and_applied_in_the_build
    recipe["patches"] = [{"file": "patches/0001.patch", "sha256": sha(patch), "targets": ["CMakeLists.txt"], "purpose": "t"}]
    recipe["build"]["argv"] = ["{python}", "-c", "import pathlib,sys; d=pathlib.Path(sys.argv[1]); d.mkdir(exist_ok=True); (d/'x-1-cp313-cp313-linux_x86_64.whl').write_bytes(b'w')", "{dist}"]
    (rec / "recipe.json").write_text(json.dumps(recipe))
    return src, rec, recipe


def test_real_recipe_is_valid_and_its_patch_hash_matches():
    recipe = b.load_recipe(REAL / "recipe.json")
    for p in recipe["patches"]:
        assert b.sha256_file(REAL / p["file"]) == p["sha256"]
    assert recipe["closure"]["verdict"] == "RESOLVES_DRY_RUN_UNVERIFIED"
    assert recipe["expected_wheel"]["version"] == recipe["build"]["env"]["VLLM_VERSION_OVERRIDE"]
    assert recipe["build"]["env"]["TORCH_CUDA_ARCH_LIST"] == "12.0" and recipe["toolchain"]["python_abi"] == "cp313"
    assert recipe["source"]["preconditions"]["CMakeLists.txt"] == "867b64c328f6d4901f6b28596594351efdda1484cc36ae4b5711a9575d6012f6"


def test_real_patch_only_touches_the_pinned_cmake_file():
    text = (REAL / "patches/0001-atalla-optional-externals.patch").read_text()
    assert [l for l in text.splitlines() if l.startswith("--- ")] == ["--- a/CMakeLists.txt"]
    assert "ATALLA_SM120_SKIP_EXTERNALS" in text and "qutlass" in text


@pytest.mark.parametrize("mutate,msg", [
    (lambda r: r["source"].update(commit="abc"), "full lowercase SHA-1"),
    (lambda r: r["build"].update(timeout_minutes=999), "timeout"),
    (lambda r: r["patches"][0].update(file="../evil.patch"), "escapes"),
    (lambda r: r.update(schema="x"), "schema"),
    (lambda r: r.pop("closure"), "lacks"),
])
def test_malformed_recipe_is_rejected(tmp_path, mutate, msg):
    recipe = json.loads((REAL / "recipe.json").read_text())
    mutate(recipe)
    path = tmp_path / "r.json"
    path.write_text(json.dumps(recipe))
    with pytest.raises(b.RecipeError, match=msg):
        b.load_recipe(path)


def test_unreadable_and_non_json_recipe(tmp_path):
    with pytest.raises(b.RecipeError):
        b.load_recipe(tmp_path / "missing.json")
    (tmp_path / "bad.json").write_text("{")
    with pytest.raises(b.RecipeError):
        b.load_recipe(tmp_path / "bad.json")


def test_verify_inputs_accepts_the_pinned_tree_and_flags_every_deviation(fake):
    src, rec, recipe = fake
    assert b.verify_inputs(recipe, rec, src) == []
    wrong = copy.deepcopy(recipe)
    wrong["source"]["commit"] = "0" * 40
    assert any(p.startswith("SOURCE_COMMIT") for p in b.verify_inputs(wrong, rec, src))
    wrong = copy.deepcopy(recipe)
    wrong["source"]["preconditions"]["CMakeLists.txt"] = "1" * 64
    assert any(p.startswith("PRECONDITION") for p in b.verify_inputs(wrong, rec, src))
    wrong = copy.deepcopy(recipe)
    wrong["patches"][0]["sha256"] = "2" * 64
    assert any(p.startswith("PATCH_HASH") for p in b.verify_inputs(wrong, rec, src))
    (src / "CMakeLists.txt").write_text("changed\n")
    problems = b.verify_inputs(recipe, rec, src)
    assert any(p.startswith("SOURCE_DIRTY") for p in problems) and any(p.startswith("PRECONDITION") for p in problems)


def test_patch_that_does_not_apply_is_caught(fake):
    src, rec, recipe = fake
    bad = b"--- a/CMakeLists.txt\n+++ b/CMakeLists.txt\n@@ -1 +1 @@\n-nothing like it\n+x\n"
    (rec / "patches/0001.patch").write_bytes(bad)
    recipe["patches"][0]["sha256"] = sha(bad)
    assert any(p.startswith("PATCH_DOES_NOT_APPLY") for p in b.verify_inputs(recipe, rec, src))


def test_plan_is_deterministic_and_executes_nothing(fake, tmp_path):
    src, rec, recipe = fake
    a = b.make_plan(recipe, rec, src, tmp_path / "w", 2, "/usr/bin/python3.13")
    c = b.make_plan(recipe, rec, src, tmp_path / "w", 2, "/usr/bin/python3.13")
    assert a["plan_sha256"] == c["plan_sha256"] and a["executed"] is False and a["label"] == "PLAN_ONLY"
    assert b.make_plan(recipe, rec, src, tmp_path / "w", 1, "/usr/bin/python3.13")["plan_sha256"] != a["plan_sha256"]
    assert a["inputs"]["env"]["MAX_JOBS"] == "2" and "SECRET" not in json.dumps(a)
    with pytest.raises(b.RecipeError):
        b.make_plan(recipe, rec, src, tmp_path / "w", 25, "p")


def test_build_environment_is_an_allowlist(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "leak")
    monkeypatch.setenv("GITHUB_TOKEN", "leak")
    env = b.build_env(json.loads((REAL / "recipe.json").read_text()), 2)
    assert "HF_TOKEN" not in env and "GITHUB_TOKEN" not in env and env["MAX_JOBS"] == "2" and env["TORCH_CUDA_ARCH_LIST"] == "12.0"


def test_host_gate_refuses_unless_both_signals_match(monkeypatch):
    for label, env in [(None, {}), ("laptop", {}), ("github-hosted-ci", {}), ("github-hosted-ci", {"GITHUB_ACTIONS": "true"}),
                       ("github-hosted-ci", {"ATALLA_APPROVED_BUILD_HOST": "github-hosted-ci"})]:
        with pytest.raises(b.RecipeError):
            b.require_approved_host(label, env)
    b.require_approved_host("github-hosted-ci", {"GITHUB_ACTIONS": "true", "ATALLA_APPROVED_BUILD_HOST": "github-hosted-ci"})


def test_cli_build_without_approval_does_nothing(fake, tmp_path):
    src, rec, _ = fake
    code = b.main(["build", "--recipe", str(rec / "recipe.json"), "--source", str(src), "--work", str(tmp_path / "w")])
    assert code == 2 and not (tmp_path / "w").exists()


def test_approved_build_runs_patches_and_records(fake, tmp_path, monkeypatch):
    src, rec, _ = fake
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setenv("ATALLA_APPROVED_BUILD_HOST", "github-hosted-ci")
    w = tmp_path / "w"
    code = b.main(["build", "--recipe", str(rec / "recipe.json"), "--source", str(src), "--work", str(w), "--approve-host", "github-hosted-ci"])
    record = json.loads((w / "build-record.json").read_text())
    assert code == 0 and record["result"]["status"] == "BUILT" and record["label"] == "COMPILE_ONLY_INFERENCE_NOT_RUN"
    assert record["result"]["wheels"][0]["sha256"] == sha(b"w") and "ATALLA_SM120_SKIP" not in (src / "CMakeLists.txt").read_text()
    assert "if(X)" in (src / "CMakeLists.txt").read_text()  # the patch was applied to the source tree


def test_plan_command_writes_manifest_and_reports_problems(fake, tmp_path):
    src, rec, _ = fake
    assert b.main(["plan", "--recipe", str(rec / "recipe.json"), "--source", str(src), "--work", str(tmp_path / "w")]) == 0
    assert json.loads((tmp_path / "w/build-plan.json").read_text())["input_problems"] == []
    (src / "CMakeLists.txt").write_text("dirty\n")
    assert b.main(["plan", "--recipe", str(rec / "recipe.json"), "--source", str(src), "--work", str(tmp_path / "w2")]) == 2


def test_failed_command_is_recorded(tmp_path):
    r = b.run_bounded([sys.executable, "-c", "import sys; print('boom'); sys.exit(3)"], {}, tmp_path, tmp_path / "l.log", 30, 0)
    assert r["exit_code"] == 3 and r["reason"] == "EXIT" and b"boom" in (tmp_path / "l.log").read_bytes()


def test_timeout_kills_the_whole_process_group(tmp_path):
    marker = tmp_path / "child.pid"
    code = f"import subprocess,sys,time; p=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)']); open({str(marker)!r},'w').write(str(p.pid)); time.sleep(60)"
    r = b.run_bounded([sys.executable, "-c", code], {}, tmp_path, tmp_path / "l.log", 1, 0, poll_s=0.2)
    assert r["reason"] == "TIMEOUT" and r["exit_code"] != 0
    pid = int(marker.read_text())
    for _ in range(50):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.1)
    else:
        pytest.fail("grandchild survived the group kill")


def test_low_memory_stops_the_build_and_keeps_the_log(tmp_path):
    readings = iter([5000, 4000, 100, 100, 100, 100])
    r = b.run_bounded([sys.executable, "-c", "print('start', flush=True); import time; time.sleep(60)"], {}, tmp_path, tmp_path / "l.log", 60, 700,
                      memory_reader=lambda: next(readings, 100), poll_s=0.1)
    assert r["reason"] == "LOW_MEMORY" and r["min_mem_available_mib"] == 100 and b"start" in (tmp_path / "l.log").read_bytes()


def test_mem_available_prefers_the_smaller_cgroup_headroom(tmp_path):
    (tmp_path / "meminfo").write_text("MemTotal: 1\nMemAvailable:   16777216 kB\n")
    cg = tmp_path / "cg"
    cg.mkdir()
    assert b.mem_available_mib(str(tmp_path / "meminfo"), str(cg)) == 16384
    (cg / "memory.max").write_text(str(4096 * 1024 * 1024))
    (cg / "memory.current").write_text(str(1024 * 1024 * 1024))
    assert b.mem_available_mib(str(tmp_path / "meminfo"), str(cg)) == 3072
    (cg / "memory.max").write_text("max")
    assert b.mem_available_mib(str(tmp_path / "meminfo"), str(cg)) == 16384
    assert b.mem_available_mib(str(tmp_path / "none"), str(tmp_path / "none")) is None


def test_effective_cpus_uses_affinity_and_cgroup_quota_not_nproc_all(tmp_path, monkeypatch):
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(8)), raising=False)
    cg = tmp_path / "cg"
    cg.mkdir()
    assert b.effective_cpus(str(cg)) == 8                      # no quota file: affinity
    (cg / "cpu.max").write_text("max 100000\n")
    assert b.effective_cpus(str(cg)) == 8
    (cg / "cpu.max").write_text("300000 100000\n")
    assert b.effective_cpus(str(cg)) == 3                      # quota of three CPUs beats an affinity of eight
    (cg / "cpu.max").write_text("50000 100000\n")
    assert b.effective_cpus(str(cg)) == 1                      # never below one


@pytest.mark.parametrize("cpus,mem,expected", [
    (4, 14882, 1),     # the measured runner: two jobs ran the 16 GB host down to ~400 MiB, so one is the demonstrated-safe count
    (4, 40000, 4), (4, 24000, 3), (2, 40000, 2), (4, 500, 1),
    (4, None, 1),      # unknown memory is never a licence to parallelise
])
def test_safe_jobs_is_bounded_by_cpus_and_memory(cpus, mem, expected):
    assert b.safe_jobs(cpus, mem) == expected


def test_progress_is_read_from_the_log_and_reported_at_most_once_per_interval(tmp_path):
    log = tmp_path / "l.log"
    log.write_bytes(b"noise\n[3/119] Building CUDA object a.cu.o\n[4/119] Building CUDA object b.cu.o\n")
    assert b.read_progress(log) == {"steps_done": 4, "steps_total": 119, "last_action": "Building CUDA object b.cu.o"}
    assert b.read_progress(tmp_path / "missing.log") is None
    lines = []
    code = "import time; print('[7/9] link x', flush=True); time.sleep(1.2)"
    r = b.run_bounded([sys.executable, "-c", code], {}, tmp_path, tmp_path / "p.log", 30, 0, memory_reader=lambda: 9000, poll_s=0.1,
                      progress_path=tmp_path / "prog.json", progress_every_s=0.3, emit=lambda text, flush=False: lines.append(text))
    assert r["exit_code"] == 0 and 1 <= len(lines) <= 5
    info = json.loads((tmp_path / "prog.json").read_text())
    assert info["steps_done"] == 7 and info["steps_total"] == 9 and info["mem_available_mib"] == 9000


def test_build_writes_a_running_record_before_compiling_and_records_jobs_and_ccache(fake, tmp_path, monkeypatch):
    src, rec, recipe = fake
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setenv("ATALLA_APPROVED_BUILD_HOST", "github-hosted-ci")
    work = tmp_path / "work"
    seen = {}
    real = b.run_bounded

    def spy(*a, **k):
        seen["record"] = json.loads((work / "build-record.json").read_text())["result"]
        return real(*a, **k)
    monkeypatch.setattr(b, "run_bounded", spy)
    code = b.main(["build", "--recipe", str(rec / "recipe.json"), "--source", str(src), "--work", str(work), "--max-jobs", "auto", "--ccache",
                   "--approve-host", "github-hosted-ci"])
    assert code == 0
    assert seen["record"]["status"] == "RUNNING"
    final = json.loads((work / "build-record.json").read_text())
    assert final["result"]["status"] == "BUILT" and final["result"]["max_jobs"] in (1, 2, 3, 4) and final["result"]["jobs_source"].startswith("auto(")
    assert final["ccache"]["enabled"] is True and "CMAKE_CUDA_COMPILER_LAUNCHER=ccache" in final["ccache"]["cmake_args"]


def test_molab_host_needs_both_signals_and_the_job_ceiling_allows_a_wide_host(monkeypatch):
    with pytest.raises(b.RecipeError):
        b.require_approved_host("molab-gpu", {"ATALLA_APPROVED_BUILD_HOST": "molab-gpu"})
    b.require_approved_host("molab-gpu", {"ATALLA_MOLAB_BUILD": "1", "ATALLA_APPROVED_BUILD_HOST": "molab-gpu"})
    recipe = json.loads((REAL / "recipe.json").read_text())
    assert max(recipe["build"]["max_jobs_allowed"]) >= 20 and recipe["build"]["min_mem_available_mib"] == 700
    assert b.safe_jobs(20, 163000, tuple(recipe["build"]["max_jobs_allowed"])) == 20   # 20 effective CPUs and ~160 GiB: the CPU count is the limit
    assert b.safe_jobs(20, 30000, tuple(recipe["build"]["max_jobs_allowed"])) == 3     # a 30 GiB host with 20 CPUs is memory-bound, not CPU-bound


def test_transform_is_hash_pinned_and_applied_in_the_build(fake, tmp_path, monkeypatch):
    src, rec, recipe = fake
    recipe["source_transform"] = json.loads((REAL / "recipe.json").read_text())["source_transform"]
    (rec / "recipe.json").write_text(json.dumps(recipe))
    assert b.verify_inputs(recipe, rec, src) == [] or all(not p.startswith("TRANSFORM") for p in b.verify_inputs(recipe, rec, src))
    bad = json.loads(json.dumps(recipe)); bad["source_transform"]["script_sha256"] = "0" * 64
    assert "TRANSFORM_HASH: scripts/triton_attn_transform.py" in b.verify_inputs(bad, rec, src)
    import triton_attn_transform as tt
    calls = []
    monkeypatch.setattr(tt, "apply_in_place", lambda root: calls.append(root) or {"summary": {"removed_files": 1}})
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setenv("ATALLA_APPROVED_BUILD_HOST", "github-hosted-ci")
    work = tmp_path / "work"
    assert b.main(["build", "--recipe", str(rec / "recipe.json"), "--source", str(src), "--work", str(work), "--max-jobs", "1", "--approve-host", "github-hosted-ci"]) == 0
    assert calls == [src.resolve()]
    record = json.loads((work / "build-record.json").read_text())
    assert record["source_transform"]["summary"] == {"removed_files": 1} and (work / "triton-attn-transform-report.json").is_file()


def test_real_recipe_is_triton_attention_only():
    recipe = json.loads((REAL / "recipe.json").read_text())
    assert recipe["recipe_revision"] >= 6 and recipe["source_transform"]["label"] == "triton-attn-only"
    patch1 = (REAL / "patches/0001-atalla-optional-externals.patch").read_text()
    assert "vllm_flash_attn.cmake" in patch1 and "if (NOT ATALLA_SM120_SKIP_EXTERNALS)" in patch1

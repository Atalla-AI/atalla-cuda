import io
import pathlib
import re
import sys
import zipfile

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import inspect_wheel_archs as archs  # noqa: E402

yaml = pytest.importorskip("yaml")
TEXT = (ROOT / ".github/workflows/build-vllm-sm120.yml").read_text()
DOC = yaml.safe_load(TEXT)
TRIGGERS = DOC.get("on") or DOC.get(True)


def test_started_only_by_hand_with_read_only_permissions_and_a_bound():
    assert set(TRIGGERS) == {"workflow_dispatch"}
    assert DOC["permissions"] == {"contents": "read"}
    assert set(DOC["jobs"]) == {"build"} and DOC["jobs"]["build"]["timeout-minutes"] <= 360


def test_runner_is_the_standard_hosted_one_and_every_action_and_image_is_pinned():
    assert DOC["jobs"]["build"]["runs-on"] == "ubuntu-24.04"  # a standard runner: free for a public repository, never a larger paid one
    for use in re.findall(r"uses: (\S+)", TEXT):
        assert re.fullmatch(r"[\w./-]+@[0-9a-f]{40}", use), use
    assert re.search(r"image: \S+@sha256:[0-9a-f]{64}", TEXT)


def test_source_is_one_exact_commit_and_the_build_targets_only_sm120_without_claiming_a_gpu():
    commits = set(re.findall(r"\b[0-9a-f]{40}\b", TEXT.split("jobs:")[0])) | set(re.findall(r"ref: ([0-9a-f]{40})", TEXT))
    assert len(commits) == 1
    assert 'TORCH_CUDA_ARCH_LIST: "12.0"' in TEXT
    assert "INFERENCE_NOT_RUN" in TEXT and "no GPU" in TEXT
    assert "pull_request_target" not in TEXT and "secrets." not in TEXT


def test_inspector_ignores_non_elf_and_reports_no_archs():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as wheel:
        wheel.writestr("vllm/_C.so", b"not an elf")
        wheel.writestr("vllm/__init__.py", b"")
    path = ROOT / "tests" / "_tmp.whl"
    path.write_bytes(buffer.getvalue())
    try:
        result = archs.main(str(path))
    finally:
        path.unlink()
    assert result["elf_archs"] == [] and result["ptx_archs"] == [] and len(result["files"]) == 1


def test_workflow_is_driven_by_the_recipe_and_agrees_with_it():
    import json
    recipe = json.loads((ROOT / "recipes/vllm-sm120/recipe.json").read_text())
    assert f"VLLM_COMMIT: {recipe['source']['commit']}" in TEXT
    assert f'TORCH_CUDA_ARCH_LIST: "{recipe["build"]["env"]["TORCH_CUDA_ARCH_LIST"]}"' in TEXT
    assert recipe["toolchain"]["cuda_image"].split("@")[1] in TEXT and f'TORCH_VERSION: "{recipe["toolchain"]["torch"]}"' in TEXT
    assert "scripts/build_vllm_sm120.py build" in TEXT and "--approve-host github-hosted-ci" in TEXT
    assert "pip wheel" not in TEXT          # the compile command lives only in the recipe
    assert "scripts/audit_vllm_wheel.py" in TEXT and "scripts/cuobjdump_listing.py" in TEXT and "scripts/check_required_modules.py" in TEXT and "SETUPTOOLS_SCM_PRETEND_VERSION" not in TEXT
    assert "INFERENCE_NOT_RUN" in TEXT


def test_future_runs_use_measured_parallelism_a_keyed_bounded_cache_and_no_unzip_pipe_checks():
    assert "nproc --all" in TEXT and "cpu.max" in TEXT and "memory.max" in TEXT   # recorded as facts
    inputs = TRIGGERS["workflow_dispatch"]["inputs"]
    assert inputs["max-jobs"]["default"] == "auto" and inputs["ccache"]["default"] == "true"
    assert "CCACHE_MAXSIZE: 4G" in TEXT and "hashFiles('recipes/vllm-sm120/**')" in TEXT and "VLLM_COMMIT" in TEXT
    assert "unzip -l" not in TEXT and "grep -q" not in TEXT          # pipefail-fragile checks are gone
    assert "|| true" not in TEXT                                      # no inspection error is swallowed in the workflow itself

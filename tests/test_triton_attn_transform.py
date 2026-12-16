import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import triton_attn_policy as pol  # noqa: E402
import triton_attn_transform as tt  # noqa: E402


@pytest.mark.parametrize("path,expected", [
    ("vllm/v1/attention/backends/flash_attn.py", True), ("vllm/v1/attention/backends/fa_utils.py", True), ("vllm/vllm_flash_attn/__init__.py", True),
    ("vllm/model_executor/layers/fused_moe/flashinfer_cutlass_moe.py", True), ("vllm/third_party/flashmla/__init__.py", True),
    ("vllm/v1/attention/backends/triton_attn.py", False), ("vllm/v1/attention/ops/triton_reshape_and_cache_flash.py", False),
    ("vllm/model_executor/models/longcat_flash.py", False), ("vllm/v1/spec_decode/dflash.py", False)])
def test_policy_separates_flash_family_from_lookalikes(path, expected):
    assert pol.is_prohibited_path(path) is expected


def test_native_scan_flags_a_flash_kernel_but_not_a_plain_one():
    rep = pol.scan_members(["vllm/_C.abi3.so", "vllm/_fa.abi3.so"], lambda n: b"..._vllm_fa2..." if "fa" in n else b"plain cuda kernel")
    assert list(rep["native_hits"]) == ["vllm/_fa.abi3.so"] and not rep["clean"]


def test_unexpected_tree_fails_the_transform_instead_of_half_patching():
    with pytest.raises(AssertionError):
        tt.transform({"vllm/__init__.py": b"x = 1\n"})


def test_classification_of_placeholder_names():
    assert tt.classify("get_flash_attn_version") == "none" and tt.classify("is_flashinfer_available") == "false"
    assert tt.classify("FlashAttentionBackend") == "class" and tt.classify("flashinfer_fused_moe") == "function"
    assert tt.classify("kernel_warmup") == "none" and tt.classify("flashinfer_autotune_warmup") == "none"


def test_guarded_imports_are_left_alone_and_unguarded_ones_are_rewritten():
    import ast
    src = "try:\n    import flashinfer\nexcept ImportError:\n    flashinfer = None\nimport os\n"
    tree = ast.parse(src)
    parents = {c: n for n in ast.walk(tree) for c in ast.iter_child_nodes(n)}
    nodes = [n for n in ast.walk(tree) if isinstance(n, ast.Import)]
    assert {n.names[0].name: tt.guarded(n, parents) for n in nodes} == {"flashinfer": True, "os": False}


def test_wheel_scan_cli_is_clean_only_without_flash_family_files(tmp_path):
    import zipfile
    import scan_flash_free as sf
    clean = tmp_path / "c.whl"
    with zipfile.ZipFile(clean, "w") as z:
        z.writestr("vllm/v1/attention/backends/triton_attn.py", "x=1\n")
        z.writestr("vllm/_C.abi3.so", b"plain")
    dirty = tmp_path / "d.whl"
    with zipfile.ZipFile(dirty, "w") as z:
        z.writestr("vllm/v1/attention/backends/flash_attn.py", "x=1\n")
    assert sf.main([str(clean), "--out", str(tmp_path / "r.json")]) == 0 and (tmp_path / "r.json").is_file()
    assert sf.main([str(dirty)]) == 1 and sf.main([str(tmp_path / "nope.whl")]) == 2

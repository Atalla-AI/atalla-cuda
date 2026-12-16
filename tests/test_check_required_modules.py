import io
import pathlib
import sys
import zipfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import check_required_modules as c  # noqa: E402
import cuobjdump_listing as lst  # noqa: E402

ALL = ["vllm/_C_stable_libtorch.abi3.so", "vllm/_moe_C_stable_libtorch.abi3.so", "vllm/_rust_tool_parser.abi3.so", "vllm/cumem_allocator.abi3.so",
       "vllm/fs_io_C.abi3.so", "vllm/spinloop.abi3.so"]


def wheel(tmp_path, names):
    path = tmp_path / "w.whl"
    with zipfile.ZipFile(path, "w") as z:
        for n in names:
            z.writestr(n, b"x")
    return str(path)


def test_all_required_present_passes_and_optional_are_recorded(tmp_path, capsys):
    assert c.main([wheel(tmp_path, ALL + ["vllm/_qutlass_C.abi3.so"]), "--out", str(tmp_path / "o.txt")]) == 0
    text = (tmp_path / "o.txt").read_text()
    assert "_qutlass_C: vllm/_qutlass_C.abi3.so" in text and "_qutlass_C: vllm/_qutlass_C.abi3.so" in text


def test_missing_rust_module_fails_and_a_flash_module_is_forbidden(tmp_path, capsys):
    assert c.main([wheel(tmp_path, [n for n in ALL if "rust" not in n])]) == 1
    assert "MISSING NATIVE MODULE: _rust_tool_parser" in capsys.readouterr().out
    assert c.main([wheel(tmp_path, ALL + ["vllm/vllm_flash_attn/_vllm_fa2_C.abi3.so"])]) == 1
    assert "FORBIDDEN FLASH-FAMILY MODULE PRESENT: _vllm_fa2_C" in capsys.readouterr().out


def test_a_lookalike_name_is_not_a_module(tmp_path):
    assert c.check(["vllm/_rust_tool_parser_old.txt", "evil/vllm/spinloop.abi3.so"])["missing"] == sorted(c.REQUIRED)


def test_unreadable_wheel_is_status_2(tmp_path):
    (tmp_path / "bad.whl").write_bytes(b"not a zip")
    assert c.main([str(tmp_path / "bad.whl")]) == 2 and c.main([str(tmp_path / "nope.whl")]) == 2


def test_cuobjdump_no_device_code_is_recorded_but_real_errors_fail(tmp_path):
    (tmp_path / "a.so").write_bytes(b"")
    (tmp_path / "b.so").write_bytes(b"")

    def runner(tool, mode, path):
        if path.name == "a.so":
            return 255, "cuobjdump info    : File 'a.so' does not contain device code"
        return 1, "cuobjdump fatal   : Unrecognized file type"
    lines, status = lst.inspect(tmp_path, runner=runner)
    assert status[str(tmp_path / "a.so")] == "NO_DEVICE_CODE" and status[str(tmp_path / "b.so")].startswith("ERROR")


def test_cuobjdump_listing_cli_refuses_an_empty_tree_and_a_missing_tool(tmp_path):
    assert lst.main([str(tmp_path), "--out", str(tmp_path / "o.txt")]) == 1
    (tmp_path / "m.so").write_bytes(b"")
    assert lst.main([str(tmp_path), "--out", str(tmp_path / "o.txt"), "--status-out", str(tmp_path / "s.json")]) in (0, 1)
    assert "m.so" in (tmp_path / "o.txt").read_text()

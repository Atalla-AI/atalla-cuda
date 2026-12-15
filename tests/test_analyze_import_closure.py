import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_import_closure as ic  # noqa: E402


def tree(tmp_path, files):
    for rel, text in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    return tmp_path


def status(tmp_path, files, pkgs, roots=("pkg",)):
    report = ic.analyse(tree(tmp_path, files), "pkg", list(roots), list(pkgs))
    return {k: v["status"] for k, v in report["packages"].items()}


def test_module_level_import_is_required(tmp_path):
    assert status(tmp_path, {"pkg/__init__.py": "import hard\n"}, ["hard"]) == {"hard": "REQUIRED_AT_IMPORT"}


def test_import_error_guard_is_optional(tmp_path):
    src = "try:\n    import soft\nexcept ImportError:\n    soft = None\n"
    assert status(tmp_path, {"pkg/__init__.py": src}, ["soft"]) == {"soft": "OPTIONAL_GUARDED"}


def test_function_body_import_is_lazy(tmp_path):
    src = "def f():\n    import lazy\n"
    assert status(tmp_path, {"pkg/__init__.py": src}, ["lazy"]) == {"lazy": "LAZY_ONLY"}


def test_type_checking_import_never_counts(tmp_path):
    src = "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    import typed\n"
    assert status(tmp_path, {"pkg/__init__.py": src}, ["typed"]) == {"typed": "NOT_IMPORTED"}


def test_hard_import_behind_a_lazy_internal_module_is_not_required(tmp_path):
    files = {"pkg/__init__.py": "def go():\n    from pkg import heavy\n", "pkg/heavy.py": "import deep\n"}
    assert status(tmp_path, files, ["deep"]) == {"deep": "LAZY_ONLY"}


def test_chain_of_module_level_imports_is_required(tmp_path):
    files = {"pkg/__init__.py": "from . import a\n", "pkg/a.py": "from pkg import b\n", "pkg/b.py": "import deep\n"}
    assert status(tmp_path, files, ["deep"]) == {"deep": "REQUIRED_AT_IMPORT"}


def test_guarded_internal_edge_downgrades_the_chain(tmp_path):
    files = {"pkg/__init__.py": "try:\n    from . import a\nexcept ImportError:\n    pass\n", "pkg/a.py": "import deep\n"}
    assert status(tmp_path, files, ["deep"]) == {"deep": "OPTIONAL_GUARDED"}


def test_submodule_import_matches_the_distribution_name(tmp_path):
    assert status(tmp_path, {"pkg/__init__.py": "import numba.cuda\n"}, ["numba"]) == {"numba": "REQUIRED_AT_IMPORT"}

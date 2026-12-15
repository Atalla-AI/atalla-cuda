#!/usr/bin/env python3.13
"""Static import-closure analysis of a Python source tree (nothing is imported or executed).

For a source tree such as vLLM it answers: which third-party packages does a *startup path* really need? Every import is classified from the AST:
  module   executes when the importing module is imported (module level, class body, ``if``/``else`` bodies)
  guarded  inside ``try`` whose handlers catch ImportError/ModuleNotFoundError/Exception: absence is tolerated
  lazy     inside a function or lambda: runs only when called
  typing   inside ``if TYPE_CHECKING``: never runs
Starting from ROOTS, the closure follows only ``module`` and ``guarded`` edges between modules of the tree (a guarded internal import still executes when it
succeeds). A third-party package is REQUIRED_AT_IMPORT when some reachable module imports it as ``module`` through a chain of ``module`` edges only; it is
OPTIONAL_GUARDED when every reachable import is guarded, and LAZY_ONLY when it is reached only inside functions. Names found nowhere are NOT_IMPORTED.

This is evidence about *import time*. It does not prove a package is unneeded at run time (lazy imports run when their feature is used): the report lists
the lazy modules so the feature can be named and tested on the GPU. A dependency may be moved to an extra only with that evidence plus an actual run.
"""
from __future__ import annotations

import argparse
import ast
import json
import pathlib
import sys
from collections import deque

CATCHES = {"ImportError", "ModuleNotFoundError", "Exception", "BaseException"}


def module_name(root: pathlib.Path, path: pathlib.Path, top: str) -> str:
    rel = path.relative_to(root).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _catches_import_error(node: ast.Try) -> bool:
    for handler in node.handlers:
        if handler.type is None:
            return True
        names = [handler.type] if not isinstance(handler.type, ast.Tuple) else list(handler.type.elts)
        for n in names:
            if (isinstance(n, ast.Name) and n.id in CATCHES) or (isinstance(n, ast.Attribute) and n.attr in CATCHES):
                return True
    return False


def _is_type_checking(test: ast.expr) -> bool:
    return (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING")


class Collector(ast.NodeVisitor):
    def __init__(self, package: str, is_pkg: bool):
        self.package, self.is_pkg = package, is_pkg
        self.found: list[tuple[str, str, tuple[str, ...]]] = []   # (absolute module, kind, imported names)
        self.kind = "module"

    def _with(self, kind, nodes):
        previous, self.kind = self.kind, kind
        for n in nodes:
            self.visit(n)
        self.kind = previous

    def visit_FunctionDef(self, node):
        self._with("lazy", node.body)

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Lambda(self, node):
        self._with("lazy", [node.body])

    def visit_If(self, node):
        if _is_type_checking(node.test):
            self._with("typing", node.body)
            for n in node.orelse:
                self.visit(n)
        else:
            self.generic_visit(node)

    def visit_Try(self, node):
        if self.kind == "module" and _catches_import_error(node):
            self._with("guarded", node.body)
        else:
            for n in node.body:
                self.visit(n)
        for part in (node.handlers, node.orelse, node.finalbody):
            for n in part:
                self.visit(n)

    visit_TryStar = visit_Try

    def visit_Import(self, node):
        for alias in node.names:
            self.found.append((alias.name, self.kind, ()))

    def visit_ImportFrom(self, node):
        if node.level:
            base = self.package.split(".") if self.package else []
            if not self.is_pkg:
                base = base[:-1]
            base = base[: len(base) - (node.level - 1)] if node.level > 1 else base
            module = ".".join(base + ([node.module] if node.module else []))
        else:
            module = node.module or ""
        self.found.append((module, self.kind, tuple(a.name for a in node.names)))


def scan(root: pathlib.Path, top: str) -> dict[str, list[tuple[str, str, tuple[str, ...]]]]:
    modules = {}
    for path in sorted((root / top).rglob("*.py")):
        name = module_name(root, path, top)
        try:
            tree = ast.parse(path.read_bytes())
        except (SyntaxError, ValueError):
            modules[name] = [("<unparsable>", "module", ())]
            continue
        c = Collector(name, path.name == "__init__.py")
        c.visit(tree)
        modules[name] = c.found
    return modules


def analyse(root: pathlib.Path, top: str, roots: list[str], packages: list[str]) -> dict:
    modules = scan(root, top)
    internal = set(modules)

    def targets(module: str, names: tuple[str, ...]) -> list[str]:
        out = []
        parts = module.split(".")
        out += [".".join(parts[: i + 1]) for i in range(len(parts)) if ".".join(parts[: i + 1]) in internal]   # parent packages run too
        out += [f"{module}.{n}" for n in names if f"{module}.{n}" in internal]
        return out

    # reachability over module+guarded edges, remembering whether a chain is "hard" (module edges only)
    state: dict[str, tuple[bool, list[str]]] = {}
    queue: deque = deque()
    for r in roots:
        if r in internal:
            state[r] = (True, [r])
            queue.append(r)
    while queue:
        mod = queue.popleft()
        hard, chain = state[mod]
        for imported, kind, names in modules[mod]:
            if kind in ("lazy", "typing"):
                continue
            for t in targets(imported, names):
                new_hard = hard and kind == "module"
                if t not in state or (new_hard and not state[t][0]):
                    state[t] = (new_hard, chain + [t])
                    queue.append(t)

    result = {}
    for pkg in packages:
        entry = {"required_at_import": [], "optional_guarded": [], "lazy_only": [], "status": "NOT_IMPORTED"}
        for mod in sorted(modules):
            for imported, kind, _names in modules[mod]:
                if imported != pkg and not imported.startswith(pkg + "."):
                    continue
                reach = state.get(mod)
                if kind == "module" and reach and reach[0]:
                    entry["required_at_import"].append({"module": mod, "chain": reach[1][-6:]})
                elif kind in ("module", "guarded") and reach:
                    entry["optional_guarded"].append({"module": mod, "import_kind": kind})
                elif kind in ("module", "guarded", "lazy"):
                    entry["lazy_only"].append(mod)
        entry["lazy_only"] = sorted(set(entry["lazy_only"]))
        entry["optional_guarded"] = sorted({json.dumps(x, sort_keys=True) for x in entry["optional_guarded"]})
        entry["optional_guarded"] = [json.loads(x) for x in entry["optional_guarded"]]
        entry["status"] = ("REQUIRED_AT_IMPORT" if entry["required_at_import"] else "OPTIONAL_GUARDED" if entry["optional_guarded"]
                           else "LAZY_ONLY" if entry["lazy_only"] else "NOT_IMPORTED")
        result[pkg] = entry
    return {"schema": "atalla.import_closure/1", "root": top, "roots": roots, "modules": len(modules), "reachable_modules": len(state), "packages": result}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("source", help="directory containing the top-level package")
    ap.add_argument("--top", default="vllm")
    ap.add_argument("--root", action="append", dest="roots", help="entry module (repeatable); default: top and top.engine.arg_utils")
    ap.add_argument("--package", action="append", dest="packages", required=True)
    ap.add_argument("--out")
    args = ap.parse_args(argv)
    roots = args.roots or [args.top, f"{args.top}.engine.arg_utils"]
    report = analyse(pathlib.Path(args.source), args.top, roots, args.packages)
    text = json.dumps(report, indent=1, sort_keys=True) + "\n"
    pathlib.Path(args.out).write_text(text) if args.out else sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())

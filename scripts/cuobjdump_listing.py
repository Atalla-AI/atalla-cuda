#!/usr/bin/env python3.13
"""List the ELF (SASS) and PTX entries of every shared object under a directory with NVIDIA's cuobjdump, one record per module.

A module that has no device code is a normal state (cuobjdump says so and exits non-zero) and is recorded as NO_DEVICE_CODE. Anything else that
fails (cuobjdump missing, an unreadable file, an unexpected message) is recorded as ERROR with the tool's output and makes the exit status 1:
real inspection errors are never converted into success. Writes the listing in the format audit_vllm_wheel.py --cuobjdump reads.
"""
import argparse
import pathlib
import subprocess
import sys

NO_DEVICE = ("does not contain device code", "does not contain any device code", "no device code")


def run(tool: str, mode: str, path: pathlib.Path) -> tuple[int, str]:
    try:
        p = subprocess.run([tool, mode, str(path)], capture_output=True, text=True, timeout=300)
    except (OSError, subprocess.SubprocessError) as error:
        return 127, f"{type(error).__name__}: {error}"
    return p.returncode, (p.stdout + p.stderr).strip()


def inspect(root: pathlib.Path, tool: str = "cuobjdump", runner=run) -> tuple[list[str], dict]:
    lines, status = [], {}
    for so in sorted(root.rglob("*.so")):
        lines.append(f"== {so}")
        state = "OK"
        for mode in ("--list-elf", "--list-ptx"):
            code, out = runner(tool, mode, so)
            lines.extend("  " + l for l in out.splitlines())
            if code != 0:
                if any(m in out.lower() for m in NO_DEVICE):
                    state = "NO_DEVICE_CODE" if state == "OK" else state
                else:
                    state = f"ERROR({mode}: exit {code})"
        status[str(so)] = state
    return lines, status


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("root")
    ap.add_argument("--out", required=True)
    ap.add_argument("--status-out")
    args = ap.parse_args(argv)
    root = pathlib.Path(args.root)
    if not root.is_dir() or not any(root.rglob("*.so")):
        print("no shared objects to inspect")
        return 1
    lines, status = inspect(root)
    pathlib.Path(args.out).write_text("\n".join(lines) + "\n")
    if args.status_out:
        import json
        pathlib.Path(args.status_out).write_text(json.dumps(status, indent=1, sort_keys=True) + "\n")
    errors = {k: v for k, v in status.items() if v.startswith("ERROR")}
    for k, v in errors.items():
        print(f"INSPECTION ERROR {k}: {v}")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3.13
"""Scan a built wheel for Flash-family code (paths, native markers, torch.ops bindings). Exit 0 only when the wheel is clean. Executes nothing from the wheel."""
import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import triton_attn_policy as policy  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("wheel")
    ap.add_argument("--out")
    args = ap.parse_args(argv)
    try:
        report = policy.scan_wheel(args.wheel)
    except (OSError, ValueError) as error:
        print(f"unreadable wheel: {type(error).__name__}")
        return 2
    if args.out:
        pathlib.Path(args.out).write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    print(json.dumps({k: report[k] for k in ("files", "py", "native", "prohibited_file_count", "clean")}))
    for key in ("path_hits", "binding_hits"):
        for hit in report[key]:
            print(f"FLASH-FAMILY {key}: {hit}")
    for hit, markers in report["native_hits"].items():
        print(f"FLASH-FAMILY native_hits: {hit} {markers}")
    return 0 if report["clean"] else 1


if __name__ == "__main__":
    sys.exit(main())

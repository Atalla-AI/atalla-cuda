#!/usr/bin/env python3.13
"""Check that a built vLLM wheel contains every native module the Atalla SDK requires. Reads the wheel's member list only; executes nothing.

Exit 0 when all are present and no Flash-family module is, 1 otherwise, 2 for an unreadable wheel. The members found are written to --out either way.
"""
import argparse
import re
import sys
import zipfile

REQUIRED = {
    "_C_stable_libtorch": r"vllm/_C_stable_libtorch\.[^/]*\.so",
    "_moe_C_stable_libtorch": r"vllm/_moe_C_stable_libtorch\.[^/]*\.so",
    "_rust_tool_parser": r"vllm/_rust_tool_parser\.[^/]*\.so",
    "cumem_allocator": r"vllm/cumem_allocator\.[^/]*\.so",
    "fs_io_C": r"vllm/fs_io_C\.[^/]*\.so",
    "spinloop": r"vllm/spinloop\.[^/]*\.so",
}
OPTIONAL = {  # recorded when present; their absence is not a failure
    "_qutlass_C": r"vllm/_qutlass_C\.[^/]*\.so",
}
FORBIDDEN = {  # Triton-attention-only build: a Flash-family native module is a failed build, not a note
    "_vllm_fa2_C": r"vllm/vllm_flash_attn/_vllm_fa2_C\.[^/]*\.so",
    "_vllm_fa3_C": r"vllm/vllm_flash_attn/_vllm_fa3_C\.[^/]*\.so",
    "_flashmla_C": r"vllm/_[a-z_]*flashmla[a-z_]*_C\.[^/]*\.so",
    "_deep_gemm_C": r"vllm/_deep_gemm_C\.[^/]*\.so",
}


def check(names: list[str]) -> dict:
    found = {k: sorted(n for n in names if re.fullmatch(p, n)) for k, p in {**REQUIRED, **OPTIONAL, **FORBIDDEN}.items()}
    return {"found": found, "missing": sorted(k for k in REQUIRED if not found[k]), "forbidden": sorted(k for k in FORBIDDEN if found[k])}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("wheel")
    ap.add_argument("--out")
    args = ap.parse_args(argv)
    try:
        with zipfile.ZipFile(args.wheel) as z:
            names = z.namelist()
    except (OSError, zipfile.BadZipFile) as error:
        print(f"unreadable wheel: {type(error).__name__}")
        return 2
    result = check(names)
    lines = [f"{k}: {', '.join(v) if v else 'ABSENT'}" for k, v in result["found"].items()]
    print("\n".join(lines))
    if args.out:
        open(args.out, "w").write("\n".join(lines) + "\n")
    for m in result["missing"]:
        print(f"MISSING NATIVE MODULE: {m}")
    for m in result["forbidden"]:
        print(f"FORBIDDEN FLASH-FAMILY MODULE PRESENT: {m}")
    return 1 if result["missing"] or result["forbidden"] else 0


if __name__ == "__main__":
    sys.exit(main())

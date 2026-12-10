#!/usr/bin/env python3
"""Report compiler, driver and libc facts. Does not initialize CUDA."""

import json
import platform
import re
import shutil
import subprocess


def output(*command):
    if not shutil.which(command[0]):
        return None
    result = subprocess.run(command, capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None


def preflight() -> dict:
    nvcc = output("nvcc", "--version")
    release = re.search(r"release [\d.]+, V([\d.]+)", nvcc or "")
    smi = output("nvidia-smi", "--query-gpu=driver_version,compute_cap", "--format=csv,noheader")
    cmake = output("cmake", "--version")
    return {
        "os": platform.freedesktop_os_release().get("PRETTY_NAME"),
        "machine": platform.machine(),
        "glibc": platform.libc_ver()[1],
        "python": platform.python_version(),
        "nvcc": release.group(1) if release else None,
        "cmake": cmake.split()[2] if cmake else None,
        "driver_and_compute_capability": smi.splitlines() if smi else None,
    }


if __name__ == "__main__":
    print(json.dumps(preflight(), indent=2))

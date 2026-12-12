#!/usr/bin/env python3
"""Opt-in validation of the native sm_120 kernels against CPU and cuDF. YOU run it, on a GPU you chose.

    ATALLA_GPU_VALIDATION=1 ATALLA_CUDA_LIBRARY=/path/to/libatalla_cuda.so \
        python3 benchmarks/molab_validate_native.py [--sizes 100000 1000000 10000000] [--repeats 25] [--out DIR]

* Nothing starts unless ATALLA_GPU_VALIDATION=1. Nothing is installed. No remote control, no services.
* Three roles run in SEPARATE interpreters (cpu, native, cudf) so the native library and RAPIDS never
  share a process: that mixed-process combination is the unresolved risk from the 2026-12-12 run.
* It measures; it does not decide. A speed claim needs cudf results with matching counts, explicit
  synchronization, p50/p95, memory, and the exact binary hash. Missing pieces are reported as such.
* Output: DIR/native-validation.json (sanitized: no paths, hostnames or tokens) and a printed summary.
"""

import argparse
import hashlib
import json
import os
import platform
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOW, HIGH = -50.0, 50.0
FIELDS = ("rows", "nulls", "nans", "positive_infinities", "negative_infinities", "below_minimum", "above_maximum")


def make_data(rows: int, directory: Path) -> Path:
    import numpy as np

    rng = np.random.default_rng(20261212 + rows)
    values = rng.normal(0, 30, rows)
    values[rng.random(rows) < 0.02] = np.nan
    values[rng.random(rows) < 0.005] = np.inf
    values[rng.random(rows) < 0.005] = -np.inf
    values[rng.random(rows) < 0.01] = -0.0
    valid = rng.random(rows) > 0.03
    keys = rng.integers(0, max(10, rows // 4), rows).astype(np.int64)  # many exact duplicate (key, value) rows
    flags = rng.integers(0, 3, rows).astype(np.int64)
    path = directory / f"data-{rows}.npz"
    np.savez(path, values=values, valid=valid, keys=keys, flags=flags)
    return path


def stats(samples):
    ordered = sorted(samples)
    return {"p50_s": statistics.median(ordered), "p95_s": ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))],
            "min_s": ordered[0], "runs": len(ordered)}


def timed(function, repeats, sync=lambda: None, warmup=3):
    for _ in range(warmup):
        function()
        sync()
    samples = []
    for _ in range(repeats):
        sync()
        start = time.perf_counter()
        result = function()
        sync()
        samples.append(time.perf_counter() - start)
    return stats(samples), result


def first_occurrence_ids(keys, flags, values, valid):
    """CPU ground truth: per row, the index of the first exactly equal row (NaN==NaN, -0==0, null==null)."""
    import numpy as np
    import polars as pl

    is_nan = np.isnan(values) & valid
    canonical = np.where(valid & ~is_nan, values, 0.0) + 0.0  # + 0.0 turns -0.0 into 0.0
    frame = pl.DataFrame({"k": keys, "f": flags, "v": canonical, "null": ~valid, "nan": is_nan}).with_row_index("i")
    return frame.with_columns(pl.col("i").first().over(["k", "f", "v", "null", "nan"]).alias("first"))["first"].to_numpy()


def role_cpu(data, repeats):
    import numpy as np
    import polars as pl

    d = np.load(data)
    values, valid = d["values"], d["valid"]

    def scan():
        v = values[valid]
        finite_or_inf = v[~np.isnan(v)]
        return {"rows": int(len(values)), "nulls": int((~valid).sum()), "nans": int(np.isnan(v).sum()),
                "positive_infinities": int(np.isposinf(v).sum()), "negative_infinities": int(np.isneginf(v).sum()),
                "below_minimum": int((finite_or_inf < LOW).sum()), "above_maximum": int((finite_or_inf > HIGH).sum())}

    numpy_time, counts = timed(scan, repeats)
    series = pl.DataFrame({"v": values}).with_columns(pl.when(pl.Series(valid)).then(pl.col("v")).otherwise(None))["v"]
    polars_time, _ = timed(lambda: (series.is_nan().sum(), series.is_infinite().sum(), (series < LOW).sum()), repeats)
    first = first_occurrence_ids(d["keys"], d["flags"], values, valid)
    np.save(Path(data).with_name(Path(data).stem + "-first.npy"), first)
    return {"scan_counts": counts, "numpy_scan": numpy_time, "polars_scan_host": polars_time,
            "exact_duplicate_rows": int((first != np.arange(len(first))).sum())}


def gpu_guard():
    if os.environ.get("CUDA_VISIBLE_DEVICES") in {"", "-1"}:
        return "CUDA_VISIBLE_DEVICES hides every GPU"
    return None


def role_native(data, repeats):
    import cupy
    import numpy as np

    sys.path.insert(0, str(ROOT / "python"))
    import atalla_cuda

    capability = cupy.cuda.Device().compute_capability
    if capability != "120":
        return {"status": "INCOMPATIBLE", "error": f"compute capability {capability}, this build needs 120"}
    d = np.load(data)
    values, valid, keys, flags = d["values"], d["valid"], d["keys"], d["flags"]
    bitmap = np.packbits(valid, bitorder="little")
    sync = cupy.cuda.Device().synchronize
    pool = cupy.get_default_memory_pool()
    d_values, d_bits = cupy.asarray(values), cupy.asarray(bitmap)
    d_keys, d_flags = cupy.asarray(keys), cupy.asarray(flags)
    column = atalla_cuda.column_from_interface(d_values, validity=d_bits)
    resident, counts = timed(lambda: atalla_cuda.numeric_quality_scan(column, LOW, HIGH), repeats, sync)

    def end_to_end():
        v, b = cupy.asarray(values), cupy.asarray(bitmap)
        return atalla_cuda.numeric_quality_scan(atalla_cuda.column_from_interface(v, validity=b), LOW, HIGH)

    e2e, _ = timed(end_to_end, repeats, sync)
    columns = [atalla_cuda.column_from_interface(d_keys), atalla_cuda.column_from_interface(d_flags),
               atalla_cuda.column_from_interface(d_values, validity=d_bits)]
    out = cupy.zeros(len(values), dtype=cupy.uint64)
    fingerprint, _ = timed(lambda: atalla_cuda.row_fingerprint(columns, out), repeats, sync)
    sync()
    np.save(Path(data).with_name(Path(data).stem + "-fingerprints.npy"), cupy.asnumpy(out))
    return {"status": "RAN", "library": atalla_cuda.library_info(), "device_cc": capability,
            "versions": {"cupy": cupy.__version__, "cuda_runtime": cupy.cuda.runtime.runtimeGetVersion(),
                         "cuda_driver": cupy.cuda.runtime.driverGetVersion()},
            "scan_counts": counts, "scan_resident": resident, "scan_end_to_end_with_h2d": e2e,
            "fingerprint_resident": fingerprint, "synchronized": True, "gpu_pool_peak_bytes": pool.total_bytes()}


def role_cudf(data, repeats):
    import cudf
    import cupy
    import numpy as np
    import pyarrow as pa

    d = np.load(data)
    values, valid, keys, flags = d["values"], d["valid"], d["keys"], d["flags"]
    sync = cupy.cuda.Device().synchronize
    series = cudf.Series.from_arrow(pa.array(values, mask=~valid, type=pa.float64()))
    frame = cudf.DataFrame({"k": keys, "f": flags, "v": series})

    def scan():
        return {"rows": len(series), "nulls": int(series.null_count), "nans": int(series.isnan().sum()),
                "positive_infinities": int((series == float("inf")).sum()),
                "negative_infinities": int((series == float("-inf")).sum()),
                "below_minimum": int((series < LOW).sum()), "above_maximum": int((series > HIGH).sum())}

    resident, counts = timed(scan, repeats, sync)
    duplicated, dup_mask = timed(lambda: frame.duplicated(), repeats, sync)
    hashed, _ = timed(lambda: frame.hash_values(), repeats, sync)
    return {"status": "RAN", "versions": {"cudf": cudf.__version__, "cuda_runtime": cupy.cuda.runtime.runtimeGetVersion(),
                                           "cuda_driver": cupy.cuda.runtime.driverGetVersion()},
            "scan_counts": counts, "scan_resident": resident, "exact_duplicated": duplicated, "hash_values": hashed,
            "duplicate_rows": int(dup_mask.sum()), "synchronized": True,
            "gpu_pool_peak_bytes": cupy.get_default_memory_pool().total_bytes()}


def child(role, data, repeats, out):
    result = {"role": role, "status": "RAN"}
    try:
        reason = gpu_guard() if role != "cpu" else None
        if reason:
            result.update(status="GPU_UNAVAILABLE", error=reason)
        else:
            result.update({"cpu": role_cpu, "native": role_native, "cudf": role_cudf}[role](data, repeats))
    except Exception as error:  # report, never hide: the parent keeps the type and a short message
        result.update(status="GPU_UNAVAILABLE" if role != "cpu" and "cuda" in f"{type(error).__name__}{error}".lower() else "FAILED",
                      error=f"{type(error).__name__}: {str(error)[:300]}")
    result["peak_host_rss_mib"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    Path(out).write_text(json.dumps(result, default=str))


def parent(args):
    if os.environ.get("ATALLA_GPU_VALIDATION") != "1":
        raise SystemExit("Set ATALLA_GPU_VALIDATION=1 to run this on purpose (it will use the GPU you are on).")
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    report = {"generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "platform": platform.platform(terse=True),
              "python": platform.python_version(), "repeats": args.repeats, "sizes": []}
    for rows in args.sizes:
        data = make_data(rows, out)
        entry = {"rows": rows, "data_sha256": hashlib.sha256(Path(data).read_bytes()).hexdigest()}
        for role in ("cpu", "native", "cudf"):
            target = out / f"{role}-{rows}.json"
            done = subprocess.run([sys.executable, __file__, "--role", role, "--data", str(data), "--repeats", str(args.repeats),
                                   "--result", str(target)], capture_output=True, text=True, timeout=3600)
            entry[role] = json.loads(target.read_text()) if target.exists() else {"status": "FAILED", "error": done.stderr[-300:]}
        entry["comparison"] = compare(entry, out, rows)
        report["sizes"].append(entry)
    path = out / "native-validation.json"
    path.write_text(json.dumps(report, indent=2, default=str) + "\n")
    summarize(report)
    print("wrote", path.name)


def compare(entry, out, rows):
    import numpy as np

    cpu, native, cudf = entry["cpu"], entry["native"], entry["cudf"]
    result = {}
    ref = cpu.get("scan_counts")
    result["native_counts_equal_cpu"] = native.get("scan_counts") == ref if native.get("status") == "RAN" else None
    result["cudf_counts_equal_cpu"] = cudf.get("scan_counts") == ref if cudf.get("status") == "RAN" else None
    fp_file, first_file = out / f"data-{rows}-fingerprints.npy", out / f"data-{rows}-first.npy"
    if native.get("status") == "RAN" and fp_file.exists() and first_file.exists():
        fp, first = np.load(fp_file), np.load(first_file)
        result["equal_rows_have_equal_fingerprints"] = bool((fp == fp[first]).all())  # no false negatives
        groups = {}
        for index in np.unique(first):
            groups.setdefault(int(fp[index]), set()).add(int(index))
        result["fingerprint_collisions_between_distinct_rows"] = sum(len(v) - 1 for v in groups.values())
        result["note_collisions"] = "a collision means unequal rows share a fingerprint; candidates must be verified"
    if native.get("status") == "RAN" and cudf.get("status") == "RAN":
        result["speed_ratio_cudf_over_native_scan_resident_p50"] = round(
            cudf["scan_resident"]["p50_s"] / native["scan_resident"]["p50_s"], 3)
        result["end_to_end_with_h2d_native_over_polars_host_p50"] = round(
            native["scan_end_to_end_with_h2d"]["p50_s"] / cpu["polars_scan_host"]["p50_s"], 3)
        result["cudf_duplicate_rows_equal_cpu"] = cudf.get("duplicate_rows") == cpu.get("exact_duplicate_rows")
    return result


def summarize(report):
    for entry in report["sizes"]:
        print(f"\nrows={entry['rows']:,}")
        for role in ("cpu", "native", "cudf"):
            print(f"  {role:7s} {entry[role].get('status')}  {entry[role].get('error', '')[:100]}")
        for key, value in entry["comparison"].items():
            print(f"  {key}: {value}")
    print("\nThis is evidence, not a decision: record the library sha256 and versions with any claim.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sizes", type=int, nargs="+", default=[100_000, 1_000_000, 10_000_000])
    parser.add_argument("--repeats", type=int, default=25)
    parser.add_argument("--out", default="native-validation")
    parser.add_argument("--role", choices=["cpu", "native", "cudf"])
    parser.add_argument("--data")
    parser.add_argument("--result")
    arguments = parser.parse_args()
    if arguments.role:
        child(arguments.role, arguments.data, arguments.repeats, arguments.result)
    else:
        parent(arguments)

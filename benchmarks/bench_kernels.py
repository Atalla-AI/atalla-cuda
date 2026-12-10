#!/usr/bin/env python3
"""GPU kernel timings with explicit synchronization. Prints measurements only."""

import json
import statistics
import time

import cupy

import atalla_cuda


def measure(function, repeats=7, warmup=2):
    times = []
    for index in range(warmup + repeats):
        cupy.cuda.get_current_stream().synchronize()
        start = time.perf_counter()
        function()
        cupy.cuda.get_current_stream().synchronize()
        if index >= warmup:
            times.append(time.perf_counter() - start)
    return {"median_s": statistics.median(times), "min_s": min(times), "max_s": max(times)}


def main():
    for rows in (10_000, 1_000_000, 10_000_000):
        if rows * 16 * 4 > cupy.cuda.runtime.memGetInfo()[0]:
            print(json.dumps({"rows": rows, "skipped": "not enough free GPU memory"}))
            break
        values = cupy.arange(rows, dtype=cupy.int64)
        column = atalla_cuda.column_from_interface(values)
        out = cupy.empty(rows, dtype=cupy.uint64)
        print(json.dumps({"rows": rows,
                          "fingerprint": measure(lambda: atalla_cuda.row_fingerprint([column], out)),
                          "numeric_scan": measure(lambda: atalla_cuda.numeric_quality_scan(column))}))


if __name__ == "__main__":
    main()

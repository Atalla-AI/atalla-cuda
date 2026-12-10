# Contributing

Change semantics only in `include/atalla/core.h`, update the Python reference in
`tests/` independently, and bump `ATALLA_CUDA_ABI_VERSION` if signatures or the
encoding change. Add a kernel only after profiling shows a need.

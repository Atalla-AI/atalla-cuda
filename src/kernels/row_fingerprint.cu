#include "atalla/core.h"
#include "atalla/device.h"

namespace {
struct Columns {
  atalla_column item[ATALLA_MAX_COLUMNS];
};

__global__ void fingerprint_kernel(Columns columns, int32_t n_columns, int64_t rows,
                                   uint64_t *out) {
  const int64_t step = static_cast<int64_t>(blockDim.x) * gridDim.x;
  for (int64_t row = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; row < rows;
       row += step)
    out[row] = atalla::fingerprint(columns.item, n_columns, row);
}
}  // namespace

extern "C" int atalla_row_fingerprint(const atalla_column *columns, int32_t n_columns,
                                      uint64_t *out, void *stream) {
  using atalla::fail;
  if (!columns || n_columns < 1 || n_columns > ATALLA_MAX_COLUMNS)
    return fail(ATALLA_INVALID_ARGUMENT, "between 1 and 64 columns are required");
  Columns copy{};
  const int64_t rows = columns[0].length;
  for (int32_t k = 0; k < n_columns; ++k) {
    if (const char *problem = atalla::check_column(columns[k]))
      return fail(ATALLA_INVALID_ARGUMENT, problem);
    if (columns[k].length != rows)
      return fail(ATALLA_INVALID_ARGUMENT, "columns have different lengths");
    copy.item[k] = columns[k];
  }
  if (rows == 0) return ATALLA_OK;
  if (!out) return fail(ATALLA_INVALID_ARGUMENT, "null output pointer");
  if (const atalla_status status = atalla::require_sm120()) return status;
  constexpr int threads = 256;
  const int64_t wanted = (rows + threads - 1) / threads;
  const int blocks = static_cast<int>(wanted < (1 << 16) ? wanted : (1 << 16));
  fingerprint_kernel<<<blocks, threads, 0, static_cast<cudaStream_t>(stream)>>>(copy, n_columns,
                                                                              rows, out);
  const cudaError_t error = cudaGetLastError();
  return error == cudaSuccess ? ATALLA_OK : atalla::fail_cuda(error, "launching fingerprint");
}

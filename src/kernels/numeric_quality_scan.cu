#include "atalla/core.h"
#include "atalla/device.h"

namespace {
constexpr int kThreads = 256;
constexpr int kFields = sizeof(atalla_numeric_summary) / sizeof(int64_t);

__global__ void scan_kernel(atalla_column column, double minimum, double maximum,
                            int64_t *result) {
  atalla_numeric_summary local{};
  const int64_t step = static_cast<int64_t>(blockDim.x) * gridDim.x;
  for (int64_t row = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       row < column.length; row += step)
    atalla::classify(column, row, minimum, maximum, local);

  const int64_t *values = reinterpret_cast<const int64_t *>(&local);
  __shared__ unsigned long long shared[kFields];
  if (threadIdx.x < kFields) shared[threadIdx.x] = 0;
  __syncthreads();
  for (int k = 0; k < kFields; ++k)
    if (values[k]) atomicAdd(&shared[k], static_cast<unsigned long long>(values[k]));
  __syncthreads();
  if (threadIdx.x < kFields && shared[threadIdx.x])
    atomicAdd(reinterpret_cast<unsigned long long *>(result) + threadIdx.x, shared[threadIdx.x]);
}
}  // namespace

extern "C" int atalla_numeric_quality_scan(const atalla_column *column, double minimum,
                                           double maximum, atalla_numeric_summary *out,
                                           void *stream) {
  using atalla::fail;
  using atalla::fail_cuda;
  if (!column || !out) return fail(ATALLA_INVALID_ARGUMENT, "null argument");
  if (const char *problem = atalla::check_column(*column))
    return fail(ATALLA_INVALID_ARGUMENT, problem);
  if (minimum != minimum || maximum != maximum || minimum > maximum)
    return fail(ATALLA_INVALID_ARGUMENT, "invalid numeric range");
  *out = atalla_numeric_summary{};
  if (column->length == 0) return ATALLA_OK;
  if (const atalla_status status = atalla::require_sm120()) return status;

  const cudaStream_t queue = static_cast<cudaStream_t>(stream);
  int64_t *device = nullptr;
  cudaError_t error = cudaMalloc(&device, sizeof(atalla_numeric_summary));
  if (error != cudaSuccess) return fail_cuda(error, "allocating result");
  error = cudaMemsetAsync(device, 0, sizeof(atalla_numeric_summary), queue);
  if (error == cudaSuccess) {
    const int64_t wanted = (column->length + kThreads - 1) / kThreads;
    const int blocks = static_cast<int>(wanted < 4096 ? wanted : 4096);
    scan_kernel<<<blocks, kThreads, 0, queue>>>(*column, minimum, maximum, device);
    error = cudaGetLastError();
  }
  if (error == cudaSuccess)
    error = cudaMemcpyAsync(out, device, sizeof *out, cudaMemcpyDeviceToHost, queue);
  if (error == cudaSuccess) error = cudaStreamSynchronize(queue);
  cudaFree(device);
  return error == cudaSuccess ? ATALLA_OK : fail_cuda(error, "numeric scan");
}

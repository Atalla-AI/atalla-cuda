#include <stdio.h>
#include "atalla/api.h"
#include "atalla/device.h"

namespace {
thread_local char last_error[256] = "";
}

namespace atalla {
atalla_status fail(atalla_status status, const char *message) {
  snprintf(last_error, sizeof last_error, "%s", message);
  return status;
}

atalla_status fail_cuda(cudaError_t error, const char *where) {
  snprintf(last_error, sizeof last_error, "%s: %s", where, cudaGetErrorString(error));
  return error == cudaErrorMemoryAllocation ? ATALLA_OUT_OF_MEMORY : ATALLA_CUDA_ERROR;
}

atalla_status require_sm120() {
  int device = 0;
  cudaDeviceProp properties{};
  cudaError_t error = cudaGetDevice(&device);
  if (error == cudaSuccess) error = cudaGetDeviceProperties(&properties, device);
  if (error != cudaSuccess) return fail_cuda(error, "querying device");
  if (properties.major != 12 || properties.minor != 0)
    return fail(ATALLA_UNSUPPORTED_DEVICE, "this build requires compute capability 12.0 (sm_120)");
  return ATALLA_OK;
}
}  // namespace atalla

extern "C" int atalla_abi_version(void) { return ATALLA_CUDA_ABI_VERSION; }
extern "C" const char *atalla_last_error(void) { return last_error; }

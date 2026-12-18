/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "torchrec/experimental/memory_plan/csrc/virtual_arena.h"

#include <c10/cuda/CUDAException.h>
#ifndef USE_ROCM
#include <c10/cuda/driver_api.h>
#endif
#include <c10/util/Exception.h>
#include <c10/util/Logging.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>

namespace torchrec::memory_plan {
namespace {

// On CUDA, driver entry points come from c10::cuda::DriverAPI (dlopen'd
// libcuda). On ROCm this source is hipified, so cuMemCreate becomes
// hipMemCreate and the HIP runtime provides it, as for the caching allocator's
// expandable segments.
#ifdef USE_ROCM
#define VMM_DRIVER(fn) fn
#define VMM_DRIVER_CHECK(expr) C10_CUDA_CHECK(expr)
#else
#define VMM_DRIVER(fn) c10::cuda::DriverAPI::get()->fn##_
#define VMM_DRIVER_CHECK(expr) C10_CUDA_DRIVER_CHECK(expr)
#endif

CUdeviceptr toDevicePtr(char* p) {
#ifdef USE_ROCM
  return reinterpret_cast<CUdeviceptr>(p);
#else
  return static_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(p));
#endif
}

// Test hook (setTestRejectLargeAccess): 1 rejects the first access attempt on
// each run of 64 MiB handles, 2 rejects every attempt on them.
std::atomic<int> g_test_reject_large_access{0};

} // namespace

void setTestRejectLargeAccess(int mode) {
  g_test_reject_large_access.store(mode);
}

// Indices into units_ are bounded by construction: units_ is sized from the
// reserved range, and callers map only inside it.
// NOLINTBEGIN(facebook-hte-MemberUncheckedArrayBounds)
bool VirtualArena::reserve(int device, size_t bytes) {
  device_ = device;
  size_ = (bytes + kLargeHandle - 1) / kLargeHandle * kLargeHandle;
  CUdeviceptr base{};
  if (VMM_DRIVER(cuMemAddressReserve)(&base, size_, kLargeHandle, 0, 0ULL) !=
      CUDA_SUCCESS) {
#ifdef USE_ROCM
    (void)hipGetLastError();
#endif
    return false;
  }
#ifdef USE_ROCM
  base_ = reinterpret_cast<char*>(base);
#else
  // NOLINTNEXTLINE(performance-no-int-to-ptr): CUdeviceptr is an integer.
  base_ = reinterpret_cast<char*>(static_cast<uintptr_t>(base));
#endif
  units_.assign(size_ / kHandle, Unit{});
  // Handles are multiples of the driver's minimum granularity.
  CUmemAllocationProp prop = handleProp();
  size_t granularity = 0;
  if (VMM_DRIVER(cuMemGetAllocationGranularity)(
          &granularity, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) !=
          CUDA_SUCCESS ||
      granularity == 0 || kLargeHandle % granularity != 0) {
    disableLargeHandles();
  }
  return true;
}

// 64 MiB handles mapped now.
size_t VirtualArena::largeHandles() const {
  size_t n = 0;
  for (const auto& unit : units_) {
    n += unit.handle && unit.units == kPerLarge ? 1 : 0;
  }
  return n;
}

// Maps [offset, offset + mapExtent(offset, bytes)); 0 if out of memory or
// the driver refuses (nothing stays mapped), so the request falls back to the
// default pool.
size_t VirtualArena::map(size_t offset, size_t bytes) {
  const size_t first = offset / kHandle;
  const size_t last = first + mapExtent(offset, bytes) / kHandle;
  try {
    if (mapUnits(first, last)) {
      return (last - first) * kHandle;
    }
  } catch (const c10::Error& e) {
    clearDriverError();
    LOG(WARNING) << "planned arena: mapping failed on device " << device_
                 << ": " << e.what_without_backtrace();
  }
  unmapUnits(first, last);
  return 0;
}

// The bytes map(offset, bytes) maps: whole handles.
size_t VirtualArena::mapExtent(size_t offset, size_t bytes) const {
  const size_t first = offset / kHandle;
  size_t last = (offset + bytes + kHandle - 1) / kHandle;
#ifdef USE_ROCM
  // On MI350X, 2 MiB handles mapped next to 64 MiB ones in the same range
  // were rejected by hipMemSetAccess, while ranges of one handle size work.
  // So on ROCm the tail is mapped with a whole 64 MiB handle too (the range
  // is reserved in 64 MiB multiples): up to 62 MiB more than the plan needs.
  if (large_ok_ && first % kPerLarge == 0) {
    last =
        std::min(units_.size(), (last + kPerLarge - 1) / kPerLarge * kPerLarge);
  }
#endif
  return (last - first) * kHandle;
}

// Unmaps [offset, offset + bytes) (aligned to what was mapped).
void VirtualArena::unmapRange(size_t offset, size_t bytes) {
  unmapUnits(offset / kHandle, (offset + bytes) / kHandle);
}

void VirtualArena::release() {
  if (!base_) {
    return;
  }
  unmapUnits(0, units_.size());
  (void)cleanupOk(
      VMM_DRIVER(cuMemAddressFree)(toDevicePtr(base_), size_),
      "cuMemAddressFree");
  base_ = nullptr;
  units_.clear();
}

// Creates and maps the handles of [first, last) and sets access; false if
// out of memory. The caller unmaps [first, last) on failure.
bool VirtualArena::mapUnits(size_t first, size_t last) {
  for (size_t i = first; i < last;) {
    const size_t n = (large_ok_ && i % kPerLarge == 0 && i + kPerLarge <= last)
        ? kPerLarge
        : 1;
    if (n == kPerLarge && create(i, kLargeHandle)) {
      i += n;
      continue;
    }
#ifdef USE_ROCM
    // 2 MiB handles in a range of 64 MiB ones would be refused access.
    if (n == kPerLarge) {
      return false;
    }
#endif
    if (!createSmall(i, n)) {
      return false;
    }
    i += n;
  }
  for (size_t run = first; run < last;) {
    const size_t end = runEnd(run, last);
    if (units_[run].units == kPerLarge && !trySetLargeAccess(run, end)) {
      // The driver rejected access to 64 MiB handles (seen on MI350X):
      // map this run, and everything after it, with 2 MiB handles.
      disableLargeHandles();
      unmapUnits(run, end);
      if (!createSmall(run, end - run)) {
        return false;
      }
      continue;
    }
    setAccess(run, end);
    run = end;
  }
  return true;
}

void VirtualArena::clearDriverError() {
#ifdef USE_ROCM
  (void)hipGetLastError();
#else
  (void)cudaGetLastError();
#endif
}

// Unmapping runs in tensor deleters, which must not throw: a failed driver
// call leaks what it would have released.
template <typename Status>
bool VirtualArena::cleanupOk(Status status, const char* call) const {
  if (static_cast<int>(status) == 0) {
    return true;
  }
  clearDriverError();
  LOG(WARNING) << "planned arena: " << call << " failed on device " << device_
               << " (error " << static_cast<int>(status) << "); leaking it";
  return false;
}

CUmemAllocationProp VirtualArena::handleProp() const {
  CUmemAllocationProp prop = {};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  prop.location.id = device_;
  return prop;
}

bool VirtualArena::create(size_t i, size_t bytes) {
  CUmemAllocationProp prop = handleProp();
  CUmemGenericAllocationHandle handle{};
  if (VMM_DRIVER(cuMemCreate)(&handle, bytes, &prop, 0) != CUDA_SUCCESS) {
#ifdef USE_ROCM
    (void)hipGetLastError(); // hipMemCreate's OOM is sticky
#endif
    return false;
  }
  if (VMM_DRIVER(cuMemMap)(
          toDevicePtr(base_ + i * kHandle), bytes, 0, handle, 0ULL) !=
      CUDA_SUCCESS) {
    clearDriverError();
    VMM_DRIVER_CHECK(VMM_DRIVER(cuMemRelease)(handle));
    return false;
  }
  units_[i] = Unit{handle, bytes / kHandle};
  return true;
}

// n 2 MiB handles from unit i; on failure nothing of them stays mapped.
bool VirtualArena::createSmall(size_t i, size_t n) {
  for (size_t k = 0; k < n; ++k) {
    if (!create(i + k, kHandle)) {
      unmapUnits(i, i + k);
      return false;
    }
  }
  return true;
}

// End of the run of handles of unit first's size that starts at first.
size_t VirtualArena::runEnd(size_t first, size_t last) const {
  const size_t units = units_[first].units;
  size_t end = first;
  while (end < last && units_[end].units == units) {
    end += units;
  }
  return end;
}

void VirtualArena::disableLargeHandles() {
  if (large_ok_) {
    large_ok_ = false;
    LOG(WARNING) << "planned arena: the driver rejected access to 64 MiB "
                    "handles; mapping with 2 MiB handles on device "
                 << device_;
  }
}

// As the caching allocator: on ROCm >= 7.2 the host may read device memory
// directly (largeBar scalar reads), so it gets access too.
CUresult VirtualArena::accessStatus(size_t first, size_t last, bool host) {
#if defined(USE_ROCM) && (ROCM_VERSION >= 70200)
  const int kDesc = host ? 2 : 1;
#else
  (void)host;
  constexpr int kDesc = 1;
#endif
  std::array<CUmemAccessDesc, 2> desc{};
  desc[0].location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  desc[0].location.id = device_;
  desc[0].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
#if defined(USE_ROCM) && (ROCM_VERSION >= 70200)
  desc[1].location.type = CU_MEM_LOCATION_TYPE_HOST;
  desc[1].location.id = 0;
  desc[1].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
#endif
  return VMM_DRIVER(cuMemSetAccess)(
      toDevicePtr(base_ + first * kHandle),
      (last - first) * kHandle,
      desc.data(),
      kDesc);
}

bool VirtualArena::trySetAccess(
    size_t first,
    size_t last,
    bool host,
    bool reject) {
  if (!reject && accessStatus(first, last, host) == CUDA_SUCCESS) {
    return true;
  }
#ifdef USE_ROCM
  (void)hipGetLastError();
#else
  (void)cudaGetLastError();
#endif
  return false;
}

// Access to a run of 64 MiB handles if the caching allocator's way is
// rejected: device access only, after mapping the run again (ROCr can refuse
// a map that HIP reports as done). False if every way is rejected.
bool VirtualArena::trySetLargeAccess(size_t first, size_t last) {
  const int reject = g_test_reject_large_access.load();
  if (large_host_ok_) {
    if (trySetAccess(first, last, true, reject >= 1)) {
      return true;
    }
    remap(first, last);
  }
  if (!trySetAccess(first, last, false, reject >= 2)) {
    return false;
  }
  if (large_host_ok_) {
    large_host_ok_ = false;
    LOG(WARNING) << "planned arena: 64 MiB handles get device access only on "
                    "device "
                 << device_;
  }
  return true;
}

void VirtualArena::setAccess(size_t first, size_t last) {
  for (int attempt = 0;; ++attempt) {
    const auto status = accessStatus(first, last);
    if (status == CUDA_SUCCESS) {
      return;
    }
#ifdef USE_ROCM
    // HIP can report a map that ROCr refused, and setting access on it then
    // fails with invalid argument; mapping the run again clears it.
    if (status == CUDA_ERROR_INVALID_VALUE && attempt < kRocmRemapAttempts) {
      (void)hipGetLastError();
      remap(first, last);
      continue;
    }
#else
    (void)attempt;
#endif
    VMM_DRIVER_CHECK(status);
  }
}

// Unmaps the handles of [first, last) and maps new ones of the same sizes.
void VirtualArena::remap(size_t first, size_t last) {
  for (size_t i = first; i < last;) {
    const size_t units = units_[i].units;
    unmapUnits(i, i + 1);
    TORCH_CHECK(create(i, units * kHandle), "planned arena: remap failed");
    i += units;
  }
}

void VirtualArena::unmapUnits(size_t first, size_t last) {
  for (size_t i = first; i < last; ++i) {
    auto& unit = units_[i];
    if (!unit.handle) {
      continue;
    }
    if (cleanupOk(
            VMM_DRIVER(cuMemUnmap)(
                toDevicePtr(base_ + i * kHandle), unit.units * kHandle),
            "cuMemUnmap")) {
      (void)cleanupOk(VMM_DRIVER(cuMemRelease)(*unit.handle), "cuMemRelease");
    }
    unit = Unit{};
  }
}
// NOLINTEND(facebook-hte-MemberUncheckedArrayBounds)

#undef VMM_DRIVER_CHECK
#undef VMM_DRIVER

} // namespace torchrec::memory_plan

/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cuda.h>

#include <cstddef>
#include <optional>
#include <vector>

namespace torchrec::memory_plan {

// A reserved virtual range mapped on use. Whole 64 MiB slots get one 64 MiB
// handle, so mapping the arena takes 32x fewer driver calls than with 2 MiB
// handles (on H100: about 1 ms per GiB instead of 32); partial slots, and a
// slot whose 64 MiB handle can't be created, get 2 MiB handles, so the bytes
// mapped are the same as with 2 MiB handles throughout. The range is aligned
// to 64 MiB and access is set per run of same-size handles. If the driver still
// rejects access to a run of 64 MiB handles (hipMemSetAccess invalid argument
// on MI350X), that run is mapped again with 2 MiB handles, and so is everything
// the arena maps after it. Not thread-safe: the planned arena calls it under
// its lock.
class VirtualArena {
 public:
  static constexpr size_t kHandle = 2ul << 20;
  static constexpr size_t kLargeHandle = 64ul << 20;
  static constexpr size_t kPerLarge = kLargeHandle / kHandle;

  // Reserves bytes (rounded up to 64 MiB) of address space on device; false if
  // the driver refuses.
  bool reserve(int device, size_t bytes);
  // 64 MiB handles mapped now.
  size_t largeHandles() const;
  char* base() const {
    return base_;
  }
  // Maps [offset, offset + mapExtent(offset, bytes)); 0 if out of memory or
  // the driver refuses (nothing stays mapped).
  size_t map(size_t offset, size_t bytes);
  // The bytes map(offset, bytes) maps: whole handles.
  size_t mapExtent(size_t offset, size_t bytes) const;
  // Unmaps [offset, offset + bytes) (aligned to what was mapped).
  void unmapRange(size_t offset, size_t bytes);
  // Unmaps everything and frees the address range.
  void release();

 private:
#ifdef USE_ROCM
  static constexpr int kRocmRemapAttempts = 3;
#endif

  // A handle mapped at this 2 MiB unit, covering `units` units.
  struct Unit {
    std::optional<CUmemGenericAllocationHandle> handle;
    size_t units{0};
  };

  bool mapUnits(size_t first, size_t last);
  static void clearDriverError();
  template <typename Status>
  bool cleanupOk(Status status, const char* call) const;
  CUmemAllocationProp handleProp() const;
  bool create(size_t i, size_t bytes);
  bool createSmall(size_t i, size_t n);
  size_t runEnd(size_t first, size_t last) const;
  void disableLargeHandles();
  CUresult accessStatus(size_t first, size_t last, bool host = true);
  bool trySetAccess(size_t first, size_t last, bool host, bool reject);
  bool trySetLargeAccess(size_t first, size_t last);
  void setAccess(size_t first, size_t last);
  void remap(size_t first, size_t last);
  void unmapUnits(size_t first, size_t last);

  int device_{0};
  char* base_{nullptr};
  size_t size_{0};
  bool large_ok_{true};
  bool large_host_ok_{true};
  std::vector<Unit> units_;
};

// Test hook: 1 makes the driver's first access attempt on each run of 64 MiB
// handles count as rejected, 2 every attempt; 0 restores normal behavior.
void setTestRejectLargeAccess(int mode);

} // namespace torchrec::memory_plan

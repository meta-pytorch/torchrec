/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <c10/core/CachingDeviceAllocator.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace torchrec::memory_plan {

// A memory plan: one entry per position in each column (offset -1 leaves the
// position unplanned, life is how many later positions it outlives). Plans
// cover default-stream requests only.
struct PlanSpec {
  std::vector<int64_t> sizes;
  std::vector<int64_t> slots;
  std::vector<int64_t> offsets;
  std::vector<int64_t> lives;
  int64_t arena_bytes{0};
  int64_t min_size{0};
  double tolerance{0.0};
};

// Serves a memory plan (default stream only) from one arena on
// one device, behind the forwarding allocator. Thread-safe. alloc() returns
// nullptr to decline; the caller then serves the request from the wrapped
// allocator.
class PlannedArena {
 public:
  PlannedArena();
  ~PlannedArena();
  PlannedArena(const PlannedArena&) = delete;
  PlannedArena& operator=(const PlannedArena&) = delete;
  PlannedArena(PlannedArena&&) = delete;
  PlannedArena& operator=(PlannedArena&&) = delete;

  void load(const PlanSpec& spec, bool aligned, bool oob_fit, bool verify_only);
  void disable();
  void boundary();
  size_t minSize() const;

  void* alloc(size_t size, int device, cudaStream_t stream);
  // Each returns false when ptr is not a live planned allocation.
  bool free(void* ptr);
  bool recordStream(void* ptr, c10::cuda::CUDAStream stream);
  bool sizeOf(const void* ptr, size_t* size) const;

  // Unmaps arena pieces that hold no live or pending allocation; returns the
  // bytes unmapped.
  size_t releaseIdle();

  // Releases the wrapped allocator's cache before the arena maps memory at
  // switch-on, and before a retry when mapping runs out of memory.
  void setReleaseCache(std::function<void()> fn);
  // Called after the arena maps or unmaps memory.
  void setOnMapped(std::function<void()> fn);
  // Whether a CUDA graph capture is underway on the arena's device; nothing is
  // unmapped and no event queried then.
  void setCaptureActive(std::function<bool()> fn);
  // Whether the arena may map this many more bytes; a piece it may not map is
  // treated as out of memory.
  void setMayMap(std::function<bool(size_t)> fn);

  // Counters, in planned.STATS order, then requests, live_bytes and
  // deferred_frees.
  std::vector<int64_t> stats() const;
  uint64_t releaseCalls() const;
  int device() const;
  size_t liveBytes() const;
  size_t mappedBytes() const;
  // 64 MiB handles mapped now (the rest of the arena uses 2 MiB handles).
  size_t largeHandles() const;

  void enableLog(bool enabled);
  // One "request size stream position offset" line per matched request.
  size_t dumpLog(const std::string& path) const;

  std::vector<c10::CachingDeviceAllocator::SegmentInfo> segments() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Test hook: 1 makes the driver's first access attempt on each run of 64 MiB
// handles count as rejected, 2 every attempt; 0 restores normal behavior.
void setTestRejectLargeAccess(int mode);

} // namespace torchrec::memory_plan

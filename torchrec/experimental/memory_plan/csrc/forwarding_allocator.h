/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <c10/cuda/CUDACachingAllocator.h>

#include "torchrec/experimental/memory_plan/csrc/planned_arena.h"

#include <array>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <optional>

namespace torchrec::memory_plan {

namespace cca = c10::cuda::CUDACachingAllocator;

struct ForwardingCounters {
  std::atomic<int64_t> allocate{0};
  std::atomic<int64_t> raw_alloc{0};
  std::atomic<int64_t> raw_delete{0};
  std::atomic<int64_t> record_stream{0};
  std::atomic<int64_t> empty_cache{0};
  std::atomic<int64_t> begin_allocate_to_pool{0};
};

// A CUDA allocator that wraps the allocator that was current when it was
// installed (the native caching allocator by default). Once a memory plan is
// loaded, it serves planned allocations from its arena and forwards
// everything else, and everything it declines, to the wrapped allocator. It
// never plans inside a private-pool scope (MemPool, CUDA graph capture).
class ForwardingAllocator final : public cca::CUDAAllocator {
 public:
  explicit ForwardingAllocator(cca::CUDAAllocator* inner);

  const ForwardingCounters& counters() const {
    return counters_;
  }
  cca::CUDAAllocator* inner() const {
    return inner_;
  }
  PlannedArena& planner() {
    return planner_;
  }

  // Loads a plan; it is picked up on the next eligible request.
  void
  loadPlan(const PlanSpec& spec, bool aligned, bool oob_fit, bool verify_only);
  void freePlanned(void* ptr);

  c10::DataPtr allocate(size_t n) override;
  c10::DeleterFnPtr raw_deleter() const override;
  void copy_data(void* dest, const void* src, std::size_t count) const override;
  std::optional<c10::AllocationStreamInfo> allocation_stream_info(
      const void* ptr) const override;

  bool initialized() override;
  void emptyCache(c10::MempoolId_t mempool_id) override;
  c10::CachingDeviceAllocator::DeviceStats getDeviceStats(
      c10::DeviceIndex device) override;
  void resetAccumulatedStats(c10::DeviceIndex device) override;
  void resetPeakStats(c10::DeviceIndex device) override;
  std::pair<size_t, size_t> getMemoryInfo(c10::DeviceIndex device) override;

  void* raw_alloc(size_t nbytes) override;
  void* raw_alloc_with_stream(size_t nbytes, cudaStream_t stream) override;
  void raw_delete(void* ptr) override;
  void init(int device_count) override;
  double getMemoryFraction(c10::DeviceIndex device) override;
  void setMemoryFraction(double fraction, c10::DeviceIndex device) override;
  std::vector<cca::StreamSegmentSize> getExpandableSegmentSizes(
      c10::DeviceIndex device) override;
  void enable(bool value) override;
  bool isEnabled() const override;
  void cacheInfo(c10::DeviceIndex device, size_t* largestBlock) override;
  void* getBaseAllocation(void* ptr, size_t* size) override;
  using cca::CUDAAllocator::recordStream;
  void recordStream(const c10::DataPtr& ptr, c10::cuda::CUDAStream stream)
      override;
  cca::SnapshotInfo snapshot(c10::MempoolId_t mempool_id, bool include_traces)
      override;
  void beginAllocateToPool(
      c10::DeviceIndex device,
      c10::MempoolId_t mempool_id,
      std::function<bool(cudaStream_t)> filter) override;
  void beginAllocateToPoolNoGrow(
      c10::DeviceIndex device,
      c10::MempoolId_t mempool_id,
      std::function<bool(cudaStream_t)> filter) override;
  void endAllocateToPool(c10::DeviceIndex device, c10::MempoolId_t mempool_id)
      override;
  void markCaptureBegin(c10::DeviceIndex device) override;
  void markCaptureEnd(c10::DeviceIndex device) override;
  bool isCaptureContext(c10::DeviceIndex device) override;
  void releasePool(c10::DeviceIndex device, c10::MempoolId_t mempool_id)
      override;
  int getPoolUseCount(c10::DeviceIndex device, c10::MempoolId_t mempool_id)
      override;
  void createOrIncrefPool(
      c10::DeviceIndex device,
      c10::MempoolId_t mempool_id,
      std::shared_ptr<cca::CUDAAllocator> allocator) override;
  void setUseOnOOM(
      c10::DeviceIndex device,
      c10::MempoolId_t mempool_id,
      bool use_on_oom) override;
  void setNoSplit(c10::DeviceIndex device, c10::MempoolId_t mempool_id)
      override;
  bool checkPoolLiveAllocations(
      c10::DeviceIndex device,
      c10::MempoolId_t mempool_id,
      const std::unordered_set<void*>& expected_live_allocations,
      bool include_in_flight) override;
  cca::ShareableHandle shareIpcHandle(void* ptr) override;
  std::shared_ptr<void> getIpcDevPtr(std::string handle) override;
  bool isHistoryEnabled() override;
  std::shared_ptr<c10::GatheredContext> getContextForPointer(
      const void* ptr) override;
  void recordHistory(
      bool enabled,
      c10::CachingDeviceAllocator::CreateContextFn context_recorder,
      size_t alloc_trace_max_entries,
      c10::CachingDeviceAllocator::RecordContext when,
      bool clearHistory,
      const std::vector<std::string>& skip_actions) override;
  void recordAnnotation(
      const std::vector<std::pair<std::string, std::string>>& md) override;
  void pushCompileContext(std::string& md) override;
  void popCompileContext() override;
  bool supportsUserMetadata() override;
  void setUserMetadata(const std::string& metadata) override;
  std::string getUserMetadata() override;
  void annotateMemory(const void* ptr, const std::string& metadata) override;
  void attachOutOfMemoryObserver(cca::OutOfMemoryObserver observer) override;
  void attachOomRejectionObserver(cca::OomRejectionObserver observer) override;
  void setAllocFailReclaimHook(cca::AllocFailReclaimHook hook) override;
  void attachAllocatorTraceTracker(
      c10::CachingDeviceAllocator::AllocatorTraceTracker tracker) override;
  void enablePeerAccess(c10::DeviceIndex dev, c10::DeviceIndex dev_to_access)
      override;
  cudaError_t memcpyAsync(
      void* dst,
      int dstDevice,
      const void* src,
      int srcDevice,
      size_t count,
      cudaStream_t stream,
      bool p2p_enabled) override;
  std::shared_ptr<cca::AllocatorState> getCheckpointState(
      c10::DeviceIndex device,
      c10::MempoolId_t id) override;
  cca::CheckpointDelta setCheckpointPoolState(
      c10::DeviceIndex device,
      std::shared_ptr<cca::AllocatorState> pps) override;
  void restoreExpandableSegment(
      c10::DeviceIndex device,
      cudaStream_t stream,
      c10::MempoolId_t mempool_id,
      bool is_small,
      size_t address,
      size_t reserve_size,
      size_t segment_size,
      c10::cuda::CUDACachingAllocator::Expandable_Segments_Handle_Type
          handle_type,
      const std::vector<std::pair<size_t, size_t>>& mapped_ranges) override;
  c10::DataPtr allocateWithAddress(size_t size, void* addr) override;
  std::string name() override;

 private:
  static constexpr size_t kMaxDevices = 64;

  static bool inRange(c10::DeviceIndex device);
  // Cheap checks first: most allocations are below the plan's minimum size.
  bool plannable(size_t n) const;
  bool outsidePoolScopes(c10::DeviceIndex device) const;
  bool anyCaptureActive() const;
  static void decrementToZero(std::atomic<int>& count);
  template <typename Fn>
  auto forwardWithRetry(Fn&& fn) -> decltype(fn());
  void onArenaMapped();
  void applyMemoryFraction(c10::DeviceIndex device);
  bool fitsMemoryFraction(c10::DeviceIndex device, size_t bytes);
  int64_t arenaReserved(c10::DeviceIndex device) const;
  void notePeak(c10::DeviceIndex device, size_t stat, int64_t combined);

  cca::CUDAAllocator* inner_;
  mutable ForwardingCounters counters_;
  PlannedArena planner_;
  std::atomic<bool> plan_loaded_{false};
  std::atomic<size_t> plan_min_size_{SIZE_MAX};
  std::array<std::atomic<int>, kMaxDevices> pool_scopes_{};
  std::array<std::atomic<int>, kMaxDevices> captures_{};
  // Combined (wrapped plus planned) peaks: reserved, allocated, active,
  // requested.
  static constexpr size_t kPeakStats = 4;
  std::array<std::array<std::atomic<int64_t>, kPeakStats>, kMaxDevices>
      combined_peaks_{};
  std::mutex fraction_mutex_;
  std::array<std::optional<double>, kMaxDevices> requested_fraction_{};
  std::array<int64_t, kMaxDevices> fraction_arena_bytes_{};
};

enum class InstallResult : int64_t {
  kInstalled = 0,
  kAlreadyInstalled = 1,
  kRefusedInitialized = 2,
  kRefusedBackend = 3,
  kNotRequested = 4,
};

// The setting that selects the planned allocator, shaped like
// PYTORCH_CUDA_ALLOC_CONF's backend:<name>: "planned" installs it.
constexpr const char* kBackendEnv = "TORCHREC_CUDA_ALLOC_BACKEND";

// Installs the forwarding allocator as the process CUDA allocator. It wraps
// only the native caching allocator: any other selected backend is refused
// before either entry point changes. It refuses once the current allocator has
// initialized, unless allow_after_init is set (the wrapped instance is the
// same one, so earlier allocations still free through it). Only an install
// before initialization, during single-threaded startup, also replaces the c10
// allocator registry entry: c10::SetAllocator is init-only and its registry is
// read without synchronization. That write uses the native allocator's
// priority, as CUDAPluggableAllocator's changeCurrentAllocator does, so a later
// pre-init swap through it replaces both entry points.
InstallResult installForwardingAllocator(bool allow_after_init);
ForwardingAllocator* installedForwardingAllocator();
// Installs it (after initialization too, without the registry write) if
// kBackendEnv is "planned"; otherwise kNotRequested.
InstallResult installFromEnv();

} // namespace torchrec::memory_plan

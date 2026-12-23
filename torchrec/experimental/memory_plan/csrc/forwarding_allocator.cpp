/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "torchrec/experimental/memory_plan/csrc/forwarding_allocator.h"

#include <c10/core/Allocator.h>
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/util/Exception.h>

#include <algorithm>
#include <cstdlib>
#include <mutex>
#include <string_view>

namespace torchrec::memory_plan {

namespace {
constexpr auto kRelaxed = std::memory_order_relaxed;

void bump(std::atomic<int64_t>& counter) {
  counter.fetch_add(1, kRelaxed);
}

constexpr size_t kPlanRounding = 512;

void plannedDelete(void* ptr) {
  if (auto* wrapper = installedForwardingAllocator()) {
    wrapper->freePlanned(ptr);
  }
}

constexpr auto kAggregate =
    static_cast<size_t>(c10::CachingAllocator::StatType::AGGREGATE);
} // namespace

ForwardingAllocator::ForwardingAllocator(cca::CUDAAllocator* inner)
    : inner_{inner} {
  // The wrapped allocator, not this one: the arena's cache release must not
  // recurse into the planner. It runs under the arena's lock, and while memory
  // history is recorded the wrapped emptyCache may take the GIL to gather a
  // stack; a thread holding the GIL and waiting for the arena (freeing a
  // planned tensor, reading stats) would then deadlock. So the cache is not
  // released while history is recorded.
  planner_.setReleaseCache([this] {
    if (!inner_->isHistoryEnabled()) {
      inner_->emptyCache({0, 0});
    }
  });
  planner_.setOnMapped([this] { onArenaMapped(); });
  planner_.setMayMap([this](size_t bytes) {
    return fitsMemoryFraction(
        static_cast<c10::DeviceIndex>(planner_.device()), bytes);
  });
  planner_.setCaptureActive([this] { return anyCaptureActive(); });
}

void ForwardingAllocator::loadPlan(
    const PlanSpec& spec,
    bool aligned,
    bool oob_fit,
    bool verify_only) {
  planner_.load(spec, aligned, oob_fit, verify_only);
  plan_min_size_.store(planner_.minSize());
  plan_loaded_.store(true);
}

void ForwardingAllocator::freePlanned(void* ptr) {
  planner_.free(ptr);
}

bool ForwardingAllocator::inRange(c10::DeviceIndex device) {
  return device >= 0 && static_cast<size_t>(device) < kMaxDevices;
}

bool ForwardingAllocator::plannable(size_t n) const {
  const size_t rounded =
      (n + kPlanRounding - 1) / kPlanRounding * kPlanRounding;
  return plan_loaded_.load(kRelaxed) &&
      rounded >= plan_min_size_.load(kRelaxed);
}

// A scope opened before a late install ends here without a matching begin.
void ForwardingAllocator::decrementToZero(std::atomic<int>& count) {
  int n = count.load();
  while (n > 0 && !count.compare_exchange_weak(n, n - 1)) {
  }
}

bool ForwardingAllocator::outsidePoolScopes(c10::DeviceIndex device) const {
  return inRange(device) && pool_scopes_[device].load() == 0 &&
      captures_[device].load() == 0;
}

// A capture on any device counts: the arena's device sync and unmap can
// invalidate a global-mode capture on another device.
bool ForwardingAllocator::anyCaptureActive() const {
  return std::any_of(captures_.begin(), captures_.end(), [](const auto& n) {
    return n.load() > 0;
  });
}

// On an out-of-memory from the wrapped allocator, unmap idle arena pieces and
// retry once.
template <typename Fn>
auto ForwardingAllocator::forwardWithRetry(Fn&& fn) -> decltype(fn()) {
  try {
    return fn();
  } catch (const c10::OutOfMemoryError&) {
    if (!plan_loaded_.load(kRelaxed) || planner_.releaseIdle() == 0) {
      throw;
    }
  }
  return fn();
}

c10::DataPtr ForwardingAllocator::allocate(size_t n) {
  bump(counters_.allocate);
  if (plannable(n)) {
    const auto device = c10::cuda::current_device();
    if (outsidePoolScopes(device)) {
      const auto stream = c10::cuda::getCurrentCUDAStream(device).stream();
      if (void* ptr = planner_.alloc(n, device, stream)) {
        return {
            ptr,
            ptr,
            &plannedDelete,
            c10::Device(c10::DeviceType::CUDA, device)};
      }
    }
  }
  return forwardWithRetry([&] { return inner_->allocate(n); });
}

// The wrapped allocator's own deleter: PyTorch compares storages' deleters with
// it (record_stream, CUDA graph trees). Allocator::raw_allocate could take a
// planned block and free it here, but on CUDA only raw_alloc is used, which is
// never planned.
c10::DeleterFnPtr ForwardingAllocator::raw_deleter() const {
  return inner_->raw_deleter();
}

void ForwardingAllocator::copy_data(
    void* dest,
    const void* src,
    std::size_t count) const {
  inner_->copy_data(dest, src, count);
}

std::optional<c10::AllocationStreamInfo>
ForwardingAllocator::allocation_stream_info(const void* ptr) const {
  return inner_->allocation_stream_info(ptr);
}

bool ForwardingAllocator::initialized() {
  return inner_->initialized();
}

void ForwardingAllocator::emptyCache(c10::MempoolId_t mempool_id) {
  bump(counters_.empty_cache);
  inner_->emptyCache(mempool_id);
}

int64_t ForwardingAllocator::arenaReserved(c10::DeviceIndex device) const {
  if (!plan_loaded_.load(kRelaxed) || planner_.device() != device) {
    return 0;
  }
  return static_cast<int64_t>(planner_.mappedBytes());
}

void ForwardingAllocator::notePeak(
    c10::DeviceIndex device,
    size_t stat,
    int64_t combined) {
  if (!inRange(device)) {
    return;
  }
  auto& peak = combined_peaks_[device][stat];
  int64_t seen = peak.load();
  while (combined > seen && !peak.compare_exchange_weak(seen, combined)) {
  }
}

// Planned memory is added to the wrapped allocator's numbers: the arena's
// mapped bytes to reserved, live planned bytes to allocated and active.
// Combined peaks are sampled, not tracked per event: the reserved peak at each
// stats read and arena growth, the allocated and active peaks at each stats
// read only, so a planned peak between reads (e.g. mid-backward) is missed.
// The combined peaks outlive the arena, until resetPeakStats.
c10::CachingDeviceAllocator::DeviceStats ForwardingAllocator::getDeviceStats(
    c10::DeviceIndex device) {
  auto stats = inner_->getDeviceStats(device);
  const std::array<decltype(&stats.reserved_bytes[kAggregate]), kPeakStats>
      combined{
          &stats.reserved_bytes[kAggregate],
          &stats.allocated_bytes[kAggregate],
          &stats.active_bytes[kAggregate],
          &stats.requested_bytes[kAggregate]};
  const int64_t arena = arenaReserved(device);
  if (arena != 0) {
    const auto live = static_cast<int64_t>(planner_.liveBytes());
    combined[0]->current += arena;
    for (size_t k = 1; k < kPeakStats; ++k) {
      combined[k]->current += live;
    }
  }
  if (!inRange(device)) {
    return stats;
  }
  for (size_t k = 0; k < kPeakStats; ++k) {
    if (arena != 0) {
      notePeak(device, k, combined[k]->current);
    }
    combined[k]->peak =
        std::max(combined[k]->peak, combined_peaks_[device][k].load());
  }
  return stats;
}

void ForwardingAllocator::resetAccumulatedStats(c10::DeviceIndex device) {
  inner_->resetAccumulatedStats(device);
}

void ForwardingAllocator::resetPeakStats(c10::DeviceIndex device) {
  inner_->resetPeakStats(device);
  if (inRange(device)) {
    for (auto& peak : combined_peaks_[device]) {
      peak.store(0);
    }
  }
}

// Called by the arena under its own lock whenever its mapped bytes change.
void ForwardingAllocator::onArenaMapped() {
  const auto device = static_cast<c10::DeviceIndex>(planner_.device());
  const int64_t arena = arenaReserved(device);
  notePeak(
      device,
      0,
      inner_->getDeviceStats(device).reserved_bytes[kAggregate].current +
          arena);
  if (!inRange(device)) {
    return;
  }
  std::lock_guard<std::mutex> lock(fraction_mutex_);
  fraction_arena_bytes_[device] = arena;
  applyMemoryFraction(device);
}

// A requested memory fraction covers the arena too: the wrapped allocator
// gets what is left after the arena's mapped bytes, as the arena last
// reported them (reading the arena here would take its lock under
// fraction_mutex_, inverting the order). Called with fraction_mutex_ held.
void ForwardingAllocator::applyMemoryFraction(c10::DeviceIndex device) {
  const auto& requested = requested_fraction_[device];
  if (!requested) {
    return;
  }
  const auto total = static_cast<double>(inner_->getMemoryInfo(device).second);
  inner_->setMemoryFraction(
      std::max(
          0.0,
          *requested -
              static_cast<double>(fraction_arena_bytes_[device]) / total),
      device);
}

// Under a requested memory fraction, the arena maps only what fits next to the
// wrapped allocator's reserved memory. The wrapped allocator's cap is lowered
// for the piece before its reserved memory is read, so it can't grow into the
// piece meanwhile; a piece that doesn't fit (or fails to map, see
// PlannedArena) puts the cap back. Called under the arena's lock, so the arena
// is read before fraction_mutex_ is taken.
bool ForwardingAllocator::fitsMemoryFraction(
    c10::DeviceIndex device,
    size_t bytes) {
  if (!inRange(device)) {
    return true;
  }
  const int64_t arena = arenaReserved(device);
  std::lock_guard<std::mutex> lock(fraction_mutex_);
  const auto& requested = requested_fraction_[device];
  if (!requested) {
    return true;
  }
  fraction_arena_bytes_[device] = arena + static_cast<int64_t>(bytes);
  applyMemoryFraction(device);
  const auto total = static_cast<double>(inner_->getMemoryInfo(device).second);
  const auto inner_reserved = static_cast<double>(
      inner_->getDeviceStats(device).reserved_bytes[kAggregate].current);
  if (inner_reserved + static_cast<double>(fraction_arena_bytes_[device]) <=
      *requested * total) {
    return true;
  }
  fraction_arena_bytes_[device] = arena;
  applyMemoryFraction(device);
  return false;
}

std::pair<size_t, size_t> ForwardingAllocator::getMemoryInfo(
    c10::DeviceIndex device) {
  return inner_->getMemoryInfo(device);
}

void* ForwardingAllocator::raw_alloc(size_t nbytes) {
  bump(counters_.raw_alloc);
  return forwardWithRetry([&] { return inner_->raw_alloc(nbytes); });
}

void* ForwardingAllocator::raw_alloc_with_stream(
    size_t nbytes,
    cudaStream_t stream) {
  bump(counters_.raw_alloc);
  return forwardWithRetry(
      [&] { return inner_->raw_alloc_with_stream(nbytes, stream); });
}

void ForwardingAllocator::raw_delete(void* ptr) {
  bump(counters_.raw_delete);
  if (plan_loaded_.load(kRelaxed) && planner_.free(ptr)) {
    return;
  }
  inner_->raw_delete(ptr);
}

void ForwardingAllocator::init(int device_count) {
  inner_->init(device_count);
}

double ForwardingAllocator::getMemoryFraction(c10::DeviceIndex device) {
  if (inRange(device)) {
    std::lock_guard<std::mutex> lock(fraction_mutex_);
    if (requested_fraction_[device]) {
      return *requested_fraction_[device];
    }
  }
  return inner_->getMemoryFraction(device);
}

void ForwardingAllocator::setMemoryFraction(
    double fraction,
    c10::DeviceIndex device) {
  if (!inRange(device)) {
    inner_->setMemoryFraction(fraction, device);
    return;
  }
  std::lock_guard<std::mutex> lock(fraction_mutex_);
  requested_fraction_[device] = fraction;
  applyMemoryFraction(device);
}

std::vector<cca::StreamSegmentSize>
ForwardingAllocator::getExpandableSegmentSizes(c10::DeviceIndex device) {
  return inner_->getExpandableSegmentSizes(device);
}

void ForwardingAllocator::enable(bool value) {
  inner_->enable(value);
}

bool ForwardingAllocator::isEnabled() const {
  return inner_->isEnabled();
}

void ForwardingAllocator::cacheInfo(
    c10::DeviceIndex device,
    size_t* largestBlock) {
  inner_->cacheInfo(device, largestBlock);
}

void* ForwardingAllocator::getBaseAllocation(void* ptr, size_t* size) {
  if (plan_loaded_.load(kRelaxed) && planner_.sizeOf(ptr, size)) {
    return ptr;
  }
  return inner_->getBaseAllocation(ptr, size);
}

void ForwardingAllocator::recordStream(
    const c10::DataPtr& ptr,
    c10::cuda::CUDAStream stream) {
  bump(counters_.record_stream);
  if (ptr.get_deleter() == &plannedDelete) {
    planner_.recordStream(ptr.get(), stream);
    return;
  }
  inner_->recordStream(ptr, stream);
}

cca::SnapshotInfo ForwardingAllocator::snapshot(
    c10::MempoolId_t mempool_id,
    bool include_traces) {
  auto info = inner_->snapshot(mempool_id, include_traces);
  if (plan_loaded_.load(kRelaxed) && mempool_id == c10::MempoolId_t{0, 0}) {
    auto arena = planner_.segments();
    info.segments.insert(info.segments.end(), arena.begin(), arena.end());
  }
  return info;
}

// Allocations inside a private-pool scope (MemPool, graph capture) belong to
// that pool: the planner stays out of them on the scope's device.
void ForwardingAllocator::beginAllocateToPool(
    c10::DeviceIndex device,
    c10::MempoolId_t mempool_id,
    std::function<bool(cudaStream_t)> filter) {
  bump(counters_.begin_allocate_to_pool);
  if (inRange(device)) {
    ++pool_scopes_[device];
  }
  inner_->beginAllocateToPool(device, mempool_id, std::move(filter));
}

void ForwardingAllocator::beginAllocateToPoolNoGrow(
    c10::DeviceIndex device,
    c10::MempoolId_t mempool_id,
    std::function<bool(cudaStream_t)> filter) {
  bump(counters_.begin_allocate_to_pool);
  if (inRange(device)) {
    ++pool_scopes_[device];
  }
  inner_->beginAllocateToPoolNoGrow(device, mempool_id, std::move(filter));
}

void ForwardingAllocator::endAllocateToPool(
    c10::DeviceIndex device,
    c10::MempoolId_t mempool_id) {
  inner_->endAllocateToPool(device, mempool_id);
  if (inRange(device)) {
    decrementToZero(pool_scopes_[device]);
  }
}

void ForwardingAllocator::markCaptureBegin(c10::DeviceIndex device) {
  if (inRange(device)) {
    ++captures_[device];
  }
  inner_->markCaptureBegin(device);
}

void ForwardingAllocator::markCaptureEnd(c10::DeviceIndex device) {
  inner_->markCaptureEnd(device);
  if (inRange(device)) {
    decrementToZero(captures_[device]);
  }
}

bool ForwardingAllocator::isCaptureContext(c10::DeviceIndex device) {
  return inner_->isCaptureContext(device);
}

void ForwardingAllocator::releasePool(
    c10::DeviceIndex device,
    c10::MempoolId_t mempool_id) {
  inner_->releasePool(device, mempool_id);
}

int ForwardingAllocator::getPoolUseCount(
    c10::DeviceIndex device,
    c10::MempoolId_t mempool_id) {
  return inner_->getPoolUseCount(device, mempool_id);
}

void ForwardingAllocator::createOrIncrefPool(
    c10::DeviceIndex device,
    c10::MempoolId_t mempool_id,
    std::shared_ptr<cca::CUDAAllocator> allocator) {
  inner_->createOrIncrefPool(device, mempool_id, std::move(allocator));
}

void ForwardingAllocator::setUseOnOOM(
    c10::DeviceIndex device,
    c10::MempoolId_t mempool_id,
    bool use_on_oom) {
  inner_->setUseOnOOM(device, mempool_id, use_on_oom);
}

void ForwardingAllocator::setNoSplit(
    c10::DeviceIndex device,
    c10::MempoolId_t mempool_id) {
  inner_->setNoSplit(device, mempool_id);
}

bool ForwardingAllocator::checkPoolLiveAllocations(
    c10::DeviceIndex device,
    c10::MempoolId_t mempool_id,
    const std::unordered_set<void*>& expected_live_allocations,
    bool include_in_flight) {
  return inner_->checkPoolLiveAllocations(
      device, mempool_id, expected_live_allocations, include_in_flight);
}

cca::ShareableHandle ForwardingAllocator::shareIpcHandle(void* ptr) {
  return inner_->shareIpcHandle(ptr);
}

std::shared_ptr<void> ForwardingAllocator::getIpcDevPtr(std::string handle) {
  return inner_->getIpcDevPtr(std::move(handle));
}

bool ForwardingAllocator::isHistoryEnabled() {
  return inner_->isHistoryEnabled();
}

std::shared_ptr<c10::GatheredContext> ForwardingAllocator::getContextForPointer(
    const void* ptr) {
  return inner_->getContextForPointer(ptr);
}

void ForwardingAllocator::recordHistory(
    bool enabled,
    c10::CachingDeviceAllocator::CreateContextFn context_recorder,
    size_t alloc_trace_max_entries,
    c10::CachingDeviceAllocator::RecordContext when,
    bool clearHistory,
    const std::vector<std::string>& skip_actions) {
  inner_->recordHistory(
      enabled,
      context_recorder,
      alloc_trace_max_entries,
      when,
      clearHistory,
      skip_actions);
}

void ForwardingAllocator::recordAnnotation(
    const std::vector<std::pair<std::string, std::string>>& md) {
  inner_->recordAnnotation(md);
}

void ForwardingAllocator::pushCompileContext(std::string& md) {
  inner_->pushCompileContext(md);
}

void ForwardingAllocator::popCompileContext() {
  inner_->popCompileContext();
}

bool ForwardingAllocator::supportsUserMetadata() {
  return inner_->supportsUserMetadata();
}

void ForwardingAllocator::setUserMetadata(const std::string& metadata) {
  inner_->setUserMetadata(metadata);
}

std::string ForwardingAllocator::getUserMetadata() {
  return inner_->getUserMetadata();
}

void ForwardingAllocator::annotateMemory(
    const void* ptr,
    const std::string& metadata) {
  inner_->annotateMemory(ptr, metadata);
}

void ForwardingAllocator::attachOutOfMemoryObserver(
    cca::OutOfMemoryObserver observer) {
  inner_->attachOutOfMemoryObserver(std::move(observer));
}

void ForwardingAllocator::attachOomRejectionObserver(
    cca::OomRejectionObserver observer) {
  inner_->attachOomRejectionObserver(std::move(observer));
}

void ForwardingAllocator::setAllocFailReclaimHook(
    cca::AllocFailReclaimHook hook) {
  inner_->setAllocFailReclaimHook(std::move(hook));
}

void ForwardingAllocator::attachAllocatorTraceTracker(
    c10::CachingDeviceAllocator::AllocatorTraceTracker tracker) {
  inner_->attachAllocatorTraceTracker(std::move(tracker));
}

void ForwardingAllocator::enablePeerAccess(
    c10::DeviceIndex dev,
    c10::DeviceIndex dev_to_access) {
  inner_->enablePeerAccess(dev, dev_to_access);
}

cudaError_t ForwardingAllocator::memcpyAsync(
    void* dst,
    int dstDevice,
    const void* src,
    int srcDevice,
    size_t count,
    cudaStream_t stream,
    bool p2p_enabled) {
  return inner_->memcpyAsync(
      dst, dstDevice, src, srcDevice, count, stream, p2p_enabled);
}

std::shared_ptr<cca::AllocatorState> ForwardingAllocator::getCheckpointState(
    c10::DeviceIndex device,
    c10::MempoolId_t id) {
  return inner_->getCheckpointState(device, id);
}

cca::CheckpointDelta ForwardingAllocator::setCheckpointPoolState(
    c10::DeviceIndex device,
    std::shared_ptr<cca::AllocatorState> pps) {
  return inner_->setCheckpointPoolState(device, std::move(pps));
}

void ForwardingAllocator::restoreExpandableSegment(
    c10::DeviceIndex device,
    cudaStream_t stream,
    c10::MempoolId_t mempool_id,
    bool is_small,
    size_t address,
    size_t reserve_size,
    size_t segment_size,
    c10::cuda::CUDACachingAllocator::Expandable_Segments_Handle_Type
        handle_type,
    const std::vector<std::pair<size_t, size_t>>& mapped_ranges) {
  inner_->restoreExpandableSegment(
      device,
      stream,
      mempool_id,
      is_small,
      address,
      reserve_size,
      segment_size,
      handle_type,
      mapped_ranges);
}

c10::DataPtr ForwardingAllocator::allocateWithAddress(size_t size, void* addr) {
  bump(counters_.allocate);
  return inner_->allocateWithAddress(size, addr);
}

// Reports the wrapped backend's name: callers branch on "native" vs
// "cudaMallocAsync" to pick backend-specific behavior, and a forwarding
// wrapper behaves exactly like the backend it wraps.
std::string ForwardingAllocator::name() {
  return inner_->name();
}

namespace {
std::mutex& installMutex() {
  static std::mutex m;
  return m;
}

std::atomic<ForwardingAllocator*>& installedSlot() {
  static std::atomic<ForwardingAllocator*> slot{nullptr};
  return slot;
}
} // namespace

InstallResult installForwardingAllocator(bool allow_after_init) {
  std::lock_guard<std::mutex> lock(installMutex());
  auto* current = cca::allocator.load();
  if (current != nullptr && current == installedSlot().load()) {
    return InstallResult::kAlreadyInstalled;
  }
  TORCH_CHECK(current != nullptr, "No CUDA allocator to wrap");
  if (current->name() != "native") {
    return InstallResult::kRefusedBackend;
  }
  const bool initialized = current->initialized();
  if (initialized && !allow_after_init) {
    return InstallResult::kRefusedInitialized;
  }
  // Never freed: allocations made through it may outlive any owner. Torch's
  // lazy CUDA init reaches the inner allocator's init() through it, so
  // installing doesn't touch CUDA.
  auto* wrapper = new ForwardingAllocator(current);
  installedSlot().store(wrapper);
  cca::allocator.store(wrapper);
  // Before initialization, also replace the c10 registry entry, so
  // c10::GetAllocator(kCUDA) and c10::getDeviceAllocator(kCUDA) callers reach
  // the wrapper too. Priority 1 is the native allocator's (set by the CCA's
  // static initializer) and the one changeCurrentAllocator writes, so a later
  // pre-init swap replaces both entry points. After initialization, other
  // threads may read the registry, which SetAllocator writes without
  // synchronization; those callers keep the wrapped allocator, so their
  // allocations are not planned.
  if (!initialized) {
    c10::SetAllocator(c10::DeviceType::CUDA, wrapper, /*priority=*/1);
  }
  return InstallResult::kInstalled;
}

ForwardingAllocator* installedForwardingAllocator() {
  return installedSlot().load();
}

InstallResult installFromEnv() {
  const char* backend = std::getenv(kBackendEnv);
  if (backend == nullptr || std::string_view(backend) != "planned") {
    return InstallResult::kNotRequested;
  }
  return installForwardingAllocator(/*allow_after_init=*/true);
}

} // namespace torchrec::memory_plan

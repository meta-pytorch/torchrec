/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include "torchrec/experimental/memory_plan/csrc/forwarding_allocator.h"

#include <c10/core/Allocator.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>

#include <chrono>
#include <mutex>

namespace torchrec::memory_plan {

namespace {
constexpr auto kRelaxed = std::memory_order_relaxed;

void bump(std::atomic<int64_t>& counter) {
  counter.fetch_add(1, kRelaxed);
}
} // namespace

c10::DataPtr ForwardingAllocator::allocate(size_t n) {
  bump(counters_.allocate);
  return inner_->allocate(n);
}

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

c10::CachingDeviceAllocator::DeviceStats ForwardingAllocator::getDeviceStats(
    c10::DeviceIndex device) {
  return inner_->getDeviceStats(device);
}

void ForwardingAllocator::resetAccumulatedStats(c10::DeviceIndex device) {
  inner_->resetAccumulatedStats(device);
}

void ForwardingAllocator::resetPeakStats(c10::DeviceIndex device) {
  inner_->resetPeakStats(device);
}

std::pair<size_t, size_t> ForwardingAllocator::getMemoryInfo(
    c10::DeviceIndex device) {
  return inner_->getMemoryInfo(device);
}

void* ForwardingAllocator::raw_alloc(size_t nbytes) {
  bump(counters_.raw_alloc);
  return inner_->raw_alloc(nbytes);
}

void* ForwardingAllocator::raw_alloc_with_stream(
    size_t nbytes,
    cudaStream_t stream) {
  bump(counters_.raw_alloc);
  return inner_->raw_alloc_with_stream(nbytes, stream);
}

void ForwardingAllocator::raw_delete(void* ptr) {
  bump(counters_.raw_delete);
  inner_->raw_delete(ptr);
}

void ForwardingAllocator::init(int device_count) {
  inner_->init(device_count);
}

double ForwardingAllocator::getMemoryFraction(c10::DeviceIndex device) {
  return inner_->getMemoryFraction(device);
}

void ForwardingAllocator::setMemoryFraction(
    double fraction,
    c10::DeviceIndex device) {
  inner_->setMemoryFraction(fraction, device);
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
  return inner_->getBaseAllocation(ptr, size);
}

void ForwardingAllocator::recordStream(
    const c10::DataPtr& ptr,
    c10::cuda::CUDAStream stream) {
  bump(counters_.record_stream);
  inner_->recordStream(ptr, stream);
}

cca::SnapshotInfo ForwardingAllocator::snapshot(
    c10::MempoolId_t mempool_id,
    bool include_traces) {
  return inner_->snapshot(mempool_id, include_traces);
}

void ForwardingAllocator::beginAllocateToPool(
    c10::DeviceIndex device,
    c10::MempoolId_t mempool_id,
    std::function<bool(cudaStream_t)> filter) {
  bump(counters_.begin_allocate_to_pool);
  inner_->beginAllocateToPool(device, mempool_id, std::move(filter));
}

void ForwardingAllocator::beginAllocateToPoolNoGrow(
    c10::DeviceIndex device,
    c10::MempoolId_t mempool_id,
    std::function<bool(cudaStream_t)> filter) {
  bump(counters_.begin_allocate_to_pool);
  inner_->beginAllocateToPoolNoGrow(device, mempool_id, std::move(filter));
}

void ForwardingAllocator::endAllocateToPool(
    c10::DeviceIndex device,
    c10::MempoolId_t mempool_id) {
  inner_->endAllocateToPool(device, mempool_id);
}

void ForwardingAllocator::markCaptureBegin(c10::DeviceIndex device) {
  inner_->markCaptureBegin(device);
}

void ForwardingAllocator::markCaptureEnd(c10::DeviceIndex device) {
  inner_->markCaptureEnd(device);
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

namespace {
int64_t installOp(bool allow_after_init) {
  return static_cast<int64_t>(installForwardingAllocator(allow_after_init));
}

bool isInstalledOp() {
  auto* wrapper = installedForwardingAllocator();
  return wrapper != nullptr && cca::allocator.load() == wrapper;
}

bool registryIsWrapperOp() {
  auto* wrapper = installedForwardingAllocator();
  return wrapper != nullptr &&
      c10::GetAllocator(c10::DeviceType::CUDA) == wrapper;
}

std::vector<int64_t> countersOp() {
  auto* wrapper = installedForwardingAllocator();
  if (wrapper == nullptr) {
    return {};
  }
  const auto& c = wrapper->counters();
  return {
      c.allocate.load(kRelaxed),
      c.raw_alloc.load(kRelaxed),
      c.raw_delete.load(kRelaxed),
      c.record_stream.load(kRelaxed),
      c.empty_cache.load(kRelaxed),
      c.begin_allocate_to_pool.load(kRelaxed),
  };
}
} // namespace

namespace {
// Mean nanoseconds per alloc+free through the current CUDA allocator, on the
// current stream, so native and wrapped runs measure the same call path.
double benchAllocFreeOp(int64_t nbytes, int64_t iters, bool use_data_ptr) {
  TORCH_CHECK(
      nbytes > 0 && iters > 0,
      "bench_alloc_free needs positive nbytes and iters, got ",
      nbytes,
      " and ",
      iters);
  auto* alloc = cca::get();
  const auto size = static_cast<size_t>(nbytes);
  const auto stream = c10::cuda::getCurrentCUDAStream();
  // Warm the cache so the loop measures cached reuse, not first-time mapping.
  alloc->raw_delete(alloc->raw_alloc_with_stream(size, stream));
  const auto start = std::chrono::steady_clock::now();
  for (int64_t i = 0; i < iters; ++i) {
    if (use_data_ptr) {
      auto ptr = alloc->allocate(size);
    } else {
      alloc->raw_delete(alloc->raw_alloc_with_stream(size, stream));
    }
  }
  const auto elapsed = std::chrono::steady_clock::now() - start;
  return static_cast<double>(
             std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed)
                 .count()) /
      static_cast<double>(iters);
}
} // namespace

TORCH_LIBRARY(torchrec_memory_plan_fwd, m) {
  m.def("install(bool allow_after_init=False) -> int", &installOp);
  m.def("is_installed() -> bool", &isInstalledOp);
  m.def("registry_is_wrapper() -> bool", &registryIsWrapperOp);
  m.def("counters() -> int[]", &countersOp);
  m.def(
      "bench_alloc_free(int nbytes, int iters, bool use_data_ptr) -> float",
      &benchAllocFreeOp);
}

} // namespace torchrec::memory_plan

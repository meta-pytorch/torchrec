/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Python bindings (torch.ops.torchrec_memory_plan_fwd) of the forwarding
// allocator and its planned arena. Kept out of the allocator core, which
// depends on c10 only.

#include "torchrec/experimental/memory_plan/csrc/forwarding_allocator.h"
#include "torchrec/experimental/memory_plan/csrc/virtual_arena.h"

#include <ATen/Context.h>
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/util/Exception.h>
#include <torch/library.h>

#include <chrono>

namespace torchrec::memory_plan {

namespace {
constexpr auto kRelaxed = std::memory_order_relaxed;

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
  // The allocator is initialized by torch's lazy CUDA init, which installing
  // the forwarding allocator doesn't trigger.
  at::globalContext().lazyInitDevice(c10::DeviceType::CUDA);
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

namespace {
// Maps [0, bytes) of a fresh virtual arena on the current device, then unmaps
// it: {reserved, bytes mapped, 64 MiB handles mapped, 64 MiB handles left}.
std::vector<int64_t> testVirtualArenaOp(int64_t bytes) {
  TORCH_CHECK(
      bytes > 0, "test_virtual_arena needs positive bytes, got ", bytes);
  at::globalContext().lazyInitDevice(c10::DeviceType::CUDA);
  const int device = c10::cuda::current_device();
  c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
  VirtualArena vmm;
  if (!vmm.reserve(device, static_cast<size_t>(bytes))) {
    return {0, 0, 0, 0};
  }
  const size_t mapped = vmm.map(0, static_cast<size_t>(bytes));
  const size_t large = vmm.largeHandles();
  vmm.unmapRange(0, mapped);
  const size_t left = vmm.largeHandles();
  vmm.release();
  return {
      1,
      static_cast<int64_t>(mapped),
      static_cast<int64_t>(large),
      static_cast<int64_t>(left)};
}
} // namespace

namespace {
ForwardingAllocator& requireInstalled() {
  auto* wrapper = installedForwardingAllocator();
  TORCH_CHECK(
      wrapper != nullptr,
      "torchrec memory plan: install the forwarding allocator first");
  return *wrapper;
}

void planLoadOp(
    c10::IntArrayRef sizes,
    c10::IntArrayRef slots,
    c10::IntArrayRef offsets,
    c10::IntArrayRef lives,
    int64_t arena_bytes,
    int64_t min_size,
    double tolerance,
    bool aligned,
    bool oob_fit,
    bool verify_only,
    bool log) {
  const PlanSpec spec{
      sizes.vec(),
      slots.vec(),
      offsets.vec(),
      lives.vec(),
      arena_bytes,
      min_size,
      tolerance};
  auto& wrapper = requireInstalled();
  wrapper.planner().enableLog(log);
  wrapper.loadPlan(spec, aligned, oob_fit, verify_only);
}

std::vector<int64_t> planStatsOp() {
  auto& wrapper = requireInstalled();
  auto stats = wrapper.planner().stats();
  stats.push_back(static_cast<int64_t>(wrapper.planner().releaseCalls()));
  return stats;
}
} // namespace

TORCH_LIBRARY(torchrec_memory_plan_fwd, m) {
  m.def(
      "plan_load(int[] sizes, int[] slots, int[] offsets, int[] lives, "
      "int arena_bytes, int min_size, float tolerance, bool aligned=True, "
      "bool oob_fit=False, bool verify_only=False, bool log=False) -> ()",
      &planLoadOp);
  m.def("plan_disable() -> ()", [] { requireInstalled().planner().disable(); });
  m.def(
      "plan_boundary() -> ()", [] { requireInstalled().planner().boundary(); });
  // Counters (see PlannedArena::stats), then release_calls.
  m.def("plan_stats() -> int[]", &planStatsOp);
  m.def("plan_min_size() -> int", [] {
    return static_cast<int64_t>(requireInstalled().planner().minSize());
  });
  m.def("plan_log_dump(str path) -> int", [](const std::string& path) {
    return static_cast<int64_t>(requireInstalled().planner().dumpLog(path));
  });
  m.def("plan_large_handles() -> int", [] {
    return static_cast<int64_t>(requireInstalled().planner().largeHandles());
  });
  m.def("test_virtual_arena(int bytes) -> int[]", &testVirtualArenaOp);
  m.def("test_reject_large_access(int mode) -> ()", [](int64_t mode) {
    setTestRejectLargeAccess(static_cast<int>(mode));
  });
  m.def("plan_release_idle() -> int", [] {
    return static_cast<int64_t>(requireInstalled().planner().releaseIdle());
  });
  m.def("install(bool allow_after_init=False) -> int", &installOp);
  m.def("install_from_env() -> int", [] {
    return static_cast<int64_t>(installFromEnv());
  });
  m.def("is_installed() -> bool", &isInstalledOp);
  m.def("registry_is_wrapper() -> bool", &registryIsWrapperOp);
  m.def("counters() -> int[]", &countersOp);
  m.def(
      "bench_alloc_free(int nbytes, int iters, bool use_data_ptr) -> float",
      &benchAllocFreeOp);
}

} // namespace torchrec::memory_plan

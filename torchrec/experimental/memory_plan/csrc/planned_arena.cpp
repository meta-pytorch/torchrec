/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

// The arena behind the forwarding allocator: matches requests to a memory
// plan's positions and places them at the plan's offsets (plan_size_matches ..
// plan_try_alloc). The arena is a reserved virtual range mapped on use in
// 512 MiB pieces, with 64 MiB handles where whole (see VirtualArena).
//
// Because the forwarding allocator sees record_stream calls, a planned block
// freed while another stream still uses it stays occupied until that stream's
// work completes, as the caching allocator defers such frees. Lending free
// arena space to unplanned requests is not implemented (it needs the caching
// allocator's internals). Plans cover default-stream requests only.

#include "torchrec/experimental/memory_plan/csrc/planned_arena.h"
#include "torchrec/experimental/memory_plan/csrc/virtual_arena.h"

#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/util/Exception.h>
#include <c10/util/Logging.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <utility>

namespace torchrec::memory_plan {
namespace {

struct MemoryPlan {
  int device{-1}; // the current device when it was loaded
  size_t arena_bytes{0};
  size_t min_size{std::numeric_limits<size_t>::max()};
  double tolerance{0.0};
  std::vector<size_t> sizes;
  std::vector<size_t> slots;
  std::vector<int64_t> offsets;
  std::vector<size_t> lives;
  bool aligned{false};
  bool oob_fit{false};
  bool verify_only{false};
};

constexpr size_t kPlanSync = 8;
constexpr size_t kPlanResyncHistory = 4;
constexpr size_t kPlanResyncWindow = 128;
constexpr size_t kPlanRelockMisses = 16;
constexpr size_t kPlanArenaChunk = 512ul << 20;
constexpr int64_t kPlanAlign = 512;
constexpr size_t kGranularity = 2ul << 20;

struct Counters {
  uint64_t hits{0};
  uint64_t hit_bytes{0};
  uint64_t unplanned{0};
  uint64_t misses{0};
  uint64_t overlaps{0};
  uint64_t locks{0};
  uint64_t resyncs{0};
  uint64_t arena_bytes{0};
  uint64_t refits{0};
  uint64_t stream_waits{0};
  uint64_t lends{0};
  uint64_t arena_mapped{0};
  uint64_t orphan_mapped{0};
  uint64_t requests{0};
  uint64_t live_bytes{0};
  uint64_t deferred_frees{0};
};

struct Rec {
  cudaStream_t stream;
  size_t size;
  size_t plan_offset;
  size_t plan_pos;
  bool plan_borrowed{false};
  // Other streams recorded on this block (record_stream), with their devices.
  std::vector<c10::cuda::CUDAStream> used_on{};
};

// A freed block whose range stays occupied until the streams that used it
// finish (events recorded at free, or later if a capture was underway).
struct Pending {
  Rec* rec;
  std::vector<cudaEvent_t> events;
};

struct PlanCursor {
  bool locked{false};
  size_t cursor{0};
  std::array<size_t, kPlanSync> history{};
  uint64_t count{0};
  size_t miss_streak{0};
  uint64_t epoch{0};
  int idx{-1};
};

// Indices into the plan_* vectors are bounded by construction: they are sized
// from the plan, and make_plan rejects positions outside the arena. Null Rec*
// and void* returns mean "decline to the caching allocator" (folly's
// FOLLY_NULLABLE is not available in open source).
// NOLINTBEGIN(facebook-hte-MemberUncheckedArrayBounds,facebook-hte-NullableReturn)

class Arena {
 public:
  Counters counters;
  uint64_t epoch{0};
  // Whether a CUDA graph capture is underway on any device.
  std::function<bool()> capture_active;
  // Decision log: (request index, size, stream index or -1, position or -1,
  // or -2 for an out-of-plan placement, offset or -1). Only when enabled.
  bool log_enabled{false};
  std::vector<std::array<int64_t, 5>> log;

  // A turned-off plan stays off until the new one is picked up.
  void load(std::shared_ptr<const MemoryPlan> plan) {
    pending_ = std::move(plan);
  }

  // A turned-off plan places nothing more. Its arena stays mapped until the
  // next plan is picked up, once the old plan's tensors are gone.
  void disable() {
    plan_disabled_ = true;
    pending_.reset();
  }

  // Smallest request the active or pending plan takes: the active plan keeps
  // matching until the pending one is picked up.
  size_t min_size() const {
    size_t size =
        pending_ ? pending_->min_size : std::numeric_limits<size_t>::max();
    if (plan_ && !plan_disabled_) {
      size = std::min(size, plan_->min_size);
    }
    return size;
  }

  int device() const {
    return device_;
  }

  void* alloc(size_t size, int device, cudaStream_t stream) {
    ++counters.requests;
    retire_finished();
    // Picks up a newly loaded plan, on its device, once the previous plan's
    // tensors are gone.
    if (pending_ && device == pending_->device && recs_.empty() &&
        deferred_.empty() && !capturing_now()) {
      release_arena();
      // Still mapped if the sync before unmapping failed: the new plan waits.
      if (plan_has_arena()) {
        return nullptr;
      }
      plan_ = std::move(pending_);
      pending_.reset();
      plan_disabled_ = false;
      device_ = plan_->device;
      plan_cursors_.clear();
      plan_requests_ = 0;
      if (!plan_pickup()) {
        return nullptr;
      }
    }
    if (!plan_ || plan_disabled_ || device != device_) {
      return nullptr;
    }
    size = std::max<size_t>(512, (size + 511) / 512 * 512);
    Rec* rec = plan_try_alloc(size, stream);
    if (!rec) {
      return nullptr;
    }
    void* ptr = arena_base_ + rec->plan_offset;
    recs_[ptr] = rec;
    counters.live_bytes += rec->size;
    return ptr;
  }

  bool free(void* ptr) {
    auto it = recs_.find(ptr);
    if (it == recs_.end()) {
      return false;
    }
    Rec* block = it->second;
    recs_.erase(it);
    counters.live_bytes -= block->size;
    if (!block->used_on.empty()) {
      defer(block);
      return true;
    }
    retire(block);
    return true;
  }

  bool record_stream(void* ptr, c10::cuda::CUDAStream stream) {
    auto it = recs_.find(ptr);
    if (it == recs_.end()) {
      return false;
    }
    Rec* block = it->second;
    const bool allocating = stream.stream() == block->stream &&
        stream.device_index() == static_cast<c10::DeviceIndex>(device_);
    if (!allocating &&
        std::find(block->used_on.begin(), block->used_on.end(), stream) ==
            block->used_on.end()) {
      block->used_on.push_back(stream);
    }
    return true;
  }

  bool size_of(const void* ptr, size_t* size) const {
    auto it = recs_.find(const_cast<void*>(ptr));
    if (it == recs_.end()) {
      return false;
    }
    *size = it->second->size;
    return true;
  }

  size_t large_handles() const {
    return plan_has_arena() ? vmm_.largeHandles() : 0;
  }

  size_t live_bytes() const {
    return counters.live_bytes;
  }

  void note(size_t size, int idx, int64_t pos, int64_t off) {
    if (log_enabled) {
      log.push_back(
          {static_cast<int64_t>(plan_requests_),
           static_cast<int64_t>(size),
           idx,
           pos,
           off});
    }
  }

 private:
  std::shared_ptr<const MemoryPlan> plan_;
  std::shared_ptr<const MemoryPlan> pending_;
  int device_{-1};
  char* arena_base_{nullptr};
  VirtualArena vmm_;
  std::vector<size_t> plan_arena_mapped_; // bytes mapped per piece
  bool plan_arena_map_failed_{false};
  bool plan_disabled_{false};
  std::unordered_map<cudaStream_t, PlanCursor> plan_cursors_;
  std::vector<std::vector<size_t>> plan_stream_pos_;
  std::vector<size_t> plan_rank_;
  std::vector<bool> plan_stream_bound_;
  uint64_t plan_requests_{0};
  std::map<std::pair<size_t, const Rec*>, size_t> plan_live_;
  std::unordered_map<void*, Rec*> recs_;
  std::vector<Pending> deferred_;

  void retire(Rec* block) {
    const size_t lo = block->plan_offset;
    plan_live_.erase({lo, block});
    delete block;
  }

  // Deferred frees run in tensor deleters, which must not throw: a failed
  // event call keeps the block pending (leaked if it keeps failing).
  static bool eventOk(cudaError_t err, const char* call) {
    if (err == cudaSuccess) {
      return true;
    }
    (void)cudaGetLastError();
    C10_LOG_FIRST_N(WARNING, 10)
        << "planned arena: " << call << " failed (" << cudaGetErrorString(err)
        << "); keeping the freed block pending";
    return false;
  }

  // A stream whose capture status is unknown counts as capturing.
  static bool capturing(cudaStream_t stream) {
    cudaStreamCaptureStatus status{cudaStreamCaptureStatusNone};
    return !eventOk(
               cudaStreamIsCapturing(stream, &status),
               "cudaStreamIsCapturing") ||
        status != cudaStreamCaptureStatusNone;
  }

  // Records an event on each stream that used the block, on that stream's
  // device; without them (some stream is capturing, or an event call failed)
  // the events are recorded on a later retire pass.
  static bool record_events(Pending& p) {
    for (const auto& s : p.rec->used_on) {
      if (capturing(s.stream())) {
        return false;
      }
    }
    for (const auto& s : p.rec->used_on) {
      c10::cuda::CUDAGuard guard(s.device_index());
      cudaEvent_t e{};
      if (!eventOk(
              cudaEventCreateWithFlags(&e, cudaEventDisableTiming),
              "cudaEventCreateWithFlags")) {
        destroy_events(p);
        return false;
      }
      p.events.push_back(e);
      if (!eventOk(cudaEventRecord(e, s.stream()), "cudaEventRecord")) {
        destroy_events(p);
        return false;
      }
    }
    return true;
  }

  static void destroy_events(Pending& p) {
    for (cudaEvent_t e : p.events) {
      (void)eventOk(cudaEventDestroy(e), "cudaEventDestroy");
    }
    p.events.clear();
  }

  void defer(Rec* block) {
    ++counters.deferred_frees;
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device_));
    Pending p{block, {}};
    record_events(p);
    deferred_.push_back(std::move(p));
  }

  static bool events_done(Pending& p) {
    if (p.events.empty() && !record_events(p)) {
      return false;
    }
    for (cudaEvent_t e : p.events) {
      const cudaError_t err = cudaEventQuery(e);
      if (err == cudaErrorNotReady) {
        (void)cudaGetLastError();
        return false;
      }
      if (!eventOk(err, "cudaEventQuery")) {
        return false;
      }
    }
    destroy_events(p);
    return true;
  }

  // Event queries are illegal while a capture is underway: deferred frees are
  // done by the next call after it.
  void retire_finished() {
    if (deferred_.empty() || capturing_now()) {
      return;
    }
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device_));
    auto keep =
        std::remove_if(deferred_.begin(), deferred_.end(), [&](auto& p) {
          if (!events_done(p)) {
            return false;
          }
          retire(p.rec);
          return true;
        });
    deferred_.erase(keep, deferred_.end());
  }

  bool plan_has_arena() const {
    return arena_base_ != nullptr;
  }

  // A freed planned block is free here once every stream that recorded it is
  // done, but a stream that used it without record_stream may still be reading
  // it: FSDP2 frees its reduce-scatter outputs that way, relying on freed
  // blocks staying mapped. cudaFree waits for the whole device, so unmapping
  // does too (as the caching allocator does before unmapping expandable
  // segments). Never called during a capture on any device (nothing is
  // unmapped then): a device sync is prohibited while any thread captures in
  // global mode, on any device, and invalidates captures of every mode on the
  // arena's device.
  bool sync_before_unmap() const {
    const cudaError_t err = cudaDeviceSynchronize();
    if (err == cudaSuccess) {
      return true;
    }
    (void)cudaGetLastError();
    LOG(WARNING) << "planned arena: device sync failed on device " << device_
                 << " (" << cudaGetErrorString(err) << "); keeping it mapped";
    return false;
  }

  bool capturing_now() const {
    return capture_active && capture_active();
  }

  // Runs when a new plan is picked up, outside any capture.
  void release_arena() {
    if (!plan_has_arena()) {
      return;
    }
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device_));
    if (counters.arena_mapped != 0 && !sync_before_unmap()) {
      return;
    }
    vmm_.release();
    arena_base_ = nullptr;
    plan_arena_mapped_.clear();
    counters.arena_mapped = 0;
    counters.arena_bytes = 0;
  }

  // plan_activate + plan_activate_lazy: reserve the arena's virtual range;
  // pieces are mapped as planned tensors reach them.
  bool plan_activate() {
    if (plan_has_arena()) {
      return true;
    }
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device_));
    if (!vmm_.reserve(device_, plan_->arena_bytes)) {
      LOG(WARNING)
          << "planned arena: arena address reservation failed, disabling plan";
      plan_disabled_ = true;
      return false;
    }
    arena_base_ = vmm_.base();
    plan_arena_mapped_.assign(
        (plan_->arena_bytes + kPlanArenaChunk - 1) / kPlanArenaChunk, 0);
    counters.arena_bytes = plan_->arena_bytes;
    LOG(WARNING) << "planned arena: activated plan on device " << device_
                 << ", arena " << plan_->arena_bytes
                 << " bytes (mapped on use), positions " << plan_->sizes.size();
    return true;
  }

  bool map_piece(size_t c) {
    const size_t extent =
        std::min(kPlanArenaChunk, plan_->arena_bytes - c * kPlanArenaChunk);
    const size_t bytes = vmm_.mapExtent(
        c * kPlanArenaChunk,
        (extent + kGranularity - 1) / kGranularity * kGranularity);
    const size_t mapped = vmm_.map(c * kPlanArenaChunk, bytes);
    if (mapped == 0) {
      return false;
    }
    plan_arena_mapped_[c] = mapped;
    counters.arena_mapped += mapped;
    return true;
  }

  bool plan_arena_map(size_t lo, size_t hi) {
    c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device_));
    for (size_t c = lo / kPlanArenaChunk; c * kPlanArenaChunk < hi; ++c) {
      if (plan_arena_mapped_[c]) {
        continue;
      }
      if (!map_piece(c)) {
        if (!plan_arena_map_failed_) {
          plan_arena_map_failed_ = true;
          LOG(WARNING) << "planned arena: out of memory mapping an arena piece;"
                          " such requests use the default pool";
        }
        return false;
      }
    }
    return true;
  }

  // ---- Plan matching and placement ----

  bool plan_size_matches(size_t pos, size_t size) const {
    const double expected = static_cast<double>(plan_->sizes[pos]);
    return std::abs(static_cast<double>(size) - expected) <=
        plan_->tolerance * expected;
  }

  bool plan_fits(size_t pos, size_t size) const {
    return plan_->offsets[pos] >= 0 && size <= plan_->slots[pos] &&
        plan_size_matches(pos, size);
  }

  bool plan_accepts(size_t pos, size_t size) const {
    return plan_->offsets[pos] < 0 ? plan_size_matches(pos, size)
                                   : plan_fits(pos, size);
  }

  std::optional<size_t> plan_position(size_t pos, int64_t delta) const {
    const auto& list = plan_stream_pos_[0];
    const auto n = static_cast<int64_t>(list.size());
    const int64_t q = static_cast<int64_t>(plan_rank_[pos]) + delta;
    if (q < 0 || q >= n) {
      return std::nullopt;
    }
    return list[static_cast<size_t>(q)];
  }

  bool plan_history_matches(const PlanCursor& c, size_t pos, size_t depth)
      const {
    if (c.count <= depth) {
      return false;
    }
    for (size_t k = 1; k <= depth; ++k) {
      const auto q = plan_position(pos, -static_cast<int64_t>(k));
      const size_t h = c.history[(c.count - 1 - k) % kPlanSync];
      if (!q || !plan_size_matches(*q, h)) {
        return false;
      }
    }
    return true;
  }

  bool plan_pickup() {
    const size_t n = plan_->sizes.size();
    if (n == 0) {
      plan_disabled_ = true;
      return false;
    }
    plan_stream_pos_.assign(1, {});
    plan_rank_.assign(n, 0);
    for (size_t q = 0; q < n; ++q) {
      plan_rank_[q] = q;
      plan_stream_pos_[0].push_back(q);
    }
    plan_stream_bound_.assign(plan_stream_pos_.size(), false);
    if (plan_->aligned && !plan_stream_pos_[0].empty()) {
      PlanCursor& c = plan_cursors_[nullptr];
      c = PlanCursor();
      c.locked = true;
      c.idx = 0;
      c.epoch = epoch;
      plan_stream_bound_[0] = true;
      ++counters.locks;
      return plan_->verify_only || plan_activate();
    }
    return true;
  }

  std::optional<size_t> plan_match(const PlanCursor& c, size_t size) const {
    if (!c.locked) {
      for (size_t idx = 0; idx < plan_stream_pos_.size(); ++idx) {
        if ((c.idx >= 0 ? static_cast<int>(idx) != c.idx
                        : plan_stream_bound_[idx]) ||
            plan_stream_pos_[idx].empty()) {
          continue;
        }
        const auto& list = plan_stream_pos_[idx];
        const size_t depth = std::min(kPlanSync - 1, list.size() - 1);
        for (const size_t q : list) {
          if (plan_fits(q, size) && plan_history_matches(c, q, depth)) {
            return q;
          }
        }
      }
      return std::nullopt;
    }
    const auto& list = plan_stream_pos_[c.idx];
    if (c.cursor < list.size() && plan_accepts(list[c.cursor], size)) {
      return list[c.cursor];
    }
    if (list.empty()) {
      return std::nullopt;
    }
    const size_t at = list[std::min(c.cursor, list.size() - 1)];
    for (int64_t d = 1; d <= static_cast<int64_t>(kPlanResyncWindow); ++d) {
      for (const int64_t delta : {d, -d}) {
        const auto q =
            plan_position(at, c.cursor < list.size() ? delta : delta + 1);
        if (q && plan_accepts(*q, size) &&
            plan_history_matches(c, *q, kPlanResyncHistory)) {
          return q;
        }
      }
    }
    return std::nullopt;
  }

  // Without pending ranges (no release delays here), the live ranges.
  std::vector<std::pair<size_t, size_t>> plan_taken() const {
    std::vector<std::pair<size_t, size_t>> taken;
    taken.reserve(plan_live_.size());
    for (const auto& [key, hi] : plan_live_) {
      taken.emplace_back(key.first, hi);
    }
    std::sort(taken.begin(), taken.end());
    return taken;
  }

  bool plan_range_free(size_t lo, size_t hi) const {
    auto it = plan_live_.lower_bound({lo, nullptr});
    if (it != plan_live_.end() && it->first.first < hi) {
      return false;
    }
    if (it != plan_live_.begin() && std::prev(it)->second > lo) {
      return false;
    }
    return true;
  }

  std::optional<size_t> plan_future_fit(size_t pos, size_t size) const {
    const size_t n = plan_->sizes.size();
    auto taken = plan_taken();
    for (size_t k = 1; k <= plan_->lives[pos] && k < n; ++k) {
      const size_t q = (pos + k) % n;
      if (plan_->offsets[q] >= 0) {
        const auto off = static_cast<size_t>(plan_->offsets[q]);
        taken.emplace_back(off, off + plan_->slots[q]);
      }
    }
    std::sort(taken.begin(), taken.end());
    size_t at = 0;
    for (const auto& [lo, hi] : taken) {
      if (lo >= at + size) {
        break;
      }
      at = std::max(at, hi);
    }
    if (at + size > plan_->arena_bytes) {
      return std::nullopt;
    }
    return at;
  }

  Rec* plan_oob_place(size_t pos, size_t size, cudaStream_t stream) {
    if (size > plan_->arena_bytes) {
      return nullptr;
    }
    const auto fit = plan_future_fit(pos, size);
    if (!fit || !plan_arena_map(*fit, *fit + size)) {
      return nullptr;
    }
    const size_t lo = *fit;
    const size_t hi = lo + size;
    Rec* block =
        new Rec{stream, size, lo, std::numeric_limits<size_t>::max(), true};
    plan_live_[{lo, block}] = hi;
    ++counters.lends;
    return block;
  }

  Rec* plan_place(size_t pos, size_t size, cudaStream_t stream) {
    size_t lo = static_cast<size_t>(plan_->offsets[pos]);
    size_t hi = lo + plan_->slots[pos];
    if (!plan_range_free(lo, hi)) {
      const auto fit = plan_future_fit(pos, size);
      if (!fit) {
        ++counters.overlaps;
        return nullptr;
      }
      lo = *fit;
      hi = lo + size;
      ++counters.refits;
    }
    if (!plan_arena_map(lo, hi)) {
      ++counters.overlaps;
      return nullptr;
    }
    Rec* block = new Rec{stream, size, lo, pos, false};
    plan_live_[{lo, block}] = hi;
    ++counters.hits;
    counters.hit_bytes += size;
    return block;
  }

  Rec* plan_try_alloc(size_t size, cudaStream_t stream) {
    if (!plan_ || plan_disabled_) {
      return nullptr;
    }
    if (stream != nullptr || size < plan_->min_size) {
      return nullptr;
    }
    PlanCursor& c = plan_cursors_[stream];
    if (epoch != c.epoch) {
      c.epoch = epoch;
      c.cursor = 0;
    }
    c.history[c.count % kPlanSync] = size;
    ++c.count;
    ++plan_requests_;
    auto pos = plan_match(c, size);
    if (!pos && plan_->oob_fit && !plan_->verify_only && c.locked &&
        c.idx >= 0) {
      const auto& list = plan_stream_pos_[c.idx];
      if (!list.empty()) {
        const size_t p = list[std::min(c.cursor, list.size() - 1)];
        if (plan_->offsets[p] >= 0) {
          if (Rec* b = plan_oob_place(p, size, stream)) {
            ++counters.misses;
            if (++c.miss_streak >= kPlanRelockMisses) {
              c.locked = false;
              c.miss_streak = 0;
            }
            note(size, c.idx, -2, static_cast<int64_t>(b->plan_offset));
            return b;
          }
        }
      }
    }
    if (!pos) {
      ++counters.misses;
      if (c.locked && ++c.miss_streak >= kPlanRelockMisses) {
        c.locked = false;
        c.miss_streak = 0;
      }
      note(size, c.idx, -1, -1);
      return nullptr;
    }
    c.miss_streak = 0;
    const auto& list = plan_stream_pos_[0];
    if (!c.locked) {
      c.locked = true;
      if (c.idx < 0) {
        c.idx = 0;
        plan_stream_bound_[0] = true;
      }
      ++counters.locks;
      if (!plan_->verify_only && !plan_activate()) {
        return nullptr;
      }
    } else if (c.cursor >= list.size() || list[c.cursor] != *pos) {
      ++counters.resyncs;
    }
    c.cursor = plan_rank_[*pos] + 1;
    if (plan_->offsets[*pos] < 0) {
      ++counters.unplanned;
      note(size, 0, static_cast<int64_t>(*pos), -1);
      return nullptr;
    }
    if (plan_->verify_only) {
      ++counters.hits;
      return nullptr;
    }
    Rec* b = plan_place(*pos, size, stream);
    note(
        size,
        0,
        static_cast<int64_t>(*pos),
        b ? static_cast<int64_t>(b->plan_offset) : -1);
    return b;
  }
};
// NOLINTEND(facebook-hte-MemberUncheckedArrayBounds,facebook-hte-NullableReturn)

std::vector<size_t> non_negative(
    const std::vector<int64_t>& values,
    const char* name) {
  std::vector<size_t> out;
  out.reserve(values.size());
  for (size_t i = 0; i < values.size(); ++i) {
    TORCH_CHECK(
        values[i] >= 0,
        "planned arena: position ",
        i,
        " has a negative ",
        name,
        " (",
        values[i],
        ")");
    out.push_back(static_cast<size_t>(values[i]));
  }
  return out;
}

std::shared_ptr<MemoryPlan>
make_plan(const PlanSpec& spec, bool aligned, bool oob_fit, bool verify_only) {
  const size_t n = spec.sizes.size();
  TORCH_CHECK(
      spec.slots.size() == n && spec.offsets.size() == n &&
          spec.lives.size() == n,
      "planned arena: plan columns differ in length (",
      n,
      " sizes, ",
      spec.slots.size(),
      " slots, ",
      spec.offsets.size(),
      " offsets, ",
      spec.lives.size(),
      " lives)");
  TORCH_CHECK(
      spec.arena_bytes >= 0 && spec.min_size > 0,
      "planned arena: negative arena (",
      spec.arena_bytes,
      ") or non-positive min size (",
      spec.min_size,
      ")");
  TORCH_CHECK(
      std::isfinite(spec.tolerance) && spec.tolerance >= 0,
      "planned arena: bad size tolerance ",
      spec.tolerance);
  auto plan = std::make_shared<MemoryPlan>();
  plan->arena_bytes = static_cast<size_t>(spec.arena_bytes);
  plan->min_size = static_cast<size_t>(spec.min_size);
  plan->tolerance = spec.tolerance;
  plan->aligned = aligned;
  plan->oob_fit = oob_fit;
  plan->verify_only = verify_only;
  plan->sizes = non_negative(spec.sizes, "size");
  plan->slots = non_negative(spec.slots, "slot");
  plan->lives = non_negative(spec.lives, "life");
  plan->offsets = spec.offsets;
  for (size_t i = 0; i < n; ++i) {
    const int64_t offset = plan->offsets[i];
    // Tensors get the caching allocator's alignment, and refits place slots
    // end to end.
    TORCH_CHECK(
        offset < 0 ||
            (offset % kPlanAlign == 0 &&
             plan->slots[i] % static_cast<size_t>(kPlanAlign) == 0),
        "planned arena: position ",
        i,
        " is planned at an offset or with a slot that isn't a multiple of ",
        kPlanAlign,
        " bytes");
    TORCH_CHECK(
        offset < 0 ||
            (static_cast<size_t>(offset) <= plan->arena_bytes &&
             plan->slots[i] <= plan->arena_bytes - static_cast<size_t>(offset)),
        "planned arena: the plan places position ",
        i,
        " past the end of its arena");
  }
  return plan;
}

} // namespace

struct PlannedArena::Impl {
  // Recursive: the release callback may free planned tensors back into us.
  mutable std::recursive_mutex mutex;
  Arena arena;
};

PlannedArena::PlannedArena() : impl_{std::make_unique<Impl>()} {}
PlannedArena::~PlannedArena() = default;

#define ARENA_LOCKED                                         \
  std::lock_guard<std::recursive_mutex> guard(impl_->mutex); \
  auto& a = impl_->arena

void PlannedArena::load(
    const PlanSpec& spec,
    bool aligned,
    bool oob_fit,
    bool verify_only) {
  auto plan = make_plan(spec, aligned, oob_fit, verify_only);
  plan->device = c10::cuda::current_device();
  ARENA_LOCKED;
  a.load(std::move(plan));
}

void PlannedArena::disable() {
  ARENA_LOCKED;
  a.disable();
}

void PlannedArena::boundary() {
  ARENA_LOCKED;
  ++a.epoch;
}

size_t PlannedArena::minSize() const {
  ARENA_LOCKED;
  return a.min_size();
}

void* PlannedArena::alloc(size_t size, int device, cudaStream_t stream) {
  ARENA_LOCKED;
  return a.alloc(size, device, stream);
}

bool PlannedArena::free(void* ptr) {
  ARENA_LOCKED;
  return a.free(ptr);
}

bool PlannedArena::recordStream(void* ptr, c10::cuda::CUDAStream stream) {
  ARENA_LOCKED;
  return a.record_stream(ptr, stream);
}

bool PlannedArena::sizeOf(const void* ptr, size_t* size) const {
  ARENA_LOCKED;
  return a.size_of(ptr, size);
}

size_t PlannedArena::largeHandles() const {
  ARENA_LOCKED;
  return a.large_handles();
}

void PlannedArena::setCaptureActive(std::function<bool()> fn) {
  ARENA_LOCKED;
  a.capture_active = std::move(fn);
}

std::vector<int64_t> PlannedArena::stats() const {
  ARENA_LOCKED;
  constexpr size_t kCount = sizeof(Counters) / sizeof(uint64_t);
  const auto* c = reinterpret_cast<const uint64_t*>(&a.counters);
  return std::vector<int64_t>(c, c + kCount);
}

int PlannedArena::device() const {
  ARENA_LOCKED;
  return a.device();
}

size_t PlannedArena::liveBytes() const {
  ARENA_LOCKED;
  return a.live_bytes();
}

size_t PlannedArena::mappedBytes() const {
  ARENA_LOCKED;
  return a.counters.arena_mapped;
}

void PlannedArena::enableLog(bool enabled) {
  ARENA_LOCKED;
  a.log_enabled = enabled;
}

size_t PlannedArena::dumpLog(const std::string& path) const {
  ARENA_LOCKED;
  FILE* f = std::fopen(path.c_str(), "w");
  TORCH_CHECK(f != nullptr, "planned arena: cannot write ", path);
  for (const auto& r : a.log) {
    std::fprintf(
        f,
        "%lld %lld %lld %lld %lld\n",
        static_cast<long long>(r[0]),
        static_cast<long long>(r[1]),
        static_cast<long long>(r[2]),
        static_cast<long long>(r[3]),
        static_cast<long long>(r[4]));
  }
  std::fclose(f);
  return a.log.size();
}

#undef ARENA_LOCKED

} // namespace torchrec::memory_plan

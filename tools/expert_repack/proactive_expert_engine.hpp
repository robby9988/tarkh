#pragma once

// ============================================================================
// Tarkh Proactive Cross-Layer MoE Prefetch Engine + SmallTide Adaptive Skip
// Target: OnePlus Ace 5 Pro (Snapdragon 8 Elite / SM8750, 16 GB RAM, UFS 4.0)
//   - 6x Perf cores: Matrix / DeltaNet / MoE compute plane
//   - 2x 4.32 GHz Prime cores (dedicated 12 MB L2): Lookahead router control
//     plane & asynchronous UFS 4.0 pread() / io_uring prefetching
//
// Alignment with quanta_core/gguf.hpp & quanta_core/qwen4exp.hpp:
//   - Tensor names: blk.<l>.ffn_gate_inp.weight, blk.<l>.ffn_{gate,up,down}_exps.weight
//   - Q2_0: block_size=64, type_size=18 B  (2.25 bpw -> 864 KiB / 2048x512 expert)
//   - Q4_0: block_size=32, type_size=18 B  (4.50 bpw -> 1728 KiB / 2048x512 expert)
//   - Flash pread + POSIX_FADV_DONTNEED matching Tarkh PLE zero-RAM cache discipline
// ============================================================================

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__linux__) && !defined(__APPLE__)
#include <sched.h>
#endif

namespace tarkh::proactive {

// ----------------------------------------------------------------------------
// 1. Tarkh Quantization Layout Constants (aligned with quanta_core/gguf.hpp)
// ----------------------------------------------------------------------------
enum class QuantType : uint32_t {
    F32  = 0,
    Q4_0 = 2,
    Q8_0 = 8,
    Q6_K = 14,
    Q1_0 = 41,
    Q2_0 = 42,
};

inline constexpr size_t quant_block_size(QuantType qt) noexcept {
    switch (qt) {
        case QuantType::F32:  return 1;
        case QuantType::Q4_0: return 32;
        case QuantType::Q8_0: return 32;
        case QuantType::Q6_K: return 256;
        case QuantType::Q1_0: return 128;
        case QuantType::Q2_0: return 64;
    }
    return 32;
}

inline constexpr size_t quant_type_bytes(QuantType qt) noexcept {
    switch (qt) {
        case QuantType::F32:  return 4;
        case QuantType::Q4_0: return 18;
        case QuantType::Q8_0: return 34;
        case QuantType::Q6_K: return 210;
        case QuantType::Q1_0: return 18;
        case QuantType::Q2_0: return 18;
    }
    return 18;
}

// Single matrix slice bytes: [n_embd, n_ff_exp] or [n_ff_exp, n_embd]
inline constexpr size_t expert_slice_bytes(int n_embd, int n_ff_exp, QuantType qt) noexcept {
    const size_t elems = static_cast<size_t>(n_embd) * static_cast<size_t>(n_ff_exp);
    const size_t bs = quant_block_size(qt);
    const size_t n_blocks = (elems + bs - 1) / bs;
    return n_blocks * quant_type_bytes(qt);
}

// Full SwiGLU expert bytes = gate + up + down (3 slices)
inline constexpr size_t expert_total_bytes(int n_embd, int n_ff_exp, QuantType qt) noexcept {
    return 3 * expert_slice_bytes(n_embd, n_ff_exp, qt);
}

// ----------------------------------------------------------------------------
// 2. Identifiers, Disk Layout & Configuration
// ----------------------------------------------------------------------------
struct ExpertKey {
    uint16_t layer = 0;
    uint16_t expert_id = 0;

    bool operator==(const ExpertKey & o) const noexcept {
        return layer == o.layer && expert_id == o.expert_id;
    }
};

struct ExpertKeyHash {
    size_t operator()(const ExpertKey & k) const noexcept {
        return (static_cast<size_t>(k.layer) << 16) | static_cast<size_t>(k.expert_id);
    }
};

// Describes where a cold expert's 3 weight matrices live on UFS 4.0.
// Supports both repacked contiguous slabs (gate|up|down) and original split GGUF tensors.
struct ExpertDiskLocation {
    int fd = -1;
    uint64_t gate_offset = 0;
    uint64_t up_offset = 0;
    uint64_t down_offset = 0;
    size_t slice_bytes = 0;
    bool contiguous_slab = false;

    size_t total_bytes() const noexcept { return slice_bytes * 3; }
};

enum class EvictionPolicy {
    LRU,
    LFU_LRU, // Frequency-weighted LRU (SmallTide/Hot-Cold aware)
};

struct ProactiveEngineConfig {
    int n_layer = 40;
    int n_expert = 256;
    int n_expert_used = 8;
    int n_embd = 2048;
    int n_ff_exp = 512;
    QuantType cold_quant = QuantType::Q2_0;

    // --- Anti-Bandwidth-Pollution Iron Law ---
    // Strictly cap asynchronous prefetch to Top-2..Top-4 highest-confidence cold experts.
    // Never blindly prefetch all Top-8, which floods UFS 4.0 & LPDDR5X on false positives.
    int prefetch_topk = 3;
    float prefetch_conf_thresh = 0.08f;
    bool strict_bandwidth_guard = true;
    int max_guarded_prefetch_topk = 4;

    // --- Fixed-Cap Cold Expert RAM Cache ---
    size_t max_cold_cache_bytes = 256ULL * 1024 * 1024; // 256 MiB hard ceiling
    EvictionPolicy eviction_policy = EvictionPolicy::LFU_LRU;
    bool enable_fadvise_dontneed = true;

    // --- Independent Control-Plane Thread (SM8750 Prime Core) ---
    bool enable_async_prefetch = true;
    int control_plane_cpu_core = -1; // e.g., 6 or 7 on SM8750 Prime cluster; -1 = OS default
    size_t max_prefetch_queue_depth = 16;

    // --- SmallTide Adaptive Skip ---
    bool enable_adaptive_skip = true;
    float adaptive_skip_weight_thresh = 0.06f; // skip uncached cold expert if norm_w < thresh
    int min_active_experts = 4;                // quality floor: keep at least K_min experts
};

// ----------------------------------------------------------------------------
// 3. Block Reader Interface: POSIX pread + io_uring Hook + UFS 4.0 Simulator
// ----------------------------------------------------------------------------
struct IoReadResult {
    bool ok = false;
    size_t bytes_read = 0;
    double latency_ms = 0.0;
};

class IBlockReader {
public:
    virtual ~IBlockReader() = default;

    // Synchronous read of 1 expert (gate, up, down) into contiguous dst buffer [3 * slice_bytes].
    virtual IoReadResult read_expert(const ExpertDiskLocation & loc, uint8_t * dst) = 0;

    // Optional io_uring-style batched submission/completion hook.
    virtual bool supports_io_uring() const noexcept { return false; }
    virtual bool submit_uring_prefetch(const ExpertDiskLocation & /*loc*/, uint8_t * /*dst*/, uint64_t /*user_tag*/) {
        return false;
    }
    virtual size_t poll_uring_completions(const std::function<void(uint64_t, IoReadResult)> & /*cb*/) {
        return 0;
    }
};

// Real POSIX pread() reader with POSIX_FADV_DONTNEED to prevent page-cache bloat on 16 GB Android.
class PreadBlockReader final : public IBlockReader {
public:
    explicit PreadBlockReader(bool fadvise_dontneed = true)
        : fadvise_dontneed_(fadvise_dontneed) {}

    IoReadResult read_expert(const ExpertDiskLocation & loc, uint8_t * dst) override {
        using Clock = std::chrono::steady_clock;
        const auto t0 = Clock::now();
        IoReadResult res;

        if (loc.fd < 0 || dst == nullptr || loc.slice_bytes == 0) {
            return res;
        }

        auto pread_all = [](int fd, uint8_t * buf, size_t len, uint64_t offset) -> bool {
            size_t done = 0;
            while (done < len) {
                const ssize_t n = ::pread(fd, buf + done, len - done, static_cast<off_t>(offset + done));
                if (n <= 0) return false;
                done += static_cast<size_t>(n);
            }
            return true;
        };

        if (loc.contiguous_slab) {
            const size_t total = loc.total_bytes();
            if (!pread_all(loc.fd, dst, total, loc.gate_offset)) {
                return res;
            }
            evict_page_cache(loc.fd, loc.gate_offset, total);
            res.bytes_read = total;
        } else {
            const size_t sb = loc.slice_bytes;
            if (!pread_all(loc.fd, dst, sb, loc.gate_offset) ||
                !pread_all(loc.fd, dst + sb, sb, loc.up_offset) ||
                !pread_all(loc.fd, dst + 2 * sb, sb, loc.down_offset)) {
                return res;
            }
            evict_page_cache(loc.fd, loc.gate_offset, sb);
            evict_page_cache(loc.fd, loc.up_offset, sb);
            evict_page_cache(loc.fd, loc.down_offset, sb);
            res.bytes_read = 3 * sb;
        }

        res.ok = true;
        res.latency_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        return res;
    }

private:
    void evict_page_cache(int fd, uint64_t offset, size_t len) const noexcept {
#if defined(__linux__) && !defined(__APPLE__)
        if (fadvise_dontneed_ && fd >= 0 && len > 0) {
            ::posix_fadvise(fd, static_cast<off_t>(offset), static_cast<off_t>(len), POSIX_FADV_DONTNEED);
        }
#else
        (void)fd;
        (void)offset;
        (void)len;
#endif
    }

    [[maybe_unused]] bool fadvise_dontneed_ = true;
};

// Extensible io_uring hook for future Android 14+ / Linux 5.10+ SQE/CQE batched UFS 4.0 reads.
// Falls back cleanly to PreadBlockReader when liburing is not linked.
class IoUringReaderHook final : public IBlockReader {
public:
    explicit IoUringReaderHook(bool fadvise_dontneed = true, uint32_t ring_depth = 32)
        : fallback_(fadvise_dontneed), ring_depth_(ring_depth) {}

    bool supports_io_uring() const noexcept override {
#if defined(TARKH_HAS_LIBURING)
        return true;
#else
        return false;
#endif
    }

    uint32_t ring_depth() const noexcept { return ring_depth_; }

    IoReadResult read_expert(const ExpertDiskLocation & loc, uint8_t * dst) override {
        return fallback_.read_expert(loc, dst);
    }

    bool submit_uring_prefetch(const ExpertDiskLocation & loc, uint8_t * dst, uint64_t user_tag) override {
        // Hook point: when TARKH_HAS_LIBURING is enabled, submit 1 (contiguous) or 3 (split)
        // IORING_OP_READ SQEs with IOSQE_ASYNC here.
        PendingOp op{loc, dst, user_tag};
        std::lock_guard<std::mutex> lk(mu_);
        pending_.push_back(op);
        return true;
    }

    size_t poll_uring_completions(const std::function<void(uint64_t, IoReadResult)> & cb) override {
        std::vector<PendingOp> batch;
        {
            std::lock_guard<std::mutex> lk(mu_);
            batch.swap(pending_);
        }
        for (const auto & op : batch) {
            IoReadResult r = fallback_.read_expert(op.loc, op.dst);
            if (cb) cb(op.user_tag, r);
        }
        return batch.size();
    }

private:
    struct PendingOp {
        ExpertDiskLocation loc;
        uint8_t * dst = nullptr;
        uint64_t user_tag = 0;
    };

    PreadBlockReader fallback_;
    uint32_t ring_depth_ = 32;
    std::mutex mu_;
    std::vector<PendingOp> pending_;
};

// Deterministic UFS 4.0 simulator (~4.0 GB/s sequential/large-block + seek latency)
// for reproducible unit tests and end-to-end 40L 256E latency-hiding benchmarks.
class SimulatedUfs4Reader final : public IBlockReader {
public:
    struct Params {
        double bandwidth_gb_s = 4.0;     // UFS 4.0 ~4.0 GB/s
        double seek_overhead_ms = 0.045; // 45 us flash command + controller latency
        bool sleep_real_time = false;    // optional real thread sleep for concurrency tests
        double sleep_scale = 0.1;        // scale factor if sleep_real_time is true
    };

    SimulatedUfs4Reader() : params_{} {}
    explicit SimulatedUfs4Reader(Params p) : params_(p) {}

    IoReadResult read_expert(const ExpertDiskLocation & loc, uint8_t * dst) override {
        const size_t total = loc.total_bytes();
        const double transfer_ms =
            (static_cast<double>(total) / (params_.bandwidth_gb_s * 1e9)) * 1e3;
        const double modeled_ms = params_.seek_overhead_ms + transfer_ms;

        if (params_.sleep_real_time && modeled_ms > 0.0) {
            const auto us = static_cast<int64_t>(modeled_ms * 1000.0 * params_.sleep_scale);
            if (us > 0) std::this_thread::sleep_for(std::chrono::microseconds(us));
        }

        if (dst != nullptr && total > 0) {
            // Stamp deterministic canary bytes for payload verification without heavy memset cost.
            dst[0] = static_cast<uint8_t>((loc.gate_offset >> 8) & 0xFF);
            dst[total - 1] = static_cast<uint8_t>((loc.gate_offset >> 16) & 0xFF);
        }

        total_reads_.fetch_add(1, std::memory_order_relaxed);
        total_bytes_.fetch_add(total, std::memory_order_relaxed);

        IoReadResult res;
        res.ok = true;
        res.bytes_read = total;
        res.latency_ms = modeled_ms;
        return res;
    }

    uint64_t total_reads() const noexcept { return total_reads_.load(std::memory_order_relaxed); }
    uint64_t total_bytes() const noexcept { return total_bytes_.load(std::memory_order_relaxed); }

private:
    Params params_;
    std::atomic<uint64_t> total_reads_{0};
    std::atomic<uint64_t> total_bytes_{0};
};

// ----------------------------------------------------------------------------
// 4. Cross-Layer Lookahead Router Predictor
//    Uses layer l's residual hidden state (available during Attn/DeltaNet)
//    to run layer l+1's router (or a lightweight linear projection) early.
// ----------------------------------------------------------------------------
struct PredictedExpert {
    int expert_id = -1;
    float prob = 0.0f;
};

class LookaheadRouterPredictor {
public:
    LookaheadRouterPredictor(int n_layer, int n_expert, int n_embd)
        : n_layer_(n_layer), n_expert_(n_expert), n_embd_(n_embd),
          router_weights_(static_cast<size_t>(n_layer), nullptr) {}

    // Bind F32 router matrix blk.<target_layer>.ffn_gate_inp.weight [n_expert, n_embd]
    // (or a calibrated cross-layer lookahead linear projection matrix).
    void set_layer_router_weights(int target_layer, const float * weights_f32) {
        if (target_layer < 0 || target_layer >= n_layer_) {
            throw std::out_of_range("target_layer out of range");
        }
        router_weights_[static_cast<size_t>(target_layer)] = weights_f32;
    }

    // Optional custom predictor callback (e.g., low-rank adapter or trace-driven simulator).
    using CustomPredictFn = std::function<std::vector<PredictedExpert>(int target_layer, const float * hidden_l)>;
    void set_custom_predictor(CustomPredictFn fn) { custom_fn_ = std::move(fn); }

    // Predict sorted descending (expert_id, softmax_prob) for target_layer = layer_l + 1.
    std::vector<PredictedExpert> predict_next_layer(int target_layer, const float * hidden_l, int top_n) const {
        if (target_layer < 0 || target_layer >= n_layer_ || top_n <= 0) {
            return {};
        }

        if (custom_fn_) {
            auto preds = custom_fn_(target_layer, hidden_l);
            std::sort(preds.begin(), preds.end(), [](const PredictedExpert & a, const PredictedExpert & b) {
                return a.prob > b.prob;
            });
            if (static_cast<int>(preds.size()) > top_n) {
                preds.resize(static_cast<size_t>(top_n));
            }
            return preds;
        }

        const float * w = router_weights_[static_cast<size_t>(target_layer)];
        if (w == nullptr || hidden_l == nullptr) {
            return {};
        }

        std::vector<float> logits(static_cast<size_t>(n_expert_), 0.0f);
        float max_l = -std::numeric_limits<float>::infinity();
        for (int e = 0; e < n_expert_; ++e) {
            const float * row = w + static_cast<size_t>(e) * static_cast<size_t>(n_embd_);
            float acc = 0.0f;
            for (int d = 0; d < n_embd_; ++d) {
                acc += row[d] * hidden_l[d];
            }
            logits[static_cast<size_t>(e)] = acc;
            if (acc > max_l) max_l = acc;
        }

        float sum_exp = 0.0f;
        for (int e = 0; e < n_expert_; ++e) {
            const float p = std::exp(logits[static_cast<size_t>(e)] - max_l);
            logits[static_cast<size_t>(e)] = p;
            sum_exp += p;
        }
        const float inv_sum = 1.0f / std::max(sum_exp, 1e-12f);

        std::vector<PredictedExpert> out;
        out.reserve(static_cast<size_t>(n_expert_));
        for (int e = 0; e < n_expert_; ++e) {
            out.push_back(PredictedExpert{e, logits[static_cast<size_t>(e)] * inv_sum});
        }

        const size_t k = std::min(static_cast<size_t>(top_n), out.size());
        std::partial_sort(out.begin(), out.begin() + static_cast<std::ptrdiff_t>(k), out.end(),
                          [](const PredictedExpert & a, const PredictedExpert & b) {
                              return a.prob > b.prob;
                          });
        out.resize(k);
        return out;
    }

private:
    int n_layer_ = 0;
    int n_expert_ = 0;
    int n_embd_ = 0;
    std::vector<const float *> router_weights_;
    CustomPredictFn custom_fn_;
};

// ----------------------------------------------------------------------------
// 5. Fixed-Cap Thread-Safe Cold Expert Cache (LRU / LFU-LRU, Hard Memory Cap)
// ----------------------------------------------------------------------------
class ColdExpertCache {
public:
    enum class SlotState : uint8_t { EMPTY, LOADING, READY };

    struct SlotHandle {
        int slot_index = -1;
        const uint8_t * data = nullptr;
        size_t bytes = 0;
        bool was_prefetched = false;
        bool waited_inflight = false;
        double wait_ms = 0.0;
    };

    ColdExpertCache(size_t max_cache_bytes, size_t expert_bytes, EvictionPolicy policy)
        : expert_bytes_(expert_bytes), policy_(policy) {
        if (expert_bytes_ == 0) {
            throw std::invalid_argument("expert_bytes must be > 0");
        }
        const size_t n_slots = max_cache_bytes / expert_bytes_;
        capacity_slots_ = n_slots;
        allocated_bytes_ = n_slots * expert_bytes_;
        arena_.resize(allocated_bytes_);
        slots_.resize(n_slots);
        for (size_t i = 0; i < n_slots; ++i) {
            slots_[i].data = arena_.data() + i * expert_bytes_;
        }
    }

    size_t capacity_slots() const noexcept { return capacity_slots_; }
    size_t allocated_bytes() const noexcept { return allocated_bytes_; }
    size_t expert_bytes() const noexcept { return expert_bytes_; }

    bool is_resident_or_loading(ExpertKey key) const {
        std::lock_guard<std::mutex> lk(mu_);
        return index_.find(key) != index_.end();
    }

    // Reserve a slot for loading (used by both async prefetch thread and sync miss path).
    // Returns slot_index >= 0 if caller must perform I/O, or -1 if already present/loading or full (all pinned).
    int try_begin_load(ExpertKey key, bool is_prefetch, bool & already_exists) {
        std::lock_guard<std::mutex> lk(mu_);
        already_exists = false;
        if (capacity_slots_ == 0) return -1;

        auto it = index_.find(key);
        if (it != index_.end()) {
            already_exists = true;
            return -1;
        }

        const int victim = select_victim_locked();
        if (victim < 0) {
            return -1; // All slots pinned or currently loading
        }

        auto & sl = slots_[static_cast<size_t>(victim)];
        if (sl.state == SlotState::READY) {
            // Check if the evicted slot was a prefetched expert that was NEVER used (False Positive!)
            if (sl.prefetched && !sl.used_by_compute) {
                evicted_unused_prefetches_++;
            }
            index_.erase(sl.key);
        }

        sl.key = key;
        sl.state = SlotState::LOADING;
        sl.prefetched = is_prefetch;
        sl.used_by_compute = false;
        sl.pin_count = 1; // pinned while loading
        sl.last_touch = ++clock_;
        sl.freq = 1;
        sl.io_latency_ms = 0.0;
        index_[key] = victim;
        return victim;
    }

    uint8_t * slot_mutable_ptr(int slot_index) noexcept {
        return slots_[static_cast<size_t>(slot_index)].data;
    }

    void finish_load(int slot_index, bool ok, double io_latency_ms) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto & sl = slots_[static_cast<size_t>(slot_index)];
            if (sl.pin_count > 0) sl.pin_count--;
            if (ok) {
                sl.state = SlotState::READY;
                sl.io_latency_ms = io_latency_ms;
                sl.last_touch = ++clock_;
            } else {
                index_.erase(sl.key);
                sl.state = SlotState::EMPTY;
                sl.prefetched = false;
                sl.used_by_compute = false;
            }
        }
        cv_.notify_all();
    }

    // Attempt to acquire & pin a READY or LOADING expert.
    // If LOADING, waits until load completes so compute never issues duplicate pread().
    // Returns std::nullopt on cache miss.
    std::optional<SlotHandle> acquire_if_present(ExpertKey key, double & out_hidden_io_ms) {
        using Clock = std::chrono::steady_clock;
        std::unique_lock<std::mutex> lk(mu_);
        out_hidden_io_ms = 0.0;

        auto it = index_.find(key);
        if (it == index_.end()) {
            return std::nullopt;
        }

        const int idx = it->second;
        bool waited = false;
        double wait_ms = 0.0;

        if (slots_[static_cast<size_t>(idx)].state == SlotState::LOADING) {
            waited = true;
            const auto t0 = Clock::now();
            cv_.wait(lk, [&]() {
                auto cur = index_.find(key);
                if (cur == index_.end()) return true;
                return slots_[static_cast<size_t>(cur->second)].state != SlotState::LOADING;
            });
            wait_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();

            // Re-lookup after wakeup
            it = index_.find(key);
            if (it == index_.end() || slots_[static_cast<size_t>(it->second)].state != SlotState::READY) {
                return std::nullopt;
            }
        }

        auto & sl = slots_[static_cast<size_t>(it->second)];
        sl.pin_count++;
        sl.last_touch = ++clock_;
        sl.freq++;
        const bool first_prefetch_hit = sl.prefetched && !sl.used_by_compute;
        sl.used_by_compute = true;
        if (first_prefetch_hit) {
            // Latency hidden is the modeled I/O latency minus any remaining wait tail.
            out_hidden_io_ms = std::max(0.0, sl.io_latency_ms - wait_ms);
        }

        SlotHandle h;
        h.slot_index = it->second;
        h.data = sl.data;
        h.bytes = expert_bytes_;
        h.was_prefetched = first_prefetch_hit;
        h.waited_inflight = waited;
        h.wait_ms = wait_ms;
        return h;
    }

    // Atomically transition LOADING -> READY and transfer the load pin to the compute thread
    // without ever dropping pin_count to 0 (prevents TOCTOU eviction race with async prefetch).
    std::optional<SlotHandle> finish_load_and_pin(int slot_index, bool ok, double io_latency_ms) {
        std::optional<SlotHandle> out;
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto & sl = slots_[static_cast<size_t>(slot_index)];
            if (ok) {
                sl.state = SlotState::READY;
                sl.io_latency_ms = io_latency_ms;
                sl.used_by_compute = true;
                sl.last_touch = ++clock_;
                // pin_count remains >= 1 (transferred from loader to compute lease)
                SlotHandle h;
                h.slot_index = slot_index;
                h.data = sl.data;
                h.bytes = expert_bytes_;
                h.was_prefetched = false;
                h.waited_inflight = false;
                h.wait_ms = 0.0;
                out = h;
            } else {
                if (sl.pin_count > 0) sl.pin_count--;
                index_.erase(sl.key);
                sl.state = SlotState::EMPTY;
                sl.prefetched = false;
                sl.used_by_compute = false;
            }
        }
        cv_.notify_all();
        return out;
    }

    void release(int slot_index) {
        if (slot_index < 0) return;
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto & sl = slots_[static_cast<size_t>(slot_index)];
            if (sl.pin_count > 0) sl.pin_count--;
        }
        cv_.notify_all();
    }

    uint64_t count_unused_prefetches_total() const {
        std::lock_guard<std::mutex> lk(mu_);
        uint64_t total = evicted_unused_prefetches_;
        for (const auto & sl : slots_) {
            if (sl.state == SlotState::READY && sl.prefetched && !sl.used_by_compute) {
                total++;
            }
        }
        return total;
    }

    size_t resident_count() const {
        std::lock_guard<std::mutex> lk(mu_);
        return index_.size();
    }

private:
    struct Slot {
        ExpertKey key{};
        SlotState state = SlotState::EMPTY;
        uint8_t * data = nullptr;
        uint64_t last_touch = 0;
        uint32_t freq = 0;
        uint32_t pin_count = 0;
        bool prefetched = false;
        bool used_by_compute = false;
        double io_latency_ms = 0.0;
    };

    int select_victim_locked() const {
        // 1. Prefer any EMPTY slot first.
        for (size_t i = 0; i < slots_.size(); ++i) {
            if (slots_[i].state == SlotState::EMPTY) {
                return static_cast<int>(i);
            }
        }
        // 2. Evict unpinned READY slot according to policy.
        int best = -1;
        double best_score = std::numeric_limits<double>::infinity();
        for (size_t i = 0; i < slots_.size(); ++i) {
            const auto & sl = slots_[i];
            if (sl.state != SlotState::READY || sl.pin_count > 0) continue;

            double score = 0.0;
            if (policy_ == EvictionPolicy::LRU) {
                score = static_cast<double>(sl.last_touch);
            } else {
                // LFU_LRU: lower frequency and older touch time evict first;
                // unused prefetches decay faster so false positives don't pollute cache.
                const double age = static_cast<double>(clock_ - sl.last_touch + 1);
                const double freq_boost = sl.used_by_compute ? static_cast<double>(sl.freq) : 0.5;
                score = freq_boost / std::sqrt(age);
            }
            if (score < best_score) {
                best_score = score;
                best = static_cast<int>(i);
            }
        }
        return best;
    }

    size_t expert_bytes_ = 0;
    size_t capacity_slots_ = 0;
    size_t allocated_bytes_ = 0;
    EvictionPolicy policy_ = EvictionPolicy::LFU_LRU;
    std::vector<uint8_t> arena_;
    std::vector<Slot> slots_;
    std::unordered_map<ExpertKey, int, ExpertKeyHash> index_;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    uint64_t clock_ = 0;
    uint64_t evicted_unused_prefetches_ = 0;
};

// ----------------------------------------------------------------------------
// 6. Telemetry & Performance Metrics
// ----------------------------------------------------------------------------
struct ProactiveStats {
    uint64_t prefetches_issued = 0;
    uint64_t prefetches_completed = 0;
    uint64_t prefetches_dropped_guard = 0; // blocked by Top-K / conf_thresh guard
    uint64_t prefetches_dropped_queue = 0; // dropped due to full prefetch queue

    uint64_t hot_hits = 0;
    uint64_t true_cold_demands = 0;        // true-routed cold experts
    uint64_t cold_prefetch_hits = 0;       // cold demand satisfied by lookahead prefetch
    uint64_t cold_cache_reuse_hits = 0;    // cold demand satisfied by previously cached slot
    uint64_t cold_sync_misses = 0;         // cold demand requiring blocking sync pread
    uint64_t adaptive_skips = 0;           // cold demand lossily skipped by SmallTide rule
    uint64_t prefetch_false_positives = 0; // prefetched cold experts never used by compute

    uint64_t total_bytes_prefetched = 0;
    uint64_t total_bytes_sync_read = 0;
    uint64_t wasted_bytes_prefetched = 0;

    double sync_io_ms = 0.0;
    double inflight_wait_ms = 0.0;
    double hidden_io_ms = 0.0;
    double skipped_io_ms = 0.0;

    double precision() const noexcept {
        if (prefetches_completed == 0) return 0.0;
        return static_cast<double>(cold_prefetch_hits) / static_cast<double>(prefetches_completed);
    }

    double recall() const noexcept {
        if (true_cold_demands == 0) return 0.0;
        return static_cast<double>(cold_prefetch_hits) / static_cast<double>(true_cold_demands);
    }

    double false_positive_rate() const noexcept {
        if (prefetches_completed == 0) return 0.0;
        return static_cast<double>(prefetch_false_positives) / static_cast<double>(prefetches_completed);
    }

    double bandwidth_waste_ratio() const noexcept {
        const uint64_t total_io = total_bytes_prefetched + total_bytes_sync_read;
        if (total_io == 0) return 0.0;
        return static_cast<double>(wasted_bytes_prefetched) / static_cast<double>(total_io);
    }

    double io_hiding_ratio() const noexcept {
        const double total_demand_io = sync_io_ms + inflight_wait_ms + hidden_io_ms + skipped_io_ms;
        if (total_demand_io <= 1e-12) return 0.0;
        return (hidden_io_ms + skipped_io_ms) / total_demand_io;
    }
};

// ----------------------------------------------------------------------------
// 7. Resolved Expert Lease (RAII Unpinning for Compute Plane)
// ----------------------------------------------------------------------------
struct ResolvedExpert {
    int expert_id = -1;
    float weight = 0.0f;
    const uint8_t * data = nullptr;
    size_t bytes = 0;
    bool is_hot = false;
    int cold_slot_index = -1;
    const uint8_t * up = nullptr;
    const uint8_t * down = nullptr;
};

class ScopedExpertBatch {
public:
    ScopedExpertBatch() = default;
    ScopedExpertBatch(ColdExpertCache * cache, std::vector<ResolvedExpert> experts, bool complete = true)
        : cache_(cache), experts_(std::move(experts)), complete_(complete) {}

    ScopedExpertBatch(const ScopedExpertBatch &) = delete;
    ScopedExpertBatch & operator=(const ScopedExpertBatch &) = delete;

    ScopedExpertBatch(ScopedExpertBatch && o) noexcept
        : cache_(o.cache_), experts_(std::move(o.experts_)), complete_(o.complete_) {
        o.cache_ = nullptr;
    }

    ScopedExpertBatch & operator=(ScopedExpertBatch && o) noexcept {
        if (this != &o) {
            release_all();
            cache_ = o.cache_;
            experts_ = std::move(o.experts_);
            complete_ = o.complete_;
            o.cache_ = nullptr;
        }
        return *this;
    }

    ~ScopedExpertBatch() { release_all(); }

    const std::vector<ResolvedExpert> & experts() const noexcept { return experts_; }
    size_t size() const noexcept { return experts_.size(); }
    bool complete() const noexcept { return complete_; }

    void release_all() {
        if (cache_ != nullptr) {
            for (const auto & e : experts_) {
                if (!e.is_hot && e.cold_slot_index >= 0) {
                    cache_->release(e.cold_slot_index);
                }
            }
            experts_.clear();
            cache_ = nullptr;
        }
    }

private:
    ColdExpertCache * cache_ = nullptr;
    std::vector<ResolvedExpert> experts_;
    bool complete_ = true;
};

// ----------------------------------------------------------------------------
// 8. ProactiveExpertEngine (Async Control Plane + SmallTide Resolution)
// ----------------------------------------------------------------------------
class ProactiveExpertEngine {
public:
    ProactiveExpertEngine(const ProactiveEngineConfig & cfg, std::shared_ptr<IBlockReader> reader)
        : cfg_(cfg),
          reader_(std::move(reader)),
          expert_bytes_(expert_total_bytes(cfg.n_embd, cfg.n_ff_exp, cfg.cold_quant)),
          predictor_(cfg.n_layer, cfg.n_expert, cfg.n_embd),
          cold_cache_(cfg.max_cold_cache_bytes, expert_bytes_, cfg.eviction_policy),
          hot_weights_(static_cast<size_t>(cfg.n_layer) * static_cast<size_t>(cfg.n_expert)) {
        if (!reader_) {
            reader_ = std::make_shared<PreadBlockReader>(cfg_.enable_fadvise_dontneed);
        }
        // Enforce anti-bandwidth-pollution cap if strict guard is active
        effective_prefetch_topk_ = cfg_.prefetch_topk;
        if (cfg_.strict_bandwidth_guard) {
            effective_prefetch_topk_ = std::max(0, std::min(cfg_.prefetch_topk, cfg_.max_guarded_prefetch_topk));
        }

        if (cfg_.enable_async_prefetch) {
            worker_ = std::thread([this]() { control_plane_loop(); });
        }
    }

    ~ProactiveExpertEngine() {
        shutdown();
    }

    ProactiveExpertEngine(const ProactiveExpertEngine &) = delete;
    ProactiveExpertEngine & operator=(const ProactiveExpertEngine &) = delete;

    void shutdown() {
        if (stopped_.exchange(true)) return;
        {
            std::lock_guard<std::mutex> lk(queue_mu_);
            queue_cv_.notify_all();
        }
        if (worker_.joinable()) {
            worker_.join();
        }
    }

    // Drain all queued async prefetches (useful for deterministic benchmarks & tests).
    void flush_prefetch_queue() {
        if (!cfg_.enable_async_prefetch) return;
        std::unique_lock<std::mutex> lk(queue_mu_);
        idle_cv_.wait(lk, [&]() { return prefetch_queue_.empty() && !worker_busy_; });
    }

    LookaheadRouterPredictor & predictor() noexcept { return predictor_; }
    const ColdExpertCache & cold_cache() const noexcept { return cold_cache_; }
    int effective_prefetch_topk() const noexcept { return effective_prefetch_topk_; }
    size_t expert_bytes() const noexcept { return expert_bytes_; }

    // Register a hot expert permanently resident in RAM.
    void register_hot_expert(int layer, int expert_id, const uint8_t * ram_ptr) {
        register_hot_expert(layer, expert_id, ram_ptr, nullptr, nullptr);
    }

    // Hot GGUF matrices live in separate tensors.
    void register_hot_expert(int layer, int expert_id, const uint8_t * gate,
                             const uint8_t * up, const uint8_t * down) {
        validate_coords(layer, expert_id);
        hot_weights_[flat_idx(layer, expert_id)] = {gate, up, down};
    }

    // Register a cold expert backed by UFS 4.0.
    void register_cold_expert(int layer, int expert_id, const ExpertDiskLocation & loc) {
        validate_coords(layer, expert_id);
        std::lock_guard<std::mutex> lk(loc_mu_);
        cold_locs_[ExpertKey{static_cast<uint16_t>(layer), static_cast<uint16_t>(expert_id)}] = loc;
    }

    bool is_hot(int layer, int expert_id) const noexcept {
        if (layer < 0 || layer >= cfg_.n_layer || expert_id < 0 || expert_id >= cfg_.n_expert) return false;
        return hot_weights_[flat_idx(layer, expert_id)].gate != nullptr;
    }

    // Called during Layer l's Attention / DeltaNet compute phase.
    // Runs cross-layer lookahead router for Layer l+1 and enqueues guarded Top-K cold prefetches.
    // Returns number of cold experts enqueued.
    size_t on_layer_attention_start(int layer_l, const float * hidden_state_l) {
        const int next_layer = layer_l + 1;
        if (next_layer >= cfg_.n_layer || effective_prefetch_topk_ <= 0) {
            return 0;
        }

        // Ask predictor for top n_expert_used candidates so we can measure how many were guarded out.
        const auto preds = predictor_.predict_next_layer(next_layer, hidden_state_l, cfg_.n_expert_used);
        size_t enqueued = 0;

        for (const auto & cand : preds) {
            if (is_hot(next_layer, cand.expert_id)) {
                continue; // Already in RAM, zero UFS needed
            }
            const ExpertKey key{static_cast<uint16_t>(next_layer), static_cast<uint16_t>(cand.expert_id)};
            if (cold_cache_.is_resident_or_loading(key)) {
                continue; // Already cached or in-flight
            }

            // Anti-Bandwidth-Pollution Iron Law:
            // 1) Strictly cap at effective_prefetch_topk_ (default 3, max 4 under guard)
            // 2) Require confidence >= prefetch_conf_thresh
            if (static_cast<int>(enqueued) >= effective_prefetch_topk_ ||
                cand.prob < cfg_.prefetch_conf_thresh) {
                std::lock_guard<std::mutex> lk(stats_mu_);
                stats_.prefetches_dropped_guard++;
                continue;
            }

            if (enqueue_prefetch(key)) {
                enqueued++;
            }
        }
        return enqueued;
    }

    // Called at Layer l's MoE stage after true router produces Top-K experts & normalized weights.
    // Applies hot lookup, cold cache hit/wait, SmallTide Adaptive Skip, or sync fallback pread.
    ScopedExpertBatch resolve_layer_experts(
        int layer_l,
        const std::vector<int> & true_experts,
        const std::vector<float> & true_weights) {
        return resolve_layer_experts(layer_l, std::span<const int>(true_experts),
                                     std::span<const float>(true_weights));
    }

    ScopedExpertBatch resolve_layer_experts(
        int layer_l, std::span<const int> true_experts, std::span<const float> true_weights) {
        const size_t K = std::min(true_experts.size(), true_weights.size());
        std::vector<ResolvedExpert> resolved;
        resolved.reserve(K);

        // First pass: identify hot hits & cold cache hits; collect uncached cold misses.
        struct ColdMiss {
            int expert_id = -1;
            float weight = 0.0f;
        };
        std::vector<ColdMiss> misses;
        misses.reserve(K);

        for (size_t k = 0; k < K; ++k) {
            const int eid = true_experts[k];
            const float w = true_weights[k];
            if (is_hot(layer_l, eid)) {
                const auto & weights = hot_weights_[flat_idx(layer_l, eid)];
                ResolvedExpert re;
                re.expert_id = eid;
                re.weight = w;
                re.data = weights.gate;
                re.up = weights.up;
                re.down = weights.down;
                re.bytes = expert_bytes_;
                re.is_hot = true;
                resolved.push_back(re);
                std::lock_guard<std::mutex> lk(stats_mu_);
                stats_.hot_hits++;
                continue;
            }

            // Cold expert demand
            {
                std::lock_guard<std::mutex> lk(stats_mu_);
                stats_.true_cold_demands++;
            }

            const ExpertKey key{static_cast<uint16_t>(layer_l), static_cast<uint16_t>(eid)};
            double hidden_ms = 0.0;
            auto handle = cold_cache_.acquire_if_present(key, hidden_ms);
            if (handle.has_value()) {
                ResolvedExpert re;
                re.expert_id = eid;
                re.weight = w;
                re.data = handle->data;
                re.bytes = handle->bytes;
                re.is_hot = false;
                re.cold_slot_index = handle->slot_index;
                resolved.push_back(re);

                std::lock_guard<std::mutex> lk(stats_mu_);
                if (handle->was_prefetched) {
                    stats_.cold_prefetch_hits++;
                    stats_.hidden_io_ms += hidden_ms;
                    if (handle->waited_inflight) {
                        stats_.inflight_wait_ms += handle->wait_ms;
                    }
                } else {
                    stats_.cold_cache_reuse_hits++;
                    stats_.hidden_io_ms += estimate_single_read_ms();
                }
            } else {
                misses.push_back(ColdMiss{eid, w});
            }
        }

        // Sort cold misses by descending weight so if we keep some to satisfy min_active_experts,
        // we always load the highest-weight experts and skip the lowest-weight tail!
        std::sort(misses.begin(), misses.end(), [](const ColdMiss & a, const ColdMiss & b) {
            return a.weight > b.weight;
        });

        // Second pass: SmallTide Adaptive Skip vs Synchronous fallback pread().
        size_t skipped = 0;
        for (size_t i = 0; i < misses.size(); ++i) {
            const auto & m = misses[i];
            // Because misses is sorted by descending weight, load highest-weight misses first
            // until the min_active_experts floor is met, then skip only the lowest-weight tail.
            const bool can_skip_for_floor =
                (static_cast<int>(resolved.size()) >= cfg_.min_active_experts);

            if (cfg_.enable_adaptive_skip &&
                can_skip_for_floor &&
                m.weight < cfg_.adaptive_skip_weight_thresh) {
                ++skipped;
                std::lock_guard<std::mutex> lk(stats_mu_);
                stats_.adaptive_skips++;
                stats_.skipped_io_ms += estimate_single_read_ms();
                continue;
            }

            // Blocking synchronous fallback pread() into cold cache
            const ExpertKey key{static_cast<uint16_t>(layer_l), static_cast<uint16_t>(m.expert_id)};
            auto loc_opt = lookup_cold_location(key);
            if (!loc_opt.has_value()) {
                continue;
            }

            bool already_exists = false;
            const int slot = cold_cache_.try_begin_load(key, /*is_prefetch=*/false, already_exists);
            if (slot >= 0) {
                uint8_t * dst = cold_cache_.slot_mutable_ptr(slot);
                const IoReadResult io = reader_->read_expert(*loc_opt, dst);
                auto h = cold_cache_.finish_load_and_pin(slot, io.ok, io.latency_ms);
                if (h.has_value()) {
                    ResolvedExpert re;
                    re.expert_id = m.expert_id;
                    re.weight = m.weight;
                    re.data = h->data;
                    re.bytes = h->bytes;
                    re.is_hot = false;
                    re.cold_slot_index = h->slot_index;
                    resolved.push_back(re);

                    std::lock_guard<std::mutex> lk(stats_mu_);
                    stats_.cold_sync_misses++;
                    stats_.total_bytes_sync_read += io.bytes_read;
                    stats_.sync_io_ms += io.latency_ms;
                    update_observed_read_ms(io.latency_ms);
                }
            } else if (already_exists) {
                // Race won by async prefetch thread between check and try_begin_load
                double hidden_ms = 0.0;
                auto h = cold_cache_.acquire_if_present(key, hidden_ms);
                if (h.has_value()) {
                    ResolvedExpert re;
                    re.expert_id = m.expert_id;
                    re.weight = m.weight;
                    re.data = h->data;
                    re.bytes = h->bytes;
                    re.is_hot = false;
                    re.cold_slot_index = h->slot_index;
                    resolved.push_back(re);
                    std::lock_guard<std::mutex> lk(stats_mu_);
                    stats_.cold_prefetch_hits++;
                    stats_.hidden_io_ms += hidden_ms;
                    stats_.inflight_wait_ms += h->wait_ms;
                }
            }
        }

        // Renormalize weights if any cold experts were skipped (SmallTide conservation).
        if (skipped > 0 && !resolved.empty()) {
            float wsum = 0.0f;
            for (const auto & e : resolved) wsum += e.weight;
            const float inv = 1.0f / std::max(wsum, 1e-12f);
            for (auto & e : resolved) e.weight *= inv;
        }

        const size_t slice_bytes = expert_bytes_ / 3;
        for (auto & e : resolved) {
            if (e.is_hot) continue;
            e.up = e.data + slice_bytes;
            e.down = e.data + 2 * slice_bytes;
        }
        const bool complete = resolved.size() + skipped == K;
        return ScopedExpertBatch(&cold_cache_, std::move(resolved), complete);
    }

    ProactiveStats snapshot_stats() const {
        std::lock_guard<std::mutex> lk(stats_mu_);
        ProactiveStats s = stats_;
        s.prefetch_false_positives = cold_cache_.count_unused_prefetches_total();
        s.wasted_bytes_prefetched = s.prefetch_false_positives * expert_bytes_;
        return s;
    }

private:
    size_t flat_idx(int layer, int expert_id) const noexcept {
        return static_cast<size_t>(layer) * static_cast<size_t>(cfg_.n_expert) + static_cast<size_t>(expert_id);
    }

    void validate_coords(int layer, int expert_id) const {
        if (layer < 0 || layer >= cfg_.n_layer || expert_id < 0 || expert_id >= cfg_.n_expert) {
            throw std::out_of_range("layer or expert_id out of bounds");
        }
    }

    std::optional<ExpertDiskLocation> lookup_cold_location(ExpertKey key) const {
        std::lock_guard<std::mutex> lk(loc_mu_);
        auto it = cold_locs_.find(key);
        if (it == cold_locs_.end()) return std::nullopt;
        return it->second;
    }

    bool enqueue_prefetch(ExpertKey key) {
        if (!cfg_.enable_async_prefetch) {
            // Synchronous prefetch fallback (single-threaded debug mode)
            {
                std::lock_guard<std::mutex> slk(stats_mu_);
                stats_.prefetches_issued++;
            }
            execute_prefetch_item(key);
            return true;
        }
        {
            std::lock_guard<std::mutex> lk(queue_mu_);
            if (prefetch_queue_.size() >= cfg_.max_prefetch_queue_depth) {
                std::lock_guard<std::mutex> slk(stats_mu_);
                stats_.prefetches_dropped_queue++;
                return false;
            }
            prefetch_queue_.push_back(key);
        }
        {
            std::lock_guard<std::mutex> slk(stats_mu_);
            stats_.prefetches_issued++;
        }
        queue_cv_.notify_one();
        return true;
    }

    void control_plane_loop() {
        pin_control_plane_thread();
        while (true) {
            ExpertKey key{};
            {
                std::unique_lock<std::mutex> lk(queue_mu_);
                queue_cv_.wait(lk, [&]() { return stopped_.load() || !prefetch_queue_.empty(); });
                if (stopped_.load() && prefetch_queue_.empty()) {
                    return;
                }
                key = prefetch_queue_.front();
                prefetch_queue_.pop_front();
                worker_busy_ = true;
            }

            execute_prefetch_item(key);

            {
                std::lock_guard<std::mutex> lk(queue_mu_);
                worker_busy_ = false;
                if (prefetch_queue_.empty()) {
                    idle_cv_.notify_all();
                }
            }
        }
    }

    void execute_prefetch_item(ExpertKey key) {
        auto loc_opt = lookup_cold_location(key);
        if (!loc_opt.has_value()) return;

        bool already_exists = false;
        const int slot = cold_cache_.try_begin_load(key, /*is_prefetch=*/true, already_exists);
        if (slot < 0) return;

        uint8_t * dst = cold_cache_.slot_mutable_ptr(slot);
        const IoReadResult io = reader_->read_expert(*loc_opt, dst);
        cold_cache_.finish_load(slot, io.ok, io.latency_ms);

        if (io.ok) {
            std::lock_guard<std::mutex> lk(stats_mu_);
            stats_.prefetches_completed++;
            stats_.total_bytes_prefetched += io.bytes_read;
            update_observed_read_ms(io.latency_ms);
        }
    }

    void pin_control_plane_thread() const noexcept {
#if defined(__linux__) && !defined(__APPLE__)
        const int core = cfg_.control_plane_cpu_core;
        if (core < 0) return;
        if (core < CPU_SETSIZE) {
            cpu_set_t cpuset;
            CPU_ZERO(&cpuset);
            CPU_SET(core, &cpuset);
            if (::sched_setaffinity(0, sizeof(cpu_set_t), &cpuset) == 0) return;
        }
        std::fprintf(stderr, "proactive MoE: could not pin I/O worker to CPU %d\n", core);
#endif
    }

    void update_observed_read_ms(double ms) noexcept {
        if (ms <= 0.0) return;
        if (ewma_read_ms_ <= 0.0) {
            ewma_read_ms_ = ms;
        } else {
            ewma_read_ms_ = 0.85 * ewma_read_ms_ + 0.15 * ms;
        }
    }

    double estimate_single_read_ms() const noexcept {
        if (ewma_read_ms_ > 0.0) return ewma_read_ms_;
        // Default UFS 4.0 4.0 GB/s estimate
        return 0.045 + (static_cast<double>(expert_bytes_) / 4.0e9) * 1e3;
    }

    ProactiveEngineConfig cfg_;
    std::shared_ptr<IBlockReader> reader_;
    size_t expert_bytes_ = 0;
    int effective_prefetch_topk_ = 3;

    LookaheadRouterPredictor predictor_;
    ColdExpertCache cold_cache_;
    struct HotWeights {
        const uint8_t * gate = nullptr;
        const uint8_t * up = nullptr;
        const uint8_t * down = nullptr;
    };
    std::vector<HotWeights> hot_weights_;

    mutable std::mutex loc_mu_;
    std::unordered_map<ExpertKey, ExpertDiskLocation, ExpertKeyHash> cold_locs_;

    std::mutex queue_mu_;
    std::condition_variable queue_cv_;
    std::condition_variable idle_cv_;
    std::deque<ExpertKey> prefetch_queue_;
    bool worker_busy_ = false;
    std::atomic<bool> stopped_{false};
    std::thread worker_;

    mutable std::mutex stats_mu_;
    ProactiveStats stats_{};
    double ewma_read_ms_ = 0.0;
};

} // namespace tarkh::proactive

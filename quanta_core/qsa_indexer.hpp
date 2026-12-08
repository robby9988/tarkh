#pragma once

// ============================================================================
// Qwen4 Native Sparse Attention (QSA) Block Indexer & Top-K Selector
// Target: 16K - 128K long context on Snapdragon 8 Elite (SM8750-AB).
//
// Alignment with quanta_core/qwen4exp.hpp (10 full/sparse attention layers):
//   - n_head = 16, n_head_kv = 2, n_head_dim = 256, GQA = 8 (4Q/1K micro-tiles).
//   - Block summary keys: fixed block_size (default 4 tokens/block), INT8
//     quantized mean-pooled key summary (260 B/block -> 2.08 MiB @ 32K ctx,
//     fits in SM8750 12 MB L2!).
//   - Zero-overhead passthrough when seq_len <= dense_threshold (2048).
//   - When seq_len > 2048: selects Top-512 blocks (<= 2048 active tokens),
//     strictly preserving leading Attention Sink blocks + trailing Local
//     sliding window blocks, capping long-context attention bandwidth at O(1).
// ============================================================================

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace qc {
namespace onchip {

struct QsaConfig {
    int n_kv_heads = 2;          // Qwen4-35B-A3B full-attn KV heads
    int head_dim = 256;          // Qwen4-35B-A3B attention head_dim
    int block_size = 4;          // tokens per block (configurable: 4, 8, 16)
    int dense_threshold = 2048;  // seq_len <= 2048 -> zero-overhead dense passthrough
    int top_k_blocks = 512;      // max active blocks (512 * 4 = 2048 active tokens)
    int sink_blocks = 16;        // mandatory leading Attention Sink blocks (64 tokens)
    int local_blocks = 64;       // mandatory trailing Local window blocks (256 tokens)
    int max_ctx = 131072;        // up to 128K context
};

// Caller-owned reusable scratch buffer -> ZERO heap allocations in decode loop
struct QsaWorkspace {
    struct ScoredBlock {
        float score;
        int32_t block_id;
    };
    std::vector<ScoredBlock> scored;
    std::vector<int8_t> q_i8;
    std::vector<float> q_scale;
};

// Output of QSA block selection
struct QsaSelection {
    bool is_dense_passthrough = true;
    int seq_len = 0;
    int block_size = 4;
    int active_tokens = 0;
    std::vector<int32_t> selected_blocks; // sorted ascending when !is_dense_passthrough
};

namespace detail {

inline float quantize_vec_i8(const float * __restrict src, int8_t * __restrict dst, int dim) noexcept {
    float amax = 0.0f;
    for (int i = 0; i < dim; ++i) {
        const float v = std::fabs(src[i]);
        if (v > amax) amax = v;
    }
    if (amax < 1e-12f) {
        std::memset(dst, 0, static_cast<size_t>(dim));
        return 0.0f;
    }
    const float inv = 127.0f / amax;
    for (int i = 0; i < dim; ++i) {
        const int q = static_cast<int>(std::lrintf(src[i] * inv));
        dst[i] = static_cast<int8_t>(std::clamp(q, -127, 127));
    }
    return amax / 127.0f;
}

// 4Q x 1K INT8 dot product (ARM64 SDOT fast path + portable scalar fallback)
inline void dot_4q_1k_i8(int dim,
                         const int8_t * __restrict k_blk,
                         const int8_t * __restrict q0,
                         const int8_t * __restrict q1,
                         const int8_t * __restrict q2,
                         const int8_t * __restrict q3,
                         int n_q,
                         int32_t out_dots[4]) noexcept {
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    int32x4_t a0 = vdupq_n_s32(0);
    int32x4_t a1 = vdupq_n_s32(0);
    int32x4_t a2 = vdupq_n_s32(0);
    int32x4_t a3 = vdupq_n_s32(0);
    int i = 0;
    for (; i + 15 < dim; i += 16) {
        const int8x16_t kv = vld1q_s8(k_blk + i);
        a0 = vdotq_s32(a0, kv, vld1q_s8(q0 + i));
        if (n_q > 1) a1 = vdotq_s32(a1, kv, vld1q_s8(q1 + i));
        if (n_q > 2) a2 = vdotq_s32(a2, kv, vld1q_s8(q2 + i));
        if (n_q > 3) a3 = vdotq_s32(a3, kv, vld1q_s8(q3 + i));
    }
    int32_t d0 = vaddvq_s32(a0);
    int32_t d1 = vaddvq_s32(a1);
    int32_t d2 = vaddvq_s32(a2);
    int32_t d3 = vaddvq_s32(a3);
    for (; i < dim; ++i) {
        const int32_t kv = k_blk[i];
        d0 += kv * q0[i];
        if (n_q > 1) d1 += kv * q1[i];
        if (n_q > 2) d2 += kv * q2[i];
        if (n_q > 3) d3 += kv * q3[i];
    }
    out_dots[0] = d0;
    out_dots[1] = d1;
    out_dots[2] = d2;
    out_dots[3] = d3;
#else
    int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
    if (n_q == 4) {
        for (int i = 0; i < dim; ++i) {
            const int32_t kv = k_blk[i];
            d0 += kv * q0[i];
            d1 += kv * q1[i];
            d2 += kv * q2[i];
            d3 += kv * q3[i];
        }
    } else {
        for (int i = 0; i < dim; ++i) {
            const int32_t kv = k_blk[i];
            d0 += kv * q0[i];
            if (n_q > 1) d1 += kv * q1[i];
            if (n_q > 2) d2 += kv * q2[i];
        }
    }
    out_dots[0] = d0;
    out_dots[1] = d1;
    out_dots[2] = d2;
    out_dots[3] = d3;
#endif
}

} // namespace detail

class QsaBlockIndexer {
public:
    QsaBlockIndexer() = default;
    explicit QsaBlockIndexer(const QsaConfig & cfg) { init(cfg); }

    void init(const QsaConfig & cfg) {
        cfg_ = cfg;
        max_blocks_ = (cfg_.max_ctx + cfg_.block_size - 1) / cfg_.block_size;
        const size_t total_blocks = static_cast<size_t>(cfg_.n_kv_heads) * max_blocks_;
        summary_k_i8_.assign(total_blocks * static_cast<size_t>(cfg_.head_dim), 0);
        summary_k_scale_.assign(total_blocks, 0.0f);
        partial_sum_.assign(static_cast<size_t>(cfg_.n_kv_heads) * cfg_.head_dim, 0.0f);
        partial_count_.assign(static_cast<size_t>(cfg_.n_kv_heads), 0);
        n_committed_blocks_.assign(static_cast<size_t>(cfg_.n_kv_heads), 0);
    }

    void reset() {
        std::fill(summary_k_scale_.begin(), summary_k_scale_.end(), 0.0f);
        std::fill(partial_sum_.begin(), partial_sum_.end(), 0.0f);
        std::fill(partial_count_.begin(), partial_count_.end(), 0);
        std::fill(n_committed_blocks_.begin(), n_committed_blocks_.end(), 0);
    }

    const QsaConfig & config() const noexcept { return cfg_; }

    // Append one token's post-RoPE key vector for kv_head at sequence position `pos`.
    // Updates the running block mean; commits quantized INT8 summary key at block boundary.
    void append_key(int kv_head, int pos, const float * __restrict kh) noexcept {
        const int dim = cfg_.head_dim;
        const int bs = cfg_.block_size;
        const int blk_id = pos / bs;
        const int in_blk = pos % bs;
        if (blk_id >= max_blocks_) return;

        float * acc = partial_sum_.data() + static_cast<size_t>(kv_head) * dim;
        if (in_blk == 0) {
            std::memcpy(acc, kh, static_cast<size_t>(dim) * sizeof(float));
            partial_count_[kv_head] = 1;
        } else {
            for (int i = 0; i < dim; ++i) acc[i] += kh[i];
            partial_count_[kv_head] = in_blk + 1;
        }

        if (in_blk == bs - 1) {
            const float inv = 1.0f / static_cast<float>(bs);
            for (int i = 0; i < dim; ++i) acc[i] *= inv;
            const size_t slot = static_cast<size_t>(kv_head) * max_blocks_ + static_cast<size_t>(blk_id);
            summary_k_scale_[slot] = detail::quantize_vec_i8(
                acc, summary_k_i8_.data() + slot * static_cast<size_t>(dim), dim);
            if (blk_id + 1 > n_committed_blocks_[kv_head]) {
                n_committed_blocks_[kv_head] = blk_id + 1;
            }
            partial_count_[kv_head] = 0;
        }
    }

    // Batch-append a contiguous block of keys (faster for prefill / benchmarks)
    void set_block_summary(int kv_head, int blk_id, const float * __restrict mean_k) noexcept {
        if (blk_id < 0 || blk_id >= max_blocks_) return;
        const int dim = cfg_.head_dim;
        const size_t slot = static_cast<size_t>(kv_head) * max_blocks_ + static_cast<size_t>(blk_id);
        summary_k_scale_[slot] = detail::quantize_vec_i8(
            mean_k, summary_k_i8_.data() + slot * static_cast<size_t>(dim), dim);
        if (blk_id + 1 > n_committed_blocks_[kv_head]) {
            n_committed_blocks_[kv_head] = blk_id + 1;
        }
    }

    // Select active blocks for a 4Q/1K MQA group (n_q in [1, 4], q_group has stride q_stride or head_dim).
    // - seq_len <= dense_threshold: zero-overhead passthrough (O(1), no scoring).
    // - seq_len > dense_threshold: Top-K blocks with mandatory Sink + Local retention.
    void select_blocks(int kv_head,
                       int seq_len,
                       const float * __restrict q_group,
                       int n_q,
                       QsaWorkspace & ws,
                       QsaSelection & out,
                       int q_stride = 0) const {
        out.seq_len = seq_len;
        out.block_size = cfg_.block_size;

        if (seq_len <= cfg_.dense_threshold) {
            out.is_dense_passthrough = true;
            out.active_tokens = seq_len;
            out.selected_blocks.clear();
            return;
        }

        const int bs = cfg_.block_size;
        const int total_blocks = (seq_len + bs - 1) / bs;
        if (total_blocks <= cfg_.top_k_blocks) {
            out.is_dense_passthrough = true;
            out.active_tokens = seq_len;
            out.selected_blocks.clear();
            return;
        }

        out.is_dense_passthrough = false;
        const int dim = cfg_.head_dim;
        const int nq = std::clamp(n_q, 1, 4);

        // 1. Quantize the 1..4 query vectors once into workspace
        const int qs = (q_stride > 0) ? q_stride : dim;
        ws.q_i8.resize(static_cast<size_t>(4) * dim);
        ws.q_scale.resize(4);
        for (int r = 0; r < nq; ++r) {
            ws.q_scale[r] = detail::quantize_vec_i8(
                q_group + static_cast<size_t>(r) * qs,
                ws.q_i8.data() + static_cast<size_t>(r) * dim,
                dim);
        }
        const int8_t * q0 = ws.q_i8.data() + 0 * dim;
        const int8_t * q1 = ws.q_i8.data() + 1 * dim;
        const int8_t * q2 = ws.q_i8.data() + 2 * dim;
        const int8_t * q3 = ws.q_i8.data() + 3 * dim;

        // 2. Partition into Sink [0, sink_end), Middle [sink_end, local_start), Local [local_start, total_blocks)
        const int sink_budget = std::min(cfg_.sink_blocks, cfg_.top_k_blocks);
        const int local_budget = std::min(cfg_.local_blocks, std::max(0, cfg_.top_k_blocks - sink_budget));
        const int sink_end = std::min(sink_budget, total_blocks);
        const int local_start = std::max(sink_end, total_blocks - local_budget);
        const int n_fixed = sink_end + (total_blocks - local_start);
        const int k_mid = std::max(0, cfg_.top_k_blocks - n_fixed);
        const int n_mid = std::max(0, local_start - sink_end);

        // 3. Score middle candidate blocks via 4Q/1K MQA max-over-group dot product
        const size_t head_base = static_cast<size_t>(kv_head) * max_blocks_;
        const int8_t * k_base = summary_k_i8_.data() + head_base * static_cast<size_t>(dim);
        const float * ks_base = summary_k_scale_.data() + head_base;

        ws.scored.resize(static_cast<size_t>(n_mid));
        for (int idx = 0; idx < n_mid; ++idx) {
            const int blk = sink_end + idx;
            const float ks = ks_base[blk];
            if (ks == 0.0f) {
                ws.scored[idx] = {-1e30f, blk};
                continue;
            }
            int32_t dots[4];
            detail::dot_4q_1k_i8(dim, k_base + static_cast<size_t>(blk) * dim, q0, q1, q2, q3, nq, dots);
            float best = static_cast<float>(dots[0]) * ws.q_scale[0];
            for (int r = 1; r < nq; ++r) {
                const float s = static_cast<float>(dots[r]) * ws.q_scale[r];
                if (s > best) best = s;
            }
            ws.scored[idx] = {best * ks, blk};
        }

        // 4. O(N) partial selection of top k_mid middle blocks
        const int take_mid = std::min(k_mid, n_mid);
        if (take_mid > 0 && take_mid < n_mid) {
            std::nth_element(
                ws.scored.begin(),
                ws.scored.begin() + take_mid,
                ws.scored.end(),
                [](const QsaWorkspace::ScoredBlock & a, const QsaWorkspace::ScoredBlock & b) {
                    return a.score > b.score;
                });
        }

        // 5. Assemble Sink + Top-K Mid + Local, sorted ascending for sequential KV streaming
        out.selected_blocks.clear();
        out.selected_blocks.reserve(static_cast<size_t>(n_fixed + take_mid));
        for (int b = 0; b < sink_end; ++b) out.selected_blocks.push_back(b);
        for (int i = 0; i < take_mid; ++i) out.selected_blocks.push_back(ws.scored[i].block_id);
        for (int b = local_start; b < total_blocks; ++b) out.selected_blocks.push_back(b);

        // Sort only the middle slice (Sink is already [0, sink_end), Local is already [local_start, total_blocks))
        std::sort(out.selected_blocks.begin() + sink_end,
                  out.selected_blocks.begin() + sink_end + take_mid);

        // Compute exact active token count (last block may be partial)
        int tokens = 0;
        for (int32_t b : out.selected_blocks) {
            const int t_start = b * bs;
            const int t_end = std::min(t_start + bs, seq_len);
            tokens += (t_end - t_start);
        }
        out.active_tokens = tokens;
    }

    size_t summary_memory_bytes() const noexcept {
        return summary_k_i8_.size() * sizeof(int8_t) + summary_k_scale_.size() * sizeof(float);
    }

private:
    QsaConfig cfg_;
    int max_blocks_ = 0;
    std::vector<int8_t> summary_k_i8_;    // [n_kv_heads, max_blocks, head_dim]
    std::vector<float> summary_k_scale_;  // [n_kv_heads, max_blocks]
    std::vector<float> partial_sum_;      // [n_kv_heads, head_dim]
    std::vector<int> partial_count_;      // [n_kv_heads]
    std::vector<int> n_committed_blocks_; // [n_kv_heads]
};

} // namespace onchip
} // namespace qc

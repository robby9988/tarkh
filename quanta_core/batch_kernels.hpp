#pragma once

#include "kernels.hpp"
#include "pool.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#if defined(__linux__)
#include <sched.h>
#endif

namespace qc {

// SM8750 (no L3, dual 12 MB L2 + 8 MB SLC): non-temporal streaming prefetch for
// single-step / small-batch decode weights (prfm pldl1strm) avoids evicting
// DeltaNet states and KV cache, while preserving temporal pldl1keep for activations
// and large prefill batches.
#ifndef QC_STREAMING_WEIGHT_PREFETCH
#define QC_STREAMING_WEIGHT_PREFETCH 1
#endif

inline std::atomic<bool> & streaming_weight_prefetch_flag() {
    static std::atomic<bool> flag{QC_STREAMING_WEIGHT_PREFETCH != 0};
    return flag;
}
inline bool streaming_weight_prefetch_enabled() {
    return streaming_weight_prefetch_flag().load(std::memory_order_relaxed);
}
inline void set_streaming_weight_prefetch(bool enable) {
    streaming_weight_prefetch_flag().store(enable, std::memory_order_relaxed);
}
inline void prefetch_weight_decode(const void * p, bool use_strm) {
    if (use_strm) prefetch_strm(p);
    else          prefetch_l1(p);
}

#if defined(__linux__)
// Set by the CLI before inference. Pin after begin_active() wakes the workers,
// since ThreadPool reapplies its normal affinity when leaving idle.
struct InferenceCpuAffinity {
    std::vector<int> cpus;
    cpu_set_t available{};

    static InferenceCpuAffinity & selected() {
        static InferenceCpuAffinity selection;
        return selection;
    }
};
#endif

inline void begin_cpu_inference(ThreadPool & pool) {
    pool.begin_active();
#if defined(__linux__)
    auto & selection = InferenceCpuAffinity::selected();
    if (!selection.cpus.empty()) {
        pool.run([](void * ctx, int tid, int) {
            const auto & affinity = *static_cast<const InferenceCpuAffinity *>(ctx);
            pin_current_thread(affinity.cpus[static_cast<size_t>(tid) % affinity.cpus.size()], &affinity.available);
        }, &selection);
    }
#endif
}

// Compact FP16 x FP32 matvec for optional --router-fp16 (2x lower DRAM bandwidth than FP32)
inline void matvec_f16_f32(const uint16_t * __restrict w_f16, int cols,
                           int r0, int r1, const float * __restrict x_f32,
                           float * __restrict dst) {
    const bool strm = streaming_weight_prefetch_enabled();
    for (int r = r0; r < r1; ++r) {
        const uint16_t * row = w_f16 + static_cast<size_t>(r) * cols;
        if (r + 2 < r1) prefetch_weight_decode(w_f16 + static_cast<size_t>(r + 2) * cols, strm);
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
        float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0), a2 = vdupq_n_f32(0), a3 = vdupq_n_f32(0);
        int i = 0;
        for (; i + 15 < cols; i += 16) {
            if (i + 64 < cols) prefetch_weight_decode(row + i + 64, strm);
            float16x8_t h0 = vreinterpretq_f16_u16(vld1q_u16(row + i));
            float16x8_t h1 = vreinterpretq_f16_u16(vld1q_u16(row + i + 8));
            a0 = vfmaq_f32(a0, vcvt_f32_f16(vget_low_f16(h0)),  vld1q_f32(x_f32 + i +  0));
            a1 = vfmaq_f32(a1, vcvt_f32_f16(vget_high_f16(h0)), vld1q_f32(x_f32 + i +  4));
            a2 = vfmaq_f32(a2, vcvt_f32_f16(vget_low_f16(h1)),  vld1q_f32(x_f32 + i +  8));
            a3 = vfmaq_f32(a3, vcvt_f32_f16(vget_high_f16(h1)), vld1q_f32(x_f32 + i + 12));
        }
        float sum = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
        for (; i < cols; ++i) sum += fp16_to_fp32(row[i]) * x_f32[i];
        dst[r] = sum;
#else
        float sum = 0.0f;
        for (int i = 0; i < cols; ++i) sum += fp16_to_fp32(row[i]) * x_f32[i];
        dst[r] = sum;
#endif
    }
}

// ============================================================================
// Multi-Token Batched NEON GEMM Kernels (4 rows x up to 4 tokens per micro-tile)
// Reads & unpacks each weight block ONCE across 4 tokens -> 4x DRAM + unpack savings!
// ============================================================================

#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)

// 4 rows x B (1..4) tokens PackedQ4_0 x PreQ8_0_32: ZERO redundant sum(y)/fp16 + ARMv8.6 i8mm SMMLA for B==4!
inline void dot_packed_q4_0_pre_4r_bn(int nb, int B, float * const * dsts, int row_off,
                                      const TileQ4_0_4r * __restrict t,
                                      const PreQ8_0_32 * const * pys,
                                      bool strm_w = true) {
    const uint8x16_t m4b = vdupq_n_u8(0x0F);

#if defined(__ARM_FEATURE_MATMUL_INT8)
    if (B >= 3) {
        const PreQ8_0_32 * py3 = (B == 4) ? pys[3] : pys[2];
        float32x4_t acc0 = vdupq_n_f32(0), acc1 = vdupq_n_f32(0);
        float32x4_t acc2 = vdupq_n_f32(0), acc3 = vdupq_n_f32(0);
        auto pack2_lo = [](int8x16_t a, int8x16_t b) -> int8x16_t {
            return vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
        };
        auto pack2_hi = [](int8x16_t a, int8x16_t b) -> int8x16_t {
            return vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
        };

        for (int i = 0; i < nb; ++i) {
            if (i + 6 < nb) prefetch_weight_decode(t + i + 6, strm_w);
            const float32x4_t vd = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(t[i].d)));

            const uint8x16_t q0 = vld1q_u8(t[i].qs +  0);
            const uint8x16_t q1 = vld1q_u8(t[i].qs + 16);
            const uint8x16_t q2 = vld1q_u8(t[i].qs + 32);
            const uint8x16_t q3 = vld1q_u8(t[i].qs + 48);
            const int8x16_t w0l = vreinterpretq_s8_u8(vandq_u8(q0, m4b));
            const int8x16_t w0h = vreinterpretq_s8_u8(vshrq_n_u8(q0, 4));
            const int8x16_t w1l = vreinterpretq_s8_u8(vandq_u8(q1, m4b));
            const int8x16_t w1h = vreinterpretq_s8_u8(vshrq_n_u8(q1, 4));
            const int8x16_t w2l = vreinterpretq_s8_u8(vandq_u8(q2, m4b));
            const int8x16_t w2h = vreinterpretq_s8_u8(vshrq_n_u8(q2, 4));
            const int8x16_t w3l = vreinterpretq_s8_u8(vandq_u8(q3, m4b));
            const int8x16_t w3h = vreinterpretq_s8_u8(vshrq_n_u8(q3, 4));

            const int8x16_t a01_l0 = pack2_lo(w0l, w1l), a01_l1 = pack2_hi(w0l, w1l);
            const int8x16_t a01_h0 = pack2_lo(w0h, w1h), a01_h1 = pack2_hi(w0h, w1h);
            const int8x16_t a23_l0 = pack2_lo(w2l, w3l), a23_l1 = pack2_hi(w2l, w3l);
            const int8x16_t a23_h0 = pack2_lo(w2h, w3h), a23_h1 = pack2_hi(w2h, w3h);

            const int8x16_t y0l = vld1q_s8(pys[0][i].qs), y0h = vld1q_s8(pys[0][i].qs + 16);
            const int8x16_t y1l = vld1q_s8(pys[1][i].qs), y1h = vld1q_s8(pys[1][i].qs + 16);
            const int8x16_t y2l = vld1q_s8(pys[2][i].qs), y2h = vld1q_s8(pys[2][i].qs + 16);
            const int8x16_t y3l = vld1q_s8(py3[i].qs),    y3h = vld1q_s8(py3[i].qs + 16);

            const int8x16_t b01_l0 = pack2_lo(y0l, y1l), b01_l1 = pack2_hi(y0l, y1l);
            const int8x16_t b01_h0 = pack2_lo(y0h, y1h), b01_h1 = pack2_hi(y0h, y1h);
            const int8x16_t b23_l0 = pack2_lo(y2l, y3l), b23_l1 = pack2_hi(y2l, y3l);
            const int8x16_t b23_h0 = pack2_lo(y2h, y3h), b23_h1 = pack2_hi(y2h, y3h);

            int32x4_t c01_01 = vmmlaq_s32(vdupq_n_s32(0), a01_l0, b01_l0);
            c01_01 = vmmlaq_s32(c01_01, a01_l1, b01_l1);
            c01_01 = vmmlaq_s32(c01_01, a01_h0, b01_h0);
            c01_01 = vmmlaq_s32(c01_01, a01_h1, b01_h1);

            int32x4_t c23_01 = vmmlaq_s32(vdupq_n_s32(0), a23_l0, b01_l0);
            c23_01 = vmmlaq_s32(c23_01, a23_l1, b01_l1);
            c23_01 = vmmlaq_s32(c23_01, a23_h0, b01_h0);
            c23_01 = vmmlaq_s32(c23_01, a23_h1, b01_h1);

            int32x4_t c01_23 = vmmlaq_s32(vdupq_n_s32(0), a01_l0, b23_l0);
            c01_23 = vmmlaq_s32(c01_23, a01_l1, b23_l1);
            c01_23 = vmmlaq_s32(c01_23, a01_h0, b23_h0);
            c01_23 = vmmlaq_s32(c01_23, a01_h1, b23_h1);

            int32x4_t c23_23 = vmmlaq_s32(vdupq_n_s32(0), a23_l0, b23_l0);
            c23_23 = vmmlaq_s32(c23_23, a23_l1, b23_l1);
            c23_23 = vmmlaq_s32(c23_23, a23_h0, b23_h0);
            c23_23 = vmmlaq_s32(c23_23, a23_h1, b23_h1);

            const int32x4_t s_b0 = vsubq_s32(vuzp1q_s32(c01_01, c23_01), vdupq_n_s32(pys[0][i].sum8));
            const int32x4_t s_b1 = vsubq_s32(vuzp2q_s32(c01_01, c23_01), vdupq_n_s32(pys[1][i].sum8));
            const int32x4_t s_b2 = vsubq_s32(vuzp1q_s32(c01_23, c23_23), vdupq_n_s32(pys[2][i].sum8));

            acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(s_b0), vmulq_n_f32(vd, pys[0][i].dy));
            acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(s_b1), vmulq_n_f32(vd, pys[1][i].dy));
            acc2 = vfmaq_f32(acc2, vcvtq_f32_s32(s_b2), vmulq_n_f32(vd, pys[2][i].dy));
            if (B == 4) {
                const int32x4_t s_b3 = vsubq_s32(vuzp2q_s32(c01_23, c23_23), vdupq_n_s32(py3[i].sum8));
                acc3 = vfmaq_f32(acc3, vcvtq_f32_s32(s_b3), vmulq_n_f32(vd, py3[i].dy));
            }
        }
        vst1q_f32(dsts[0] + row_off, acc0);
        vst1q_f32(dsts[1] + row_off, acc1);
        vst1q_f32(dsts[2] + row_off, acc2);
        if (B == 4) vst1q_f32(dsts[3] + row_off, acc3);
        return;
    } else if (B == 2) {
        float32x4_t acc0 = vdupq_n_f32(0), acc1 = vdupq_n_f32(0);
        auto pack2_lo = [](int8x16_t a, int8x16_t b) -> int8x16_t {
            return vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
        };
        auto pack2_hi = [](int8x16_t a, int8x16_t b) -> int8x16_t {
            return vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
        };
        for (int i = 0; i < nb; ++i) {
            if (i + 6 < nb) prefetch_weight_decode(t + i + 6, strm_w);
            const float32x4_t vd = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(t[i].d)));
            const uint8x16_t q0 = vld1q_u8(t[i].qs +  0);
            const uint8x16_t q1 = vld1q_u8(t[i].qs + 16);
            const uint8x16_t q2 = vld1q_u8(t[i].qs + 32);
            const uint8x16_t q3 = vld1q_u8(t[i].qs + 48);
            const int8x16_t w0l = vreinterpretq_s8_u8(vandq_u8(q0, m4b));
            const int8x16_t w0h = vreinterpretq_s8_u8(vshrq_n_u8(q0, 4));
            const int8x16_t w1l = vreinterpretq_s8_u8(vandq_u8(q1, m4b));
            const int8x16_t w1h = vreinterpretq_s8_u8(vshrq_n_u8(q1, 4));
            const int8x16_t w2l = vreinterpretq_s8_u8(vandq_u8(q2, m4b));
            const int8x16_t w2h = vreinterpretq_s8_u8(vshrq_n_u8(q2, 4));
            const int8x16_t w3l = vreinterpretq_s8_u8(vandq_u8(q3, m4b));
            const int8x16_t w3h = vreinterpretq_s8_u8(vshrq_n_u8(q3, 4));

            const int8x16_t y0l = vld1q_s8(pys[0][i].qs), y0h = vld1q_s8(pys[0][i].qs + 16);
            const int8x16_t y1l = vld1q_s8(pys[1][i].qs), y1h = vld1q_s8(pys[1][i].qs + 16);
            const int8x16_t b01_l0 = pack2_lo(y0l, y1l), b01_l1 = pack2_hi(y0l, y1l);
            const int8x16_t b01_h0 = pack2_lo(y0h, y1h), b01_h1 = pack2_hi(y0h, y1h);

            int32x4_t c01 = vmmlaq_s32(vdupq_n_s32(0), pack2_lo(w0l, w1l), b01_l0);
            c01 = vmmlaq_s32(c01, pack2_hi(w0l, w1l), b01_l1);
            c01 = vmmlaq_s32(c01, pack2_lo(w0h, w1h), b01_h0);
            c01 = vmmlaq_s32(c01, pack2_hi(w0h, w1h), b01_h1);

            int32x4_t c23 = vmmlaq_s32(vdupq_n_s32(0), pack2_lo(w2l, w3l), b01_l0);
            c23 = vmmlaq_s32(c23, pack2_hi(w2l, w3l), b01_l1);
            c23 = vmmlaq_s32(c23, pack2_lo(w2h, w3h), b01_h0);
            c23 = vmmlaq_s32(c23, pack2_hi(w2h, w3h), b01_h1);

            const int32x4_t s_b0 = vsubq_s32(vuzp1q_s32(c01, c23), vdupq_n_s32(pys[0][i].sum8));
            const int32x4_t s_b1 = vsubq_s32(vuzp2q_s32(c01, c23), vdupq_n_s32(pys[1][i].sum8));
            acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(s_b0), vmulq_n_f32(vd, pys[0][i].dy));
            acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(s_b1), vmulq_n_f32(vd, pys[1][i].dy));
        }
        vst1q_f32(dsts[0] + row_off, acc0);
        vst1q_f32(dsts[1] + row_off, acc1);
        return;
    }
#endif

    float32x4_t acc[4] = { vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0) };
    for (int i = 0; i < nb; ++i) {
        if (i + 6 < nb) prefetch_weight_decode(t + i + 6, strm_w);
        const float32x4_t vd = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(t[i].d)));
        const uint8x16_t q0 = vld1q_u8(t[i].qs +  0);
        const uint8x16_t q1 = vld1q_u8(t[i].qs + 16);
        const uint8x16_t q2 = vld1q_u8(t[i].qs + 32);
        const uint8x16_t q3 = vld1q_u8(t[i].qs + 48);

        const int8x16_t w0l = vreinterpretq_s8_u8(vandq_u8(q0, m4b));
        const int8x16_t w0h = vreinterpretq_s8_u8(vshrq_n_u8(q0, 4));
        const int8x16_t w1l = vreinterpretq_s8_u8(vandq_u8(q1, m4b));
        const int8x16_t w1h = vreinterpretq_s8_u8(vshrq_n_u8(q1, 4));
        const int8x16_t w2l = vreinterpretq_s8_u8(vandq_u8(q2, m4b));
        const int8x16_t w2h = vreinterpretq_s8_u8(vshrq_n_u8(q2, 4));
        const int8x16_t w3l = vreinterpretq_s8_u8(vandq_u8(q3, m4b));
        const int8x16_t w3h = vreinterpretq_s8_u8(vshrq_n_u8(q3, 4));

        for (int b = 0; b < B; ++b) {
            const int8x16_t yl = vld1q_s8(pys[b][i].qs);
            const int8x16_t yh = vld1q_s8(pys[b][i].qs + 16);
            const int32x4_t p0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0l, yl), w0h, yh);
            const int32x4_t p1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w1l, yl), w1h, yh);
            const int32x4_t p2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w2l, yl), w2h, yh);
            const int32x4_t p3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w3l, yl), w3h, yh);
            const int32x4_t s4 = vsubq_s32(vpaddq_s32(vpaddq_s32(p0, p1), vpaddq_s32(p2, p3)), vdupq_n_s32(pys[b][i].sum8));
            acc[b] = vfmaq_f32(acc[b], vcvtq_f32_s32(s4), vmulq_n_f32(vd, pys[b][i].dy));
        }
    }
    for (int b = 0; b < B; ++b) {
        vst1q_f32(dsts[b] + row_off, acc[b]);
    }
}

// 4 rows x B (1..4) tokens PackedQ4_0 x Q8_0: unpacks TileQ4_0_4r ONCE for all B tokens!
// Uses ARMv8.6 i8mm (SMMLA: 2x8 x 8x2 = 32 MACs/instr, 0 horizontal adds!) for B==4 + algebraic zero-offset!
inline void dot_packed_q4_0_q8_0_4r_bn(int nb, int B, float * const * dsts, int row_off,
                                       const TileQ4_0_4r * __restrict t,
                                       const BlockQ8_0 * const * ys,
                                       bool strm_w = true) {
    const uint8x16_t m4b  = vdupq_n_u8(0x0F);
    const int8x16_t  ones = vdupq_n_s8(1);

#if defined(__ARM_FEATURE_MATMUL_INT8)
    if (B == 4) {
        // Store 4x4 float accumulators as [row0..3] for each token b0..3
        float32x4_t acc0 = vdupq_n_f32(0), acc1 = vdupq_n_f32(0);
        float32x4_t acc2 = vdupq_n_f32(0), acc3 = vdupq_n_f32(0);

        auto pack2_lo = [](int8x16_t a, int8x16_t b) -> int8x16_t {
            return vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
        };
        auto pack2_hi = [](int8x16_t a, int8x16_t b) -> int8x16_t {
            return vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
        };

        for (int i = 0; i < nb; ++i) {
            if (i + 6 < nb) prefetch_weight_decode(t + i + 6, strm_w);
            const float32x4_t vd = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(t[i].d)));

            // Unpack 4 weight rows (0..15 unsigned in int8, ZERO vsubq_s8!)
            const uint8x16_t q0 = vld1q_u8(t[i].qs +  0);
            const uint8x16_t q1 = vld1q_u8(t[i].qs + 16);
            const uint8x16_t q2 = vld1q_u8(t[i].qs + 32);
            const uint8x16_t q3 = vld1q_u8(t[i].qs + 48);
            const int8x16_t w0l = vreinterpretq_s8_u8(vandq_u8(q0, m4b));
            const int8x16_t w0h = vreinterpretq_s8_u8(vshrq_n_u8(q0, 4));
            const int8x16_t w1l = vreinterpretq_s8_u8(vandq_u8(q1, m4b));
            const int8x16_t w1h = vreinterpretq_s8_u8(vshrq_n_u8(q1, 4));
            const int8x16_t w2l = vreinterpretq_s8_u8(vandq_u8(q2, m4b));
            const int8x16_t w2h = vreinterpretq_s8_u8(vshrq_n_u8(q2, 4));
            const int8x16_t w3l = vreinterpretq_s8_u8(vandq_u8(q3, m4b));
            const int8x16_t w3h = vreinterpretq_s8_u8(vshrq_n_u8(q3, 4));

            // Pack 2x8 weight panels for SMMLA
            const int8x16_t a01_l0 = pack2_lo(w0l, w1l), a01_l1 = pack2_hi(w0l, w1l);
            const int8x16_t a01_h0 = pack2_lo(w0h, w1h), a01_h1 = pack2_hi(w0h, w1h);
            const int8x16_t a23_l0 = pack2_lo(w2l, w3l), a23_l1 = pack2_hi(w2l, w3l);
            const int8x16_t a23_h0 = pack2_lo(w2h, w3h), a23_h1 = pack2_hi(w2h, w3h);

            // Load 4 tokens & compute 8 * sum(y) per token
            const int8x16_t y0l = vld1q_s8(ys[0][i].qs), y0h = vld1q_s8(ys[0][i].qs + 16);
            const int8x16_t y1l = vld1q_s8(ys[1][i].qs), y1h = vld1q_s8(ys[1][i].qs + 16);
            const int8x16_t y2l = vld1q_s8(ys[2][i].qs), y2h = vld1q_s8(ys[2][i].qs + 16);
            const int8x16_t y3l = vld1q_s8(ys[3][i].qs), y3h = vld1q_s8(ys[3][i].qs + 16);

            const int32_t sy0 = vaddvq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), ones, y0l), ones, y0h)) << 3;
            const int32_t sy1 = vaddvq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), ones, y1l), ones, y1h)) << 3;
            const int32_t sy2 = vaddvq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), ones, y2l), ones, y2h)) << 3;
            const int32_t sy3 = vaddvq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), ones, y3l), ones, y3h)) << 3;

            // Pack 2x8 activation panels for SMMLA
            const int8x16_t b01_l0 = pack2_lo(y0l, y1l), b01_l1 = pack2_hi(y0l, y1l);
            const int8x16_t b01_h0 = pack2_lo(y0h, y1h), b01_h1 = pack2_hi(y0h, y1h);
            const int8x16_t b23_l0 = pack2_lo(y2l, y3l), b23_l1 = pack2_hi(y2l, y3l);
            const int8x16_t b23_h0 = pack2_lo(y2h, y3h), b23_h1 = pack2_hi(y2h, y3h);

            // 16 SMMLA instructions = 512 int8 MACs, ZERO horizontal vpaddq!
            int32x4_t c01_01 = vmmlaq_s32(vdupq_n_s32(0), a01_l0, b01_l0);
            c01_01 = vmmlaq_s32(c01_01, a01_l1, b01_l1);
            c01_01 = vmmlaq_s32(c01_01, a01_h0, b01_h0);
            c01_01 = vmmlaq_s32(c01_01, a01_h1, b01_h1);

            int32x4_t c23_01 = vmmlaq_s32(vdupq_n_s32(0), a23_l0, b01_l0);
            c23_01 = vmmlaq_s32(c23_01, a23_l1, b01_l1);
            c23_01 = vmmlaq_s32(c23_01, a23_h0, b01_h0);
            c23_01 = vmmlaq_s32(c23_01, a23_h1, b01_h1);

            int32x4_t c01_23 = vmmlaq_s32(vdupq_n_s32(0), a01_l0, b23_l0);
            c01_23 = vmmlaq_s32(c01_23, a01_l1, b23_l1);
            c01_23 = vmmlaq_s32(c01_23, a01_h0, b23_h0);
            c01_23 = vmmlaq_s32(c01_23, a01_h1, b23_h1);

            int32x4_t c23_23 = vmmlaq_s32(vdupq_n_s32(0), a23_l0, b23_l0);
            c23_23 = vmmlaq_s32(c23_23, a23_l1, b23_l1);
            c23_23 = vmmlaq_s32(c23_23, a23_h0, b23_h0);
            c23_23 = vmmlaq_s32(c23_23, a23_h1, b23_h1);

            // De-interleave [r0b0, r0b1, r1b0, r1b1] & [r2b0, r2b1, r3b0, r3b1] -> per-token [r0, r1, r2, r3]
            const int32x4_t s_b0 = vsubq_s32(vuzp1q_s32(c01_01, c23_01), vdupq_n_s32(sy0));
            const int32x4_t s_b1 = vsubq_s32(vuzp2q_s32(c01_01, c23_01), vdupq_n_s32(sy1));
            const int32x4_t s_b2 = vsubq_s32(vuzp1q_s32(c01_23, c23_23), vdupq_n_s32(sy2));
            const int32x4_t s_b3 = vsubq_s32(vuzp2q_s32(c01_23, c23_23), vdupq_n_s32(sy3));

            acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(s_b0), vmulq_n_f32(vd, fp16_to_fp32(ys[0][i].d)));
            acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(s_b1), vmulq_n_f32(vd, fp16_to_fp32(ys[1][i].d)));
            acc2 = vfmaq_f32(acc2, vcvtq_f32_s32(s_b2), vmulq_n_f32(vd, fp16_to_fp32(ys[2][i].d)));
            acc3 = vfmaq_f32(acc3, vcvtq_f32_s32(s_b3), vmulq_n_f32(vd, fp16_to_fp32(ys[3][i].d)));
        }
        vst1q_f32(dsts[0] + row_off, acc0);
        vst1q_f32(dsts[1] + row_off, acc1);
        vst1q_f32(dsts[2] + row_off, acc2);
        vst1q_f32(dsts[3] + row_off, acc3);
        return;
    }
#endif

    // Generic B=1..3 fallback (algebraic zero-offset SDOT!)
    float32x4_t acc[4] = { vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0) };
    for (int i = 0; i < nb; ++i) {
        if (i + 6 < nb) prefetch_weight_decode(t + i + 6, strm_w);
        const float32x4_t vd = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(t[i].d)));
        const uint8x16_t q0 = vld1q_u8(t[i].qs +  0);
        const uint8x16_t q1 = vld1q_u8(t[i].qs + 16);
        const uint8x16_t q2 = vld1q_u8(t[i].qs + 32);
        const uint8x16_t q3 = vld1q_u8(t[i].qs + 48);

        const int8x16_t w0l = vreinterpretq_s8_u8(vandq_u8(q0, m4b));
        const int8x16_t w0h = vreinterpretq_s8_u8(vshrq_n_u8(q0, 4));
        const int8x16_t w1l = vreinterpretq_s8_u8(vandq_u8(q1, m4b));
        const int8x16_t w1h = vreinterpretq_s8_u8(vshrq_n_u8(q1, 4));
        const int8x16_t w2l = vreinterpretq_s8_u8(vandq_u8(q2, m4b));
        const int8x16_t w2h = vreinterpretq_s8_u8(vshrq_n_u8(q2, 4));
        const int8x16_t w3l = vreinterpretq_s8_u8(vandq_u8(q3, m4b));
        const int8x16_t w3h = vreinterpretq_s8_u8(vshrq_n_u8(q3, 4));

        for (int b = 0; b < B; ++b) {
            const int8x16_t yl = vld1q_s8(ys[b][i].qs);
            const int8x16_t yh = vld1q_s8(ys[b][i].qs + 16);
            const int32_t sy = vaddvq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), ones, yl), ones, yh)) << 3;
            const int32x4_t p0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w0l, yl), w0h, yh);
            const int32x4_t p1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w1l, yl), w1h, yh);
            const int32x4_t p2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w2l, yl), w2h, yh);
            const int32x4_t p3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w3l, yl), w3h, yh);
            const int32x4_t s4 = vsubq_s32(vpaddq_s32(vpaddq_s32(p0, p1), vpaddq_s32(p2, p3)), vdupq_n_s32(sy));
            acc[b] = vfmaq_f32(acc[b], vcvtq_f32_s32(s4), vmulq_n_f32(vd, fp16_to_fp32(ys[b][i].d)));
        }
    }
    for (int b = 0; b < B; ++b) {
        vst1q_f32(dsts[b] + row_off, acc[b]);
    }
}

// 4 rows x B (1..4) tokens Q2_0 x PreQ8_0_64: unpacks each row's 2-bit planes ONCE + ARMv8.6 i8mm SMMLA (22-reg spill-free!)
template <bool Sym = false>
inline void dot_q2_0_pre_4r_bn(int n, int B, float * const * dsts, int row_off,
                               const void * vx0, const void * vx1,
                               const void * vx2, const void * vx3,
                               const PreQ8_0_64 * const * pys,
                               bool strm_w = true) {
    const BlockQ2_0 * xs[4] = {
        static_cast<const BlockQ2_0 *>(vx0), static_cast<const BlockQ2_0 *>(vx1),
        static_cast<const BlockQ2_0 *>(vx2), static_cast<const BlockQ2_0 *>(vx3)
    };
    const int nb = n / 64;
    const uint8x16_t m3 = vdupq_n_u8(3);

#if defined(__ARM_FEATURE_MATMUL_INT8)
    auto finish_smmla = [](int32x4_t u, int32_t ysum) -> int32x4_t {
        if constexpr (Sym) return vsubq_s32(vshlq_n_s32(u, 1), vdupq_n_s32(ysum * 3));
        else               return vsubq_s32(u, vdupq_n_s32(ysum));
    };
    if (B >= 3) {
        const PreQ8_0_64 * py3 = (B == 4) ? pys[3] : pys[2];
        float32x4_t acc0 = vdupq_n_f32(0), acc1 = vdupq_n_f32(0);
        float32x4_t acc2 = vdupq_n_f32(0), acc3 = vdupq_n_f32(0);
        auto pack2_lo = [](int8x16_t a, int8x16_t b) -> int8x16_t {
            return vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
        };
        auto pack2_hi = [](int8x16_t a, int8x16_t b) -> int8x16_t {
            return vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
        };

        for (int i = 0; i < nb; ++i) {
            if ((i & 3) == 0 && i + 8 < nb) {
                prefetch_weight_decode(xs[0] + i + 8, strm_w); prefetch_weight_decode(xs[1] + i + 8, strm_w);
                prefetch_weight_decode(xs[2] + i + 8, strm_w); prefetch_weight_decode(xs[3] + i + 8, strm_w);
            }
            const uint16_t hd[4] = { xs[0][i].d, xs[1][i].d, xs[2][i].d, xs[3][i].d };
            const float32x4_t vd = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(hd)));

            const uint8x16_t r0 = vld1q_u8(xs[0][i].qs);
            const uint8x16_t r1 = vld1q_u8(xs[1][i].qs);
            const uint8x16_t r2 = vld1q_u8(xs[2][i].qs);
            const uint8x16_t r3 = vld1q_u8(xs[3][i].qs);

            // Process lo (first 32 weights) then hi (second 32 weights) reusing 4 accumulators (22 NEON regs -> 0 stack spills!)
            auto run_half = [&](bool is_hi) {
                int32x4_t c01_01 = vdupq_n_s32(0), c23_01 = vdupq_n_s32(0);
                int32x4_t c01_23 = vdupq_n_s32(0), c23_23 = vdupq_n_s32(0);
                auto acc_p = [&](int8x16_t w0, int8x16_t w1, int8x16_t w2, int8x16_t w3, int p) {
                    const int8x16_t y0 = vld1q_s8(pys[0][i].y[p]);
                    const int8x16_t y1 = vld1q_s8(pys[1][i].y[p]);
                    const int8x16_t y2 = vld1q_s8(pys[2][i].y[p]);
                    const int8x16_t y3 = vld1q_s8(py3[i].y[p]);
                    const int8x16_t a01 = is_hi ? pack2_hi(w0, w1) : pack2_lo(w0, w1);
                    const int8x16_t a23 = is_hi ? pack2_hi(w2, w3) : pack2_lo(w2, w3);
                    const int8x16_t b01 = is_hi ? pack2_hi(y0, y1) : pack2_lo(y0, y1);
                    const int8x16_t b23 = is_hi ? pack2_hi(y2, y3) : pack2_lo(y2, y3);
                    c01_01 = vmmlaq_s32(c01_01, a01, b01);
                    c23_01 = vmmlaq_s32(c23_01, a23, b01);
                    c01_23 = vmmlaq_s32(c01_23, a01, b23);
                    c23_23 = vmmlaq_s32(c23_23, a23, b23);
                };
                acc_p(vreinterpretq_s8_u8(vandq_u8(r0, m3)), vreinterpretq_s8_u8(vandq_u8(r1, m3)),
                      vreinterpretq_s8_u8(vandq_u8(r2, m3)), vreinterpretq_s8_u8(vandq_u8(r3, m3)), 0);
                acc_p(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r0, 2), m3)), vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r1, 2), m3)),
                      vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r2, 2), m3)), vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r3, 2), m3)), 1);
                acc_p(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r0, 4), m3)), vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r1, 4), m3)),
                      vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r2, 4), m3)), vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r3, 4), m3)), 2);
                acc_p(vreinterpretq_s8_u8(vshrq_n_u8(r0, 6)), vreinterpretq_s8_u8(vshrq_n_u8(r1, 6)),
                      vreinterpretq_s8_u8(vshrq_n_u8(r2, 6)), vreinterpretq_s8_u8(vshrq_n_u8(r3, 6)), 3);
                const int h = is_hi ? 1 : 0;
                acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(finish_smmla(vuzp1q_s32(c01_01, c23_01), pys[0][i].ysum_pair[h])), vmulq_n_f32(vd, pys[0][i].dy_pair[h]));
                acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(finish_smmla(vuzp2q_s32(c01_01, c23_01), pys[1][i].ysum_pair[h])), vmulq_n_f32(vd, pys[1][i].dy_pair[h]));
                acc2 = vfmaq_f32(acc2, vcvtq_f32_s32(finish_smmla(vuzp1q_s32(c01_23, c23_23), pys[2][i].ysum_pair[h])), vmulq_n_f32(vd, pys[2][i].dy_pair[h]));
                if (B == 4) {
                    acc3 = vfmaq_f32(acc3, vcvtq_f32_s32(finish_smmla(vuzp2q_s32(c01_23, c23_23), py3[i].ysum_pair[h])), vmulq_n_f32(vd, py3[i].dy_pair[h]));
                }
            };
            run_half(false);
            run_half(true);
        }
        vst1q_f32(dsts[0] + row_off, acc0);
        vst1q_f32(dsts[1] + row_off, acc1);
        vst1q_f32(dsts[2] + row_off, acc2);
        if (B == 4) vst1q_f32(dsts[3] + row_off, acc3);
        return;
    } else if (B == 2) {
        float32x4_t acc0 = vdupq_n_f32(0), acc1 = vdupq_n_f32(0);
        auto pack2_lo = [](int8x16_t a, int8x16_t b) -> int8x16_t {
            return vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
        };
        auto pack2_hi = [](int8x16_t a, int8x16_t b) -> int8x16_t {
            return vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
        };
        for (int i = 0; i < nb; ++i) {
            if ((i & 3) == 0 && i + 8 < nb) {
                prefetch_weight_decode(xs[0] + i + 8, strm_w); prefetch_weight_decode(xs[1] + i + 8, strm_w);
                prefetch_weight_decode(xs[2] + i + 8, strm_w); prefetch_weight_decode(xs[3] + i + 8, strm_w);
            }
            const uint16_t hd[4] = { xs[0][i].d, xs[1][i].d, xs[2][i].d, xs[3][i].d };
            const float32x4_t vd = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(hd)));
            const uint8x16_t r0 = vld1q_u8(xs[0][i].qs);
            const uint8x16_t r1 = vld1q_u8(xs[1][i].qs);
            const uint8x16_t r2 = vld1q_u8(xs[2][i].qs);
            const uint8x16_t r3 = vld1q_u8(xs[3][i].qs);

            int32x4_t c01_lo = vdupq_n_s32(0), c23_lo = vdupq_n_s32(0);
            int32x4_t c01_hi = vdupq_n_s32(0), c23_hi = vdupq_n_s32(0);
            auto acc_plane = [&](int8x16_t w0, int8x16_t w1, int8x16_t w2, int8x16_t w3, int p) {
                const int8x16_t y0 = vld1q_s8(pys[0][i].y[p]);
                const int8x16_t y1 = vld1q_s8(pys[1][i].y[p]);
                const int8x16_t b_lo = pack2_lo(y0, y1);
                const int8x16_t b_hi = pack2_hi(y0, y1);
                c01_lo = vmmlaq_s32(c01_lo, pack2_lo(w0, w1), b_lo);
                c23_lo = vmmlaq_s32(c23_lo, pack2_lo(w2, w3), b_lo);
                c01_hi = vmmlaq_s32(c01_hi, pack2_hi(w0, w1), b_hi);
                c23_hi = vmmlaq_s32(c23_hi, pack2_hi(w2, w3), b_hi);
            };
            acc_plane(vreinterpretq_s8_u8(vandq_u8(r0, m3)), vreinterpretq_s8_u8(vandq_u8(r1, m3)),
                      vreinterpretq_s8_u8(vandq_u8(r2, m3)), vreinterpretq_s8_u8(vandq_u8(r3, m3)), 0);
            acc_plane(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r0, 2), m3)), vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r1, 2), m3)),
                      vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r2, 2), m3)), vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r3, 2), m3)), 1);
            acc_plane(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r0, 4), m3)), vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r1, 4), m3)),
                      vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r2, 4), m3)), vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r3, 4), m3)), 2);
            acc_plane(vreinterpretq_s8_u8(vshrq_n_u8(r0, 6)), vreinterpretq_s8_u8(vshrq_n_u8(r1, 6)),
                      vreinterpretq_s8_u8(vshrq_n_u8(r2, 6)), vreinterpretq_s8_u8(vshrq_n_u8(r3, 6)), 3);

            acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(finish_smmla(vuzp1q_s32(c01_lo, c23_lo), pys[0][i].ysum_pair[0])), vmulq_n_f32(vd, pys[0][i].dy_pair[0]));
            acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(finish_smmla(vuzp1q_s32(c01_hi, c23_hi), pys[0][i].ysum_pair[1])), vmulq_n_f32(vd, pys[0][i].dy_pair[1]));
            acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(finish_smmla(vuzp2q_s32(c01_lo, c23_lo), pys[1][i].ysum_pair[0])), vmulq_n_f32(vd, pys[1][i].dy_pair[0]));
            acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(finish_smmla(vuzp2q_s32(c01_hi, c23_hi), pys[1][i].ysum_pair[1])), vmulq_n_f32(vd, pys[1][i].dy_pair[1]));
        }
        vst1q_f32(dsts[0] + row_off, acc0);
        vst1q_f32(dsts[1] + row_off, acc1);
        return;
    }
#endif

    float32x4_t a01[4] = { vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0) };
    float32x4_t a23[4] = { vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0) };

    for (int i = 0; i < nb; ++i) {
        if ((i & 3) == 0 && i + 8 < nb) {
            prefetch_weight_decode(xs[0] + i + 8, strm_w); prefetch_weight_decode(xs[1] + i + 8, strm_w);
            prefetch_weight_decode(xs[2] + i + 8, strm_w); prefetch_weight_decode(xs[3] + i + 8, strm_w);
        }
        const uint16_t hd[4] = { xs[0][i].d, xs[1][i].d, xs[2][i].d, xs[3][i].d };
        const float32x4_t vd = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(hd)));
        const float32x4_t vd01 = vzip1q_f32(vd, vd);
        const float32x4_t vd23 = vzip2q_f32(vd, vd);

        int32x4_t p_row[4][4]; // [row 0..3][tok b]
        for (int r = 0; r < 4; ++r) {
            const uint8x16_t raw = vld1q_u8(xs[r][i].qs);
            const int8x16_t w0 = vreinterpretq_s8_u8(vandq_u8(raw, m3));
            const int8x16_t w1 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(raw, 2), m3));
            const int8x16_t w2 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(raw, 4), m3));
            const int8x16_t w3 = vreinterpretq_s8_u8(vshrq_n_u8(raw, 6));
            for (int b = 0; b < B; ++b) {
                const PreQ8_0_64 & py = pys[b][i];
                int32x4_t p = vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(py.y[0]));
                p = vdotq_s32(p, w1, vld1q_s8(py.y[1]));
                p = vdotq_s32(p, w2, vld1q_s8(py.y[2]));
                p_row[r][b] = vdotq_s32(p, w3, vld1q_s8(py.y[3]));
            }
        }
        for (int b = 0; b < B; ++b) {
            const int32x4_t ysp = vld1q_s32(pys[b][i].ysum_pair);
            const int32x4_t yoff = Sym ? vaddq_s32(ysp, vshlq_n_s32(ysp, 1)) : ysp;
            const float32x4_t dyp = vld1q_f32(pys[b][i].dy_pair);
            const int32x4_t s01 = vpaddq_s32(p_row[0][b], p_row[1][b]);
            const int32x4_t s23 = vpaddq_s32(p_row[2][b], p_row[3][b]);
            const int32x4_t p01 = Sym ? vsubq_s32(vshlq_n_s32(s01, 1), yoff) : vsubq_s32(s01, yoff);
            const int32x4_t p23 = Sym ? vsubq_s32(vshlq_n_s32(s23, 1), yoff) : vsubq_s32(s23, yoff);
            a01[b] = vfmaq_f32(a01[b], vcvtq_f32_s32(p01), vmulq_f32(vd01, dyp));
            a23[b] = vfmaq_f32(a23[b], vcvtq_f32_s32(p23), vmulq_f32(vd23, dyp));
        }
    }
    for (int b = 0; b < B; ++b) {
        vst1q_f32(dsts[b] + row_off, vpaddq_f32(a01[b], a23[b]));
    }
}

// 4 rows x B (1..4) tokens PackedQ2_0 x PreQ8_0_64 (ARMv8.6 i8mm SMMLA 22-reg spill-free!)
template <bool Sym = false>
inline void dot_packed_q2_0_pre_4r_bn(int nb, int B, float * const * dsts, int row_off,
                                      const TileQ4_0_4r * __restrict t,
                                      const PreQ8_0_64 * const * pys,
                                      bool strm_w = true) {
    const uint8x16_t m3 = vdupq_n_u8(3);

#if defined(__ARM_FEATURE_MATMUL_INT8)
    auto finish_smmla = [](int32x4_t u, int32_t ysum) -> int32x4_t {
        if constexpr (Sym) return vsubq_s32(vshlq_n_s32(u, 1), vdupq_n_s32(ysum * 3));
        else               return vsubq_s32(u, vdupq_n_s32(ysum));
    };
    if (B >= 3) {
        const PreQ8_0_64 * py3 = (B == 4) ? pys[3] : pys[2];
        float32x4_t acc0 = vdupq_n_f32(0), acc1 = vdupq_n_f32(0);
        float32x4_t acc2 = vdupq_n_f32(0), acc3 = vdupq_n_f32(0);
        auto pack2_lo = [](int8x16_t a, int8x16_t b) -> int8x16_t {
            return vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
        };
        auto pack2_hi = [](int8x16_t a, int8x16_t b) -> int8x16_t {
            return vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
        };

        for (int i = 0; i < nb; ++i) {
            if (i + 6 < nb) prefetch_weight_decode(t + i + 6, strm_w);
            const float32x4_t vd = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(t[i].d)));
            const uint8x16_t r0 = vld1q_u8(t[i].qs +  0);
            const uint8x16_t r1 = vld1q_u8(t[i].qs + 16);
            const uint8x16_t r2 = vld1q_u8(t[i].qs + 32);
            const uint8x16_t r3 = vld1q_u8(t[i].qs + 48);

            auto run_half = [&](bool is_hi) {
                int32x4_t c01_01 = vdupq_n_s32(0), c23_01 = vdupq_n_s32(0);
                int32x4_t c01_23 = vdupq_n_s32(0), c23_23 = vdupq_n_s32(0);
                auto acc_p = [&](int8x16_t w0, int8x16_t w1, int8x16_t w2, int8x16_t w3, int p) {
                    const int8x16_t y0 = vld1q_s8(pys[0][i].y[p]);
                    const int8x16_t y1 = vld1q_s8(pys[1][i].y[p]);
                    const int8x16_t y2 = vld1q_s8(pys[2][i].y[p]);
                    const int8x16_t y3 = vld1q_s8(py3[i].y[p]);
                    const int8x16_t a01 = is_hi ? pack2_hi(w0, w1) : pack2_lo(w0, w1);
                    const int8x16_t a23 = is_hi ? pack2_hi(w2, w3) : pack2_lo(w2, w3);
                    const int8x16_t b01 = is_hi ? pack2_hi(y0, y1) : pack2_lo(y0, y1);
                    const int8x16_t b23 = is_hi ? pack2_hi(y2, y3) : pack2_lo(y2, y3);
                    c01_01 = vmmlaq_s32(c01_01, a01, b01);
                    c23_01 = vmmlaq_s32(c23_01, a23, b01);
                    c01_23 = vmmlaq_s32(c01_23, a01, b23);
                    c23_23 = vmmlaq_s32(c23_23, a23, b23);
                };
                acc_p(vreinterpretq_s8_u8(vandq_u8(r0, m3)), vreinterpretq_s8_u8(vandq_u8(r1, m3)),
                      vreinterpretq_s8_u8(vandq_u8(r2, m3)), vreinterpretq_s8_u8(vandq_u8(r3, m3)), 0);
                acc_p(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r0, 2), m3)), vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r1, 2), m3)),
                      vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r2, 2), m3)), vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r3, 2), m3)), 1);
                acc_p(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r0, 4), m3)), vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r1, 4), m3)),
                      vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r2, 4), m3)), vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r3, 4), m3)), 2);
                acc_p(vreinterpretq_s8_u8(vshrq_n_u8(r0, 6)), vreinterpretq_s8_u8(vshrq_n_u8(r1, 6)),
                      vreinterpretq_s8_u8(vshrq_n_u8(r2, 6)), vreinterpretq_s8_u8(vshrq_n_u8(r3, 6)), 3);
                const int h = is_hi ? 1 : 0;
                acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(finish_smmla(vuzp1q_s32(c01_01, c23_01), pys[0][i].ysum_pair[h])), vmulq_n_f32(vd, pys[0][i].dy_pair[h]));
                acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(finish_smmla(vuzp2q_s32(c01_01, c23_01), pys[1][i].ysum_pair[h])), vmulq_n_f32(vd, pys[1][i].dy_pair[h]));
                acc2 = vfmaq_f32(acc2, vcvtq_f32_s32(finish_smmla(vuzp1q_s32(c01_23, c23_23), pys[2][i].ysum_pair[h])), vmulq_n_f32(vd, pys[2][i].dy_pair[h]));
                if (B == 4) {
                    acc3 = vfmaq_f32(acc3, vcvtq_f32_s32(finish_smmla(vuzp2q_s32(c01_23, c23_23), py3[i].ysum_pair[h])), vmulq_n_f32(vd, py3[i].dy_pair[h]));
                }
            };
            run_half(false);
            run_half(true);
        }
        vst1q_f32(dsts[0] + row_off, acc0);
        vst1q_f32(dsts[1] + row_off, acc1);
        vst1q_f32(dsts[2] + row_off, acc2);
        if (B == 4) vst1q_f32(dsts[3] + row_off, acc3);
        return;
    } else if (B == 2) {
        float32x4_t acc0 = vdupq_n_f32(0), acc1 = vdupq_n_f32(0);
        auto pack2_lo = [](int8x16_t a, int8x16_t b) -> int8x16_t {
            return vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
        };
        auto pack2_hi = [](int8x16_t a, int8x16_t b) -> int8x16_t {
            return vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
        };
        for (int i = 0; i < nb; ++i) {
            if (i + 6 < nb) prefetch_weight_decode(t + i + 6, strm_w);
            const float32x4_t vd = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(t[i].d)));
            const uint8x16_t r0 = vld1q_u8(t[i].qs +  0);
            const uint8x16_t r1 = vld1q_u8(t[i].qs + 16);
            const uint8x16_t r2 = vld1q_u8(t[i].qs + 32);
            const uint8x16_t r3 = vld1q_u8(t[i].qs + 48);

            int32x4_t c01_lo = vdupq_n_s32(0), c23_lo = vdupq_n_s32(0);
            int32x4_t c01_hi = vdupq_n_s32(0), c23_hi = vdupq_n_s32(0);
            auto acc_plane = [&](int8x16_t w0, int8x16_t w1, int8x16_t w2, int8x16_t w3, int p) {
                const int8x16_t y0 = vld1q_s8(pys[0][i].y[p]);
                const int8x16_t y1 = vld1q_s8(pys[1][i].y[p]);
                const int8x16_t b_lo = pack2_lo(y0, y1);
                const int8x16_t b_hi = pack2_hi(y0, y1);
                c01_lo = vmmlaq_s32(c01_lo, pack2_lo(w0, w1), b_lo);
                c23_lo = vmmlaq_s32(c23_lo, pack2_lo(w2, w3), b_lo);
                c01_hi = vmmlaq_s32(c01_hi, pack2_hi(w0, w1), b_hi);
                c23_hi = vmmlaq_s32(c23_hi, pack2_hi(w2, w3), b_hi);
            };
            acc_plane(vreinterpretq_s8_u8(vandq_u8(r0, m3)), vreinterpretq_s8_u8(vandq_u8(r1, m3)),
                      vreinterpretq_s8_u8(vandq_u8(r2, m3)), vreinterpretq_s8_u8(vandq_u8(r3, m3)), 0);
            acc_plane(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r0, 2), m3)), vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r1, 2), m3)),
                      vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r2, 2), m3)), vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r3, 2), m3)), 1);
            acc_plane(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r0, 4), m3)), vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r1, 4), m3)),
                      vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r2, 4), m3)), vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(r3, 4), m3)), 2);
            acc_plane(vreinterpretq_s8_u8(vshrq_n_u8(r0, 6)), vreinterpretq_s8_u8(vshrq_n_u8(r1, 6)),
                      vreinterpretq_s8_u8(vshrq_n_u8(r2, 6)), vreinterpretq_s8_u8(vshrq_n_u8(r3, 6)), 3);

            acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(finish_smmla(vuzp1q_s32(c01_lo, c23_lo), pys[0][i].ysum_pair[0])), vmulq_n_f32(vd, pys[0][i].dy_pair[0]));
            acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(finish_smmla(vuzp1q_s32(c01_hi, c23_hi), pys[0][i].ysum_pair[1])), vmulq_n_f32(vd, pys[0][i].dy_pair[1]));
            acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(finish_smmla(vuzp2q_s32(c01_lo, c23_lo), pys[1][i].ysum_pair[0])), vmulq_n_f32(vd, pys[1][i].dy_pair[0]));
            acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(finish_smmla(vuzp2q_s32(c01_hi, c23_hi), pys[1][i].ysum_pair[1])), vmulq_n_f32(vd, pys[1][i].dy_pair[1]));
        }
        vst1q_f32(dsts[0] + row_off, acc0);
        vst1q_f32(dsts[1] + row_off, acc1);
        return;
    }
#endif

    float32x4_t a01[4] = { vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0) };
    float32x4_t a23[4] = { vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0) };

    for (int i = 0; i < nb; ++i) {
        if (i + 6 < nb) prefetch_weight_decode(t + i + 6, strm_w);
        const float32x4_t vd = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(t[i].d)));
        const float32x4_t vd01 = vzip1q_f32(vd, vd);
        const float32x4_t vd23 = vzip2q_f32(vd, vd);

        int32x4_t p_row[4][4];
        for (int r = 0; r < 4; ++r) {
            const uint8x16_t raw = vld1q_u8(t[i].qs + r * 16);
            const int8x16_t w0 = vreinterpretq_s8_u8(vandq_u8(raw, m3));
            const int8x16_t w1 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(raw, 2), m3));
            const int8x16_t w2 = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(raw, 4), m3));
            const int8x16_t w3 = vreinterpretq_s8_u8(vshrq_n_u8(raw, 6));
            for (int b = 0; b < B; ++b) {
                const PreQ8_0_64 & py = pys[b][i];
                int32x4_t p = vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(py.y[0]));
                p = vdotq_s32(p, w1, vld1q_s8(py.y[1]));
                p = vdotq_s32(p, w2, vld1q_s8(py.y[2]));
                p_row[r][b] = vdotq_s32(p, w3, vld1q_s8(py.y[3]));
            }
        }
        for (int b = 0; b < B; ++b) {
            const int32x4_t ysp = vld1q_s32(pys[b][i].ysum_pair);
            const int32x4_t yoff = Sym ? vaddq_s32(ysp, vshlq_n_s32(ysp, 1)) : ysp;
            const float32x4_t dyp = vld1q_f32(pys[b][i].dy_pair);
            const int32x4_t s01 = vpaddq_s32(p_row[0][b], p_row[1][b]);
            const int32x4_t s23 = vpaddq_s32(p_row[2][b], p_row[3][b]);
            const int32x4_t p01 = Sym ? vsubq_s32(vshlq_n_s32(s01, 1), yoff) : vsubq_s32(s01, yoff);
            const int32x4_t p23 = Sym ? vsubq_s32(vshlq_n_s32(s23, 1), yoff) : vsubq_s32(s23, yoff);
            a01[b] = vfmaq_f32(a01[b], vcvtq_f32_s32(p01), vmulq_f32(vd01, dyp));
            a23[b] = vfmaq_f32(a23[b], vcvtq_f32_s32(p23), vmulq_f32(vd23, dyp));
        }
    }
    for (int b = 0; b < B; ++b) {
        vst1q_f32(dsts[b] + row_off, vpaddq_f32(a01[b], a23[b]));
    }
}

#else
inline void dot_packed_q4_0_pre_4r_bn(int nb, int B, float * const * dsts, int row_off,
                                      const TileQ4_0_4r * t, const PreQ8_0_32 * const * pys, bool /*strm_w*/ = true) {
#if defined(__AVX2__) && defined(__FMA__)
    const __m128i m4b = _mm_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    float acc[4][4] = {};
    for (int i = 0; i < nb; ++i) {
        __m256i yv[4];
        for (int b = 0; b < B; ++b) yv[b] = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(pys[b][i].qs));
        for (int r = 0; r < 4; ++r) {
            const float dx = fp16_to_fp32(t[i].d[r]);
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i *>(t[i].qs + r * 16));
            const __m256i q = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(raw, 4), m4b), _mm_and_si128(raw, m4b));
            for (int b = 0; b < B; ++b) {
                const int32_t si = avx2_hsum_epi32(avx2_dot_u8_i8_32(q, yv[b], ones16)) - pys[b][i].sum8;
                acc[b][r] += static_cast<float>(si) * dx * pys[b][i].dy;
            }
        }
    }
    for (int b = 0; b < B; ++b)
        for (int r = 0; r < 4; ++r) dsts[b][row_off + r] = acc[b][r];
#else
    for (int b = 0; b < B; ++b) dot_packed_q4_0_pre_4r(nb, dsts[b] + row_off, t, pys[b]);
#endif
}
inline void dot_packed_q4_0_q8_0_4r_bn(int nb, int B, float * const * dsts, int row_off,
                                       const TileQ4_0_4r * t, const BlockQ8_0 * const * ys,
                                       bool /*strm_w*/ = true) {
    for (int b = 0; b < B; ++b) dot_packed_q4_0_q8_0_4r(nb, dsts[b] + row_off, t, ys[b]);
}
template <bool Sym = false>
inline void dot_q2_0_pre_4r_bn(int n, int B, float * const * dsts, int row_off,
                               const void * vx0, const void * vx1, const void * vx2, const void * vx3,
                               const PreQ8_0_64 * const * pys, bool /*strm_w*/ = true) {
#if defined(__AVX2__) && defined(__FMA__)
    if (B == 1) {
        dot_q2_0_pre_4r<Sym>(n, dsts[0] + row_off, vx0, vx1, vx2, vx3, pys[0]);
        return;
    }
    const BlockQ2_0 * xs[4] = {
        static_cast<const BlockQ2_0 *>(vx0), static_cast<const BlockQ2_0 *>(vx1),
        static_cast<const BlockQ2_0 *>(vx2), static_cast<const BlockQ2_0 *>(vx3)
    };
    const int nb = n / 64;
    const __m128i m3 = _mm_set1_epi8(3);
    const __m128i ones16 = _mm_set1_epi16(1);
    for (int r = 0; r < 4; ++r) {
        const BlockQ2_0 * xr = xs[r];
        float acc[4] = {0, 0, 0, 0};
        for (int i = 0; i < nb; ++i) {
            if ((i & 3) == 0 && i + 8 < nb) _mm_prefetch(reinterpret_cast<const char *>(xr + i + 8), _MM_HINT_T0);
            const float dx = fp16_to_fp32(xr[i].d);
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i *>(xr[i].qs));
            const __m128i w0 = _mm_and_si128(raw, m3);
            const __m128i w1 = _mm_and_si128(_mm_srli_epi16(raw, 2), m3);
            const __m128i w2 = _mm_and_si128(_mm_srli_epi16(raw, 4), m3);
            const __m128i w3 = _mm_and_si128(_mm_srli_epi16(raw, 6), m3);
            for (int b = 0; b < B; ++b) {
                const PreQ8_0_64 & py = pys[b][i];
                const __m128i s16 = _mm_add_epi16(
                    _mm_add_epi16(_mm_maddubs_epi16(w0, _mm_loadu_si128(reinterpret_cast<const __m128i *>(py.y[0]))),
                                  _mm_maddubs_epi16(w1, _mm_loadu_si128(reinterpret_cast<const __m128i *>(py.y[1])))),
                    _mm_add_epi16(_mm_maddubs_epi16(w2, _mm_loadu_si128(reinterpret_cast<const __m128i *>(py.y[2]))),
                                  _mm_maddubs_epi16(w3, _mm_loadu_si128(reinterpret_cast<const __m128i *>(py.y[3])))));
                const __m128i pairs = _mm_hadd_epi32(_mm_madd_epi16(s16, ones16), _mm_setzero_si128());
                const int32_t p01 = _mm_cvtsi128_si32(pairs);
                const int32_t p23 = _mm_extract_epi32(pairs, 1);
                if constexpr (Sym) {
                    acc[b] += static_cast<float>(2 * p01 - 3 * py.ysum_pair[0]) * (dx * py.dy_pair[0])
                            + static_cast<float>(2 * p23 - 3 * py.ysum_pair[1]) * (dx * py.dy_pair[1]);
                } else {
                    acc[b] += static_cast<float>(p01 - py.ysum_pair[0]) * (dx * py.dy_pair[0])
                            + static_cast<float>(p23 - py.ysum_pair[1]) * (dx * py.dy_pair[1]);
                }
            }
        }
        for (int b = 0; b < B; ++b) dsts[b][row_off + r] = acc[b];
    }
#else
    for (int b = 0; b < B; ++b) dot_q2_0_pre_4r<Sym>(n, dsts[b] + row_off, vx0, vx1, vx2, vx3, pys[b]);
#endif
}
template <bool Sym = false>
inline void dot_packed_q2_0_pre_4r_bn(int nb, int B, float * const * dsts, int row_off,
                                      const TileQ4_0_4r * t, const PreQ8_0_64 * const * pys, bool /*strm_w*/ = true) {
#if defined(__AVX2__) && defined(__FMA__)
    if (B == 1) {
        dot_packed_q2_0_pre_4r<Sym>(nb, dsts[0] + row_off, t, pys[0]);
        return;
    }
    const __m128i m3 = _mm_set1_epi8(3);
    const __m128i ones16 = _mm_set1_epi16(1);
    float acc[4][4] = {};
    for (int i = 0; i < nb; ++i) {
        if (i + 6 < nb) _mm_prefetch(reinterpret_cast<const char *>(t + i + 6), _MM_HINT_T0);
        for (int r = 0; r < 4; ++r) {
            const float dx = fp16_to_fp32(t[i].d[r]);
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i *>(t[i].qs + r * 16));
            const __m128i w0 = _mm_and_si128(raw, m3);
            const __m128i w1 = _mm_and_si128(_mm_srli_epi16(raw, 2), m3);
            const __m128i w2 = _mm_and_si128(_mm_srli_epi16(raw, 4), m3);
            const __m128i w3 = _mm_and_si128(_mm_srli_epi16(raw, 6), m3);
            for (int b = 0; b < B; ++b) {
                const PreQ8_0_64 & py = pys[b][i];
                const __m128i s16 = _mm_add_epi16(
                    _mm_add_epi16(_mm_maddubs_epi16(w0, _mm_loadu_si128(reinterpret_cast<const __m128i *>(py.y[0]))),
                                  _mm_maddubs_epi16(w1, _mm_loadu_si128(reinterpret_cast<const __m128i *>(py.y[1])))),
                    _mm_add_epi16(_mm_maddubs_epi16(w2, _mm_loadu_si128(reinterpret_cast<const __m128i *>(py.y[2]))),
                                  _mm_maddubs_epi16(w3, _mm_loadu_si128(reinterpret_cast<const __m128i *>(py.y[3])))));
                const __m128i pairs = _mm_hadd_epi32(_mm_madd_epi16(s16, ones16), _mm_setzero_si128());
                const int32_t p01 = _mm_cvtsi128_si32(pairs);
                const int32_t p23 = _mm_extract_epi32(pairs, 1);
                if constexpr (Sym) {
                    acc[b][r] += static_cast<float>(2 * p01 - 3 * py.ysum_pair[0]) * (dx * py.dy_pair[0])
                               + static_cast<float>(2 * p23 - 3 * py.ysum_pair[1]) * (dx * py.dy_pair[1]);
                } else {
                    acc[b][r] += static_cast<float>(p01 - py.ysum_pair[0]) * (dx * py.dy_pair[0])
                               + static_cast<float>(p23 - py.ysum_pair[1]) * (dx * py.dy_pair[1]);
                }
            }
        }
    }
    for (int b = 0; b < B; ++b)
        for (int r = 0; r < 4; ++r) dsts[b][row_off + r] = acc[b][r];
#else
    for (int b = 0; b < B; ++b) dot_packed_q2_0_pre_4r<Sym>(nb, dsts[b] + row_off, t, pys[b]);
#endif
}
#endif

// ============================================================================
// High-Level Multi-Token Dispatchers (L1D-tiled: stream weights ONCE across all B!)
// ============================================================================

inline void matvec_packed_q4_0_pre_batch(const PackedQ4_0 & m, int r0, int r1,
                                         const PreQ8_0_32 * const * pys, int B, float * const * dsts) {
    if (B == 1) {
        matvec_packed_q4_0_pre(m, r0, r1, pys[0], dsts[0]);
        return;
    }
    const bool strm_w = (B <= 8) && streaming_weight_prefetch_enabled();
    int r = r0;
    for (; r + 3 < r1; r += 4) {
        const TileQ4_0_4r * t = m.tiles + static_cast<size_t>(r / 4) * m.nb;
        for (int b0 = 0; b0 < B; b0 += 4) {
            const int bn = std::min(4, B - b0);
            dot_packed_q4_0_pre_4r_bn(m.nb, bn, dsts + b0, r, t, pys + b0, strm_w);
        }
    }
    if (r < r1) {
        const TileQ4_0_4r * t = m.tiles + static_cast<size_t>(r / 4) * m.nb;
        for (int b0 = 0; b0 < B; b0 += 4) {
            const int bn = std::min(4, B - b0);
            float tmp[4][4];
            float * tptrs[4] = { tmp[0], tmp[1], tmp[2], tmp[3] };
            dot_packed_q4_0_pre_4r_bn(m.nb, bn, tptrs, 0, t, pys + b0, strm_w);
            for (int b = 0; b < bn; ++b)
                for (int j = 0; r + j < r1; ++j) dsts[b0 + b][r + j] = tmp[b][j];
        }
    }
}

// Tile-local variant writing rows [r0..r1) into dsts[b][0..(r1-r0)) with zero UB (used by DFlash2 draft head)
inline void matvec_packed_q4_0_pre_batch_tile(const PackedQ4_0 & m, int r0, int r1,
                                              const PreQ8_0_32 * const * pys, int B, float * const * dsts) {
    const bool strm_w = (B <= 8) && streaming_weight_prefetch_enabled();
    int r = r0;
    if ((r & 3) != 0 && r < r1) {
        const int g = r / 4;
        const int lane0 = r & 3;
        const int take = std::min(4 - lane0, r1 - r);
        const TileQ4_0_4r * t = m.tiles + static_cast<size_t>(g) * m.nb;
        for (int b0 = 0; b0 < B; b0 += 4) {
            const int bn = std::min(4, B - b0);
            float tmp[4][4];
            float * tptrs[4] = { tmp[0], tmp[1], tmp[2], tmp[3] };
            dot_packed_q4_0_pre_4r_bn(m.nb, bn, tptrs, 0, t, pys + b0, strm_w);
            for (int b = 0; b < bn; ++b)
                for (int j = 0; j < take; ++j) dsts[b0 + b][j] = tmp[b][lane0 + j];
        }
        r += take;
    }
    for (; r + 3 < r1; r += 4) {
        const TileQ4_0_4r * t = m.tiles + static_cast<size_t>(r / 4) * m.nb;
        for (int b0 = 0; b0 < B; b0 += 4) {
            const int bn = std::min(4, B - b0);
            dot_packed_q4_0_pre_4r_bn(m.nb, bn, dsts + b0, r - r0, t, pys + b0, strm_w);
        }
    }
    if (r < r1) {
        const TileQ4_0_4r * t = m.tiles + static_cast<size_t>(r / 4) * m.nb;
        for (int b0 = 0; b0 < B; b0 += 4) {
            const int bn = std::min(4, B - b0);
            float tmp[4][4];
            float * tptrs[4] = { tmp[0], tmp[1], tmp[2], tmp[3] };
            dot_packed_q4_0_pre_4r_bn(m.nb, bn, tptrs, 0, t, pys + b0, strm_w);
            for (int b = 0; b < bn; ++b)
                for (int j = 0; r + j < r1; ++j) dsts[b0 + b][(r - r0) + j] = tmp[b][j];
        }
    }
}

inline void matvec_packed_q4_0_batch(const PackedQ4_0 & m, int r0, int r1,
                                     const BlockQ8_0 * const * xs, int B, float * const * dsts) {
    const bool strm_w = (B <= 8) && streaming_weight_prefetch_enabled();
    if (B == 1) {
        matvec_packed_q4_0(m, r0, r1, xs[0], dsts[0]);
        return;
    }
    int r = r0;
    for (; r + 3 < r1; r += 4) {
        const TileQ4_0_4r * t = m.tiles + static_cast<size_t>(r / 4) * m.nb;
        for (int b0 = 0; b0 < B; b0 += 4) {
            const int bn = std::min(4, B - b0);
            dot_packed_q4_0_q8_0_4r_bn(m.nb, bn, dsts + b0, r, t, xs + b0, strm_w);
        }
    }
    if (r < r1) {
        const TileQ4_0_4r * t = m.tiles + static_cast<size_t>(r / 4) * m.nb;
        for (int b0 = 0; b0 < B; b0 += 4) {
            const int bn = std::min(4, B - b0);
            float tmp[4][4];
            float * tptrs[4] = { tmp[0], tmp[1], tmp[2], tmp[3] };
            dot_packed_q4_0_q8_0_4r_bn(m.nb, bn, tptrs, 0, t, xs + b0, strm_w);
            for (int b = 0; b < bn; ++b)
                for (int j = 0; r + j < r1; ++j) dsts[b0 + b][r + j] = tmp[b][j];
        }
    }
}

template <bool Sym>
inline void matvec_packed_q2_0_pre_batch_impl(const PackedQ4_0 & m, int r0, int r1,
                                              const PreQ8_0_64 * const * pys, int B, float * const * dsts) {
    const bool strm_w = (B <= 8) && streaming_weight_prefetch_enabled();
    if (B == 1) {
        matvec_packed_q2_0_pre(m, r0, r1, pys[0], dsts[0], Sym);
        return;
    }
    int r = r0;
    for (; r + 3 < r1; r += 4) {
        const TileQ4_0_4r * t = m.tiles + static_cast<size_t>(r / 4) * m.nb;
        for (int b0 = 0; b0 < B; b0 += 4) {
            const int bn = std::min(4, B - b0);
            dot_packed_q2_0_pre_4r_bn<Sym>(m.nb, bn, dsts + b0, r, t, pys + b0, strm_w);
        }
    }
    if (r < r1) {
        const TileQ4_0_4r * t = m.tiles + static_cast<size_t>(r / 4) * m.nb;
        for (int b0 = 0; b0 < B; b0 += 4) {
            const int bn = std::min(4, B - b0);
            float tmp[4][4];
            float * tptrs[4] = { tmp[0], tmp[1], tmp[2], tmp[3] };
            dot_packed_q2_0_pre_4r_bn<Sym>(m.nb, bn, tptrs, 0, t, pys + b0, strm_w);
            for (int b = 0; b < bn; ++b)
                for (int j = 0; r + j < r1; ++j) dsts[b0 + b][r + j] = tmp[b][j];
        }
    }
}

inline void matvec_packed_q2_0_pre_batch(const PackedQ4_0 & m, int r0, int r1,
                                         const PreQ8_0_64 * const * pys, int B, float * const * dsts,
                                         bool q2_sym = false) {
    if (q2_sym) matvec_packed_q2_0_pre_batch_impl<true>(m, r0, r1, pys, B, dsts);
    else        matvec_packed_q2_0_pre_batch_impl<false>(m, r0, r1, pys, B, dsts);
}

template <bool Sym>
inline void matvec_q2_0_pre_batch_impl(const uint8_t * base, size_t row_stride, int k,
                                       int r0, int r1, const PreQ8_0_64 * const * pys, int B,
                                       float * const * dsts) {
    if (B == 1) {
        matvec_q2_0_pre(base, row_stride, k, r0, r1, pys[0], dsts[0], Sym);
        return;
    }
    const bool strm_w = (B <= 8) && streaming_weight_prefetch_enabled();
    int r = r0;
    for (; r + 3 < r1; r += 4) {
        const uint8_t * p = base + r * row_stride;
        if (r + 7 < r1) {
            prefetch_weight_decode(p + 4 * row_stride, strm_w);
            prefetch_weight_decode(p + 5 * row_stride, strm_w);
            prefetch_weight_decode(p + 6 * row_stride, strm_w);
            prefetch_weight_decode(p + 7 * row_stride, strm_w);
        }
        for (int b0 = 0; b0 < B; b0 += 4) {
            const int bn = std::min(4, B - b0);
            dot_q2_0_pre_4r_bn<Sym>(k, bn, dsts + b0, r, p, p + row_stride, p + 2 * row_stride, p + 3 * row_stride, pys + b0, strm_w);
        }
    }
    if (r < r1) {
        const uint8_t * p0 = base + r * row_stride;
        const uint8_t * p1 = base + std::min(r + 1, r1 - 1) * row_stride;
        const uint8_t * p2 = base + std::min(r + 2, r1 - 1) * row_stride;
        const uint8_t * p3 = base + std::min(r + 3, r1 - 1) * row_stride;
        for (int b0 = 0; b0 < B; b0 += 4) {
            const int bn = std::min(4, B - b0);
            float tmp[4][4];
            float * tptrs[4] = { tmp[0], tmp[1], tmp[2], tmp[3] };
            dot_q2_0_pre_4r_bn<Sym>(k, bn, tptrs, 0, p0, p1, p2, p3, pys + b0, strm_w);
            for (int b = 0; b < bn; ++b)
                for (int j = 0; r + j < r1; ++j) dsts[b0 + b][r + j] = tmp[b][j];
        }
    }
}

inline void matvec_q2_0_pre_batch(const uint8_t * base, size_t row_stride, int k,
                                  int r0, int r1, const PreQ8_0_64 * const * pys, int B,
                                  float * const * dsts, bool q2_sym = false) {
    if (q2_sym) matvec_q2_0_pre_batch_impl<true>(base, row_stride, k, r0, r1, pys, B, dsts);
    else        matvec_q2_0_pre_batch_impl<false>(base, row_stride, k, r0, r1, pys, B, dsts);
}

// Wave 12: Batched 16-Row x B (1..4) Tokens T-MAC g=2 LUT (loads weights ONCE for all B tokens,
// 100% bit-exact parity with single-token dot_tmac_q2_16r!)
inline void dot_tmac_q2_16r_bn(int nb, int B, float * const * dsts, int row_off,
                               const TmacTile16r * __restrict tiles,
                               const TmacLut64 * const * luts) {
    if (B == 1) {
        dot_tmac_q2_16r(nb, dsts[0] + row_off, tiles, luts[0]);
        return;
    }
#if defined(__aarch64__)
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    float32x4_t f0[4], f1[4], f2[4], f3[4];
    for (int b = 0; b < B; ++b) {
        f0[b] = vdupq_n_f32(0); f1[b] = vdupq_n_f32(0);
        f2[b] = vdupq_n_f32(0); f3[b] = vdupq_n_f32(0);
    }
    for (int i = 0; i < nb; ++i) {
        if (i + 3 < nb) {
            prefetch_strm(tiles + i + 3);
            prefetch_strm(reinterpret_cast<const uint8_t *>(tiles + i + 3) + 128);
            prefetch_strm(reinterpret_cast<const uint8_t *>(tiles + i + 3) + 256);
        }
        const TmacTile16r & t = tiles[i];
        const float32x4_t vd0 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(t.d +  0)));
        const float32x4_t vd1 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(t.d +  4)));
        const float32x4_t vd2 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(t.d +  8)));
        const float32x4_t vd3 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(t.d + 12)));

        for (int half = 0; half < 2; ++half) {
            int16x8_t a_lo[4], a_hi[4];
            for (int b = 0; b < B; ++b) { a_lo[b] = vdupq_n_s16(0); a_hi[b] = vdupq_n_s16(0); }
            const uint8_t * qs = t.qs + half * 128;
            const int lbase = half * 16;
            for (int g = 0; g < 8; ++g) {
                const uint8x16_t raw = vld1q_u8(qs + g * 16);
                const uint8x16_t lo = vandq_u8(raw, m0f);
                const uint8x16_t hi = vshrq_n_u8(raw, 4);
                for (int b = 0; b < B; ++b) {
                    const TmacLut64 & L = luts[b][i];
                    const int8x16_t p0 = vqtbl1q_s8(vld1q_s8(L.lut[lbase + 2 * g + 0]), lo);
                    const int8x16_t p1 = vqtbl1q_s8(vld1q_s8(L.lut[lbase + 2 * g + 1]), hi);
                    a_lo[b] = vaddw_s8(vaddw_s8(a_lo[b], vget_low_s8(p0)), vget_low_s8(p1));
                    a_hi[b] = vaddw_high_s8(vaddw_high_s8(a_hi[b], p0), p1);
                }
            }
            for (int b = 0; b < B; ++b) {
                const float sc = luts[b][i].scale[half];
                f0[b] = vfmaq_f32(f0[b], vcvtq_f32_s32(vmovl_s16(vget_low_s16(a_lo[b]))), vmulq_n_f32(vd0, sc));
                f1[b] = vfmaq_f32(f1[b], vcvtq_f32_s32(vmovl_high_s16(a_lo[b])),           vmulq_n_f32(vd1, sc));
                f2[b] = vfmaq_f32(f2[b], vcvtq_f32_s32(vmovl_s16(vget_low_s16(a_hi[b]))), vmulq_n_f32(vd2, sc));
                f3[b] = vfmaq_f32(f3[b], vcvtq_f32_s32(vmovl_high_s16(a_hi[b])),           vmulq_n_f32(vd3, sc));
            }
        }
    }
    for (int b = 0; b < B; ++b) {
        vst1q_f32(dsts[b] + row_off +  0, f0[b]);
        vst1q_f32(dsts[b] + row_off +  4, f1[b]);
        vst1q_f32(dsts[b] + row_off +  8, f2[b]);
        vst1q_f32(dsts[b] + row_off + 12, f3[b]);
    }
#else
    for (int b = 0; b < B; ++b) dot_tmac_q2_16r(nb, dsts[b] + row_off, tiles, luts[b]);
#endif
}

inline void matvec_tmac_q2_batch(const uint8_t * base, int k, int r0, int r1,
                                 const TmacLut64 * const * luts, int B, float * const * dsts) {
    if (B == 1) {
        matvec_tmac_q2(base, k, r0, r1, luts[0], dsts[0]);
        return;
    }
    const int nb = k / 64;
    const auto * tiles = reinterpret_cast<const TmacTile16r *>(base);
    for (int r = r0; r + 15 < r1; r += 16) {
        const TmacTile16r * tg = tiles + static_cast<size_t>(r / 16) * nb;
        for (int b0 = 0; b0 < B; b0 += 4) {
            const int bn = std::min(4, B - b0);
            dot_tmac_q2_16r_bn(nb, bn, dsts + b0, r, tg, luts + b0);
        }
    }
}

// 4 rows x B (1..4) tokens Q8_0 x Q8_0 using ARMv8.6 i8mm SMMLA (reads each Q8_0 weight row ONCE across 4 tokens!)
inline void dot_q8_0_q8_0_4r_bn(int k, int B, float * const * dsts, int row_off,
                                const void * vx0, const void * vx1,
                                const void * vx2, const void * vx3,
                                const BlockQ8_0 * const * ys,
                                [[maybe_unused]] bool strm_w = true) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)
    if (B >= 3) {
        const auto * x0 = static_cast<const BlockQ8_0 *>(vx0);
        const auto * x1 = static_cast<const BlockQ8_0 *>(vx1);
        const auto * x2 = static_cast<const BlockQ8_0 *>(vx2);
        const auto * x3 = static_cast<const BlockQ8_0 *>(vx3);
        const BlockQ8_0 * y3 = (B == 4) ? ys[3] : ys[2];
        const int nb = k / 32;
        float32x4_t acc0 = vdupq_n_f32(0), acc1 = vdupq_n_f32(0);
        float32x4_t acc2 = vdupq_n_f32(0), acc3 = vdupq_n_f32(0);
        auto pack2_lo = [](int8x16_t a, int8x16_t b) -> int8x16_t {
            return vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
        };
        auto pack2_hi = [](int8x16_t a, int8x16_t b) -> int8x16_t {
            return vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
        };
        for (int i = 0; i < nb; ++i) {
            if ((i & 3) == 0 && i + 8 < nb) {
                prefetch_weight_decode(x0 + i + 8, strm_w); prefetch_weight_decode(x1 + i + 8, strm_w);
                prefetch_weight_decode(x2 + i + 8, strm_w); prefetch_weight_decode(x3 + i + 8, strm_w);
            }
            const uint16_t hd[4] = { x0[i].d, x1[i].d, x2[i].d, x3[i].d };
            const float32x4_t vd = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(hd)));

            const int8x16_t w0l = vld1q_s8(x0[i].qs), w0h = vld1q_s8(x0[i].qs + 16);
            const int8x16_t w1l = vld1q_s8(x1[i].qs), w1h = vld1q_s8(x1[i].qs + 16);
            const int8x16_t w2l = vld1q_s8(x2[i].qs), w2h = vld1q_s8(x2[i].qs + 16);
            const int8x16_t w3l = vld1q_s8(x3[i].qs), w3h = vld1q_s8(x3[i].qs + 16);

            const int8x16_t a01_l0 = pack2_lo(w0l, w1l), a01_l1 = pack2_hi(w0l, w1l);
            const int8x16_t a01_h0 = pack2_lo(w0h, w1h), a01_h1 = pack2_hi(w0h, w1h);
            const int8x16_t a23_l0 = pack2_lo(w2l, w3l), a23_l1 = pack2_hi(w2l, w3l);
            const int8x16_t a23_h0 = pack2_lo(w2h, w3h), a23_h1 = pack2_hi(w2h, w3h);

            const int8x16_t y0l = vld1q_s8(ys[0][i].qs), y0h = vld1q_s8(ys[0][i].qs + 16);
            const int8x16_t y1l = vld1q_s8(ys[1][i].qs), y1h = vld1q_s8(ys[1][i].qs + 16);
            const int8x16_t y2l = vld1q_s8(ys[2][i].qs), y2h = vld1q_s8(ys[2][i].qs + 16);
            const int8x16_t y3l = vld1q_s8(y3[i].qs),    y3h = vld1q_s8(y3[i].qs + 16);

            const int8x16_t b01_l0 = pack2_lo(y0l, y1l), b01_l1 = pack2_hi(y0l, y1l);
            const int8x16_t b01_h0 = pack2_lo(y0h, y1h), b01_h1 = pack2_hi(y0h, y1h);
            const int8x16_t b23_l0 = pack2_lo(y2l, y3l), b23_l1 = pack2_hi(y2l, y3l);
            const int8x16_t b23_h0 = pack2_lo(y2h, y3h), b23_h1 = pack2_hi(y2h, y3h);

            int32x4_t c01_01 = vmmlaq_s32(vdupq_n_s32(0), a01_l0, b01_l0);
            c01_01 = vmmlaq_s32(c01_01, a01_l1, b01_l1);
            c01_01 = vmmlaq_s32(c01_01, a01_h0, b01_h0);
            c01_01 = vmmlaq_s32(c01_01, a01_h1, b01_h1);

            int32x4_t c23_01 = vmmlaq_s32(vdupq_n_s32(0), a23_l0, b01_l0);
            c23_01 = vmmlaq_s32(c23_01, a23_l1, b01_l1);
            c23_01 = vmmlaq_s32(c23_01, a23_h0, b01_h0);
            c23_01 = vmmlaq_s32(c23_01, a23_h1, b01_h1);

            int32x4_t c01_23 = vmmlaq_s32(vdupq_n_s32(0), a01_l0, b23_l0);
            c01_23 = vmmlaq_s32(c01_23, a01_l1, b23_l1);
            c01_23 = vmmlaq_s32(c01_23, a01_h0, b23_h0);
            c01_23 = vmmlaq_s32(c01_23, a01_h1, b23_h1);

            int32x4_t c23_23 = vmmlaq_s32(vdupq_n_s32(0), a23_l0, b23_l0);
            c23_23 = vmmlaq_s32(c23_23, a23_l1, b23_l1);
            c23_23 = vmmlaq_s32(c23_23, a23_h0, b23_h0);
            c23_23 = vmmlaq_s32(c23_23, a23_h1, b23_h1);

            acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(vuzp1q_s32(c01_01, c23_01)), vmulq_n_f32(vd, fp16_to_fp32(ys[0][i].d)));
            acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(vuzp2q_s32(c01_01, c23_01)), vmulq_n_f32(vd, fp16_to_fp32(ys[1][i].d)));
            acc2 = vfmaq_f32(acc2, vcvtq_f32_s32(vuzp1q_s32(c01_23, c23_23)), vmulq_n_f32(vd, fp16_to_fp32(ys[2][i].d)));
            if (B == 4) {
                acc3 = vfmaq_f32(acc3, vcvtq_f32_s32(vuzp2q_s32(c01_23, c23_23)), vmulq_n_f32(vd, fp16_to_fp32(y3[i].d)));
            }
        }
        vst1q_f32(dsts[0] + row_off, acc0);
        vst1q_f32(dsts[1] + row_off, acc1);
        vst1q_f32(dsts[2] + row_off, acc2);
        if (B == 4) vst1q_f32(dsts[3] + row_off, acc3);
        return;
    } else if (B == 2) {
        const auto * x0 = static_cast<const BlockQ8_0 *>(vx0);
        const auto * x1 = static_cast<const BlockQ8_0 *>(vx1);
        const auto * x2 = static_cast<const BlockQ8_0 *>(vx2);
        const auto * x3 = static_cast<const BlockQ8_0 *>(vx3);
        const int nb = k / 32;
        float32x4_t acc0 = vdupq_n_f32(0), acc1 = vdupq_n_f32(0);
        auto pack2_lo = [](int8x16_t a, int8x16_t b) -> int8x16_t {
            return vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
        };
        auto pack2_hi = [](int8x16_t a, int8x16_t b) -> int8x16_t {
            return vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
        };
        for (int i = 0; i < nb; ++i) {
            if ((i & 3) == 0 && i + 8 < nb) {
                prefetch_weight_decode(x0 + i + 8, strm_w); prefetch_weight_decode(x1 + i + 8, strm_w);
                prefetch_weight_decode(x2 + i + 8, strm_w); prefetch_weight_decode(x3 + i + 8, strm_w);
            }
            const uint16_t hd[4] = { x0[i].d, x1[i].d, x2[i].d, x3[i].d };
            const float32x4_t vd = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(hd)));
            const int8x16_t w0l = vld1q_s8(x0[i].qs), w0h = vld1q_s8(x0[i].qs + 16);
            const int8x16_t w1l = vld1q_s8(x1[i].qs), w1h = vld1q_s8(x1[i].qs + 16);
            const int8x16_t w2l = vld1q_s8(x2[i].qs), w2h = vld1q_s8(x2[i].qs + 16);
            const int8x16_t w3l = vld1q_s8(x3[i].qs), w3h = vld1q_s8(x3[i].qs + 16);
            const int8x16_t y0l = vld1q_s8(ys[0][i].qs), y0h = vld1q_s8(ys[0][i].qs + 16);
            const int8x16_t y1l = vld1q_s8(ys[1][i].qs), y1h = vld1q_s8(ys[1][i].qs + 16);
            const int8x16_t b01_l0 = pack2_lo(y0l, y1l), b01_l1 = pack2_hi(y0l, y1l);
            const int8x16_t b01_h0 = pack2_lo(y0h, y1h), b01_h1 = pack2_hi(y0h, y1h);

            int32x4_t c01 = vmmlaq_s32(vdupq_n_s32(0), pack2_lo(w0l, w1l), b01_l0);
            c01 = vmmlaq_s32(c01, pack2_hi(w0l, w1l), b01_l1);
            c01 = vmmlaq_s32(c01, pack2_lo(w0h, w1h), b01_h0);
            c01 = vmmlaq_s32(c01, pack2_hi(w0h, w1h), b01_h1);

            int32x4_t c23 = vmmlaq_s32(vdupq_n_s32(0), pack2_lo(w2l, w3l), b01_l0);
            c23 = vmmlaq_s32(c23, pack2_hi(w2l, w3l), b01_l1);
            c23 = vmmlaq_s32(c23, pack2_lo(w2h, w3h), b01_h0);
            c23 = vmmlaq_s32(c23, pack2_hi(w2h, w3h), b01_h1);

            acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(vuzp1q_s32(c01, c23)), vmulq_n_f32(vd, fp16_to_fp32(ys[0][i].d)));
            acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(vuzp2q_s32(c01, c23)), vmulq_n_f32(vd, fp16_to_fp32(ys[1][i].d)));
        }
        vst1q_f32(dsts[0] + row_off, acc0);
        vst1q_f32(dsts[1] + row_off, acc1);
        return;
    }
#elif defined(__AVX2__) && defined(__FMA__)
    const BlockQ8_0 * xs[4] = {
        static_cast<const BlockQ8_0 *>(vx0), static_cast<const BlockQ8_0 *>(vx1),
        static_cast<const BlockQ8_0 *>(vx2), static_cast<const BlockQ8_0 *>(vx3)
    };
    const int nb = k / 32;
    const __m256i ones16 = _mm256_set1_epi16(1);
    float acc[4][4] = {};
    for (int i = 0; i < nb; ++i) {
        __m256i yv[4];
        float dy[4];
        for (int b = 0; b < B; ++b) {
            yv[b] = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(ys[b][i].qs));
            dy[b] = fp16_to_fp32(ys[b][i].d);
        }
        for (int r = 0; r < 4; ++r) {
            const float dx = fp16_to_fp32(xs[r][i].d);
            const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(xs[r][i].qs));
            const __m256i ax = _mm256_sign_epi8(xv, xv);
            for (int b = 0; b < B; ++b) {
                const __m256i sy = _mm256_sign_epi8(yv[b], xv);
                const int32_t si = avx2_hsum_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(ax, sy), ones16));
                acc[b][r] += static_cast<float>(si) * dx * dy[b];
            }
        }
    }
    for (int b = 0; b < B; ++b)
        for (int r = 0; r < 4; ++r) dsts[b][row_off + r] = acc[b][r];
    return;
#endif
    for (int b = 0; b < B; ++b) dot_q8_0_q8_0_4r(k, dsts[b] + row_off, vx0, vx1, vx2, vx3, ys[b]);
}

// 4 rows x B (1..4) tokens Q4_0 x Q8_0 using ARMv8.6 i8mm SMMLA (reads each Q4_0 weight row ONCE across 4 tokens!)
inline void dot_q4_0_q8_0_4r_bn(int k, int B, float * const * dsts, int row_off,
                                const void * vx0, const void * vx1,
                                const void * vx2, const void * vx3,
                                const BlockQ8_0 * const * ys,
                                [[maybe_unused]] bool strm_w = true) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)
    if (B >= 2) {
        const auto * x0 = static_cast<const BlockQ4_0 *>(vx0);
        const auto * x1 = static_cast<const BlockQ4_0 *>(vx1);
        const auto * x2 = static_cast<const BlockQ4_0 *>(vx2);
        const auto * x3 = static_cast<const BlockQ4_0 *>(vx3);
        const int nb = k / 32;
        const uint8x16_t m4b = vdupq_n_u8(0x0F);
        const int8x16_t c8   = vdupq_n_s8(8);
        auto pack2_lo = [](int8x16_t a, int8x16_t b) -> int8x16_t {
            return vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
        };
        auto pack2_hi = [](int8x16_t a, int8x16_t b) -> int8x16_t {
            return vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
        };
        if (B >= 3) {
            const BlockQ8_0 * y3 = (B == 4) ? ys[3] : ys[2];
            float32x4_t acc0 = vdupq_n_f32(0), acc1 = vdupq_n_f32(0);
            float32x4_t acc2 = vdupq_n_f32(0), acc3 = vdupq_n_f32(0);
            for (int i = 0; i < nb; ++i) {
                if ((i & 3) == 0 && i + 8 < nb) {
                    prefetch_weight_decode(x0 + i + 8, strm_w); prefetch_weight_decode(x1 + i + 8, strm_w);
                    prefetch_weight_decode(x2 + i + 8, strm_w); prefetch_weight_decode(x3 + i + 8, strm_w);
                }
                const uint16_t hd[4] = { x0[i].d, x1[i].d, x2[i].d, x3[i].d };
                const float32x4_t vd = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(hd)));

                const uint8x16_t q0 = vld1q_u8(x0[i].qs), q1 = vld1q_u8(x1[i].qs);
                const uint8x16_t q2 = vld1q_u8(x2[i].qs), q3 = vld1q_u8(x3[i].qs);
                const int8x16_t w0l = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q0, m4b)), c8);
                const int8x16_t w0h = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q0, 4)), c8);
                const int8x16_t w1l = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q1, m4b)), c8);
                const int8x16_t w1h = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q1, 4)), c8);
                const int8x16_t w2l = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q2, m4b)), c8);
                const int8x16_t w2h = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q2, 4)), c8);
                const int8x16_t w3l = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q3, m4b)), c8);
                const int8x16_t w3h = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q3, 4)), c8);

                const int8x16_t a01_l0 = pack2_lo(w0l, w1l), a01_l1 = pack2_hi(w0l, w1l);
                const int8x16_t a01_h0 = pack2_lo(w0h, w1h), a01_h1 = pack2_hi(w0h, w1h);
                const int8x16_t a23_l0 = pack2_lo(w2l, w3l), a23_l1 = pack2_hi(w2l, w3l);
                const int8x16_t a23_h0 = pack2_lo(w2h, w3h), a23_h1 = pack2_hi(w2h, w3h);

                const int8x16_t y0l = vld1q_s8(ys[0][i].qs), y0h = vld1q_s8(ys[0][i].qs + 16);
                const int8x16_t y1l = vld1q_s8(ys[1][i].qs), y1h = vld1q_s8(ys[1][i].qs + 16);
                const int8x16_t y2l = vld1q_s8(ys[2][i].qs), y2h = vld1q_s8(ys[2][i].qs + 16);
                const int8x16_t y3l = vld1q_s8(y3[i].qs),    y3h = vld1q_s8(y3[i].qs + 16);

                const int8x16_t b01_l0 = pack2_lo(y0l, y1l), b01_l1 = pack2_hi(y0l, y1l);
                const int8x16_t b01_h0 = pack2_lo(y0h, y1h), b01_h1 = pack2_hi(y0h, y1h);
                const int8x16_t b23_l0 = pack2_lo(y2l, y3l), b23_l1 = pack2_hi(y2l, y3l);
                const int8x16_t b23_h0 = pack2_lo(y2h, y3h), b23_h1 = pack2_hi(y2h, y3h);

                int32x4_t c01_01 = vmmlaq_s32(vdupq_n_s32(0), a01_l0, b01_l0);
                c01_01 = vmmlaq_s32(c01_01, a01_l1, b01_l1);
                c01_01 = vmmlaq_s32(c01_01, a01_h0, b01_h0);
                c01_01 = vmmlaq_s32(c01_01, a01_h1, b01_h1);

                int32x4_t c23_01 = vmmlaq_s32(vdupq_n_s32(0), a23_l0, b01_l0);
                c23_01 = vmmlaq_s32(c23_01, a23_l1, b01_l1);
                c23_01 = vmmlaq_s32(c23_01, a23_h0, b01_h0);
                c23_01 = vmmlaq_s32(c23_01, a23_h1, b01_h1);

                int32x4_t c01_23 = vmmlaq_s32(vdupq_n_s32(0), a01_l0, b23_l0);
                c01_23 = vmmlaq_s32(c01_23, a01_l1, b23_l1);
                c01_23 = vmmlaq_s32(c01_23, a01_h0, b23_h0);
                c01_23 = vmmlaq_s32(c01_23, a01_h1, b23_h1);

                int32x4_t c23_23 = vmmlaq_s32(vdupq_n_s32(0), a23_l0, b23_l0);
                c23_23 = vmmlaq_s32(c23_23, a23_l1, b23_l1);
                c23_23 = vmmlaq_s32(c23_23, a23_h0, b23_h0);
                c23_23 = vmmlaq_s32(c23_23, a23_h1, b23_h1);

                acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(vuzp1q_s32(c01_01, c23_01)), vmulq_n_f32(vd, fp16_to_fp32(ys[0][i].d)));
                acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(vuzp2q_s32(c01_01, c23_01)), vmulq_n_f32(vd, fp16_to_fp32(ys[1][i].d)));
                acc2 = vfmaq_f32(acc2, vcvtq_f32_s32(vuzp1q_s32(c01_23, c23_23)), vmulq_n_f32(vd, fp16_to_fp32(ys[2][i].d)));
                if (B == 4) {
                    acc3 = vfmaq_f32(acc3, vcvtq_f32_s32(vuzp2q_s32(c01_23, c23_23)), vmulq_n_f32(vd, fp16_to_fp32(y3[i].d)));
                }
            }
            vst1q_f32(dsts[0] + row_off, acc0);
            vst1q_f32(dsts[1] + row_off, acc1);
            vst1q_f32(dsts[2] + row_off, acc2);
            if (B == 4) vst1q_f32(dsts[3] + row_off, acc3);
            return;
        } else {
            float32x4_t acc0 = vdupq_n_f32(0), acc1 = vdupq_n_f32(0);
            for (int i = 0; i < nb; ++i) {
                if ((i & 3) == 0 && i + 8 < nb) {
                    prefetch_weight_decode(x0 + i + 8, strm_w); prefetch_weight_decode(x1 + i + 8, strm_w);
                    prefetch_weight_decode(x2 + i + 8, strm_w); prefetch_weight_decode(x3 + i + 8, strm_w);
                }
                const uint16_t hd[4] = { x0[i].d, x1[i].d, x2[i].d, x3[i].d };
                const float32x4_t vd = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(hd)));
                const uint8x16_t q0 = vld1q_u8(x0[i].qs), q1 = vld1q_u8(x1[i].qs);
                const uint8x16_t q2 = vld1q_u8(x2[i].qs), q3 = vld1q_u8(x3[i].qs);
                const int8x16_t w0l = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q0, m4b)), c8);
                const int8x16_t w0h = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q0, 4)), c8);
                const int8x16_t w1l = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q1, m4b)), c8);
                const int8x16_t w1h = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q1, 4)), c8);
                const int8x16_t w2l = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q2, m4b)), c8);
                const int8x16_t w2h = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q2, 4)), c8);
                const int8x16_t w3l = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q3, m4b)), c8);
                const int8x16_t w3h = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q3, 4)), c8);

                const int8x16_t y0l = vld1q_s8(ys[0][i].qs), y0h = vld1q_s8(ys[0][i].qs + 16);
                const int8x16_t y1l = vld1q_s8(ys[1][i].qs), y1h = vld1q_s8(ys[1][i].qs + 16);
                const int8x16_t b01_l0 = pack2_lo(y0l, y1l), b01_l1 = pack2_hi(y0l, y1l);
                const int8x16_t b01_h0 = pack2_lo(y0h, y1h), b01_h1 = pack2_hi(y0h, y1h);

                int32x4_t c01 = vmmlaq_s32(vdupq_n_s32(0), pack2_lo(w0l, w1l), b01_l0);
                c01 = vmmlaq_s32(c01, pack2_hi(w0l, w1l), b01_l1);
                c01 = vmmlaq_s32(c01, pack2_lo(w0h, w1h), b01_h0);
                c01 = vmmlaq_s32(c01, pack2_hi(w0h, w1h), b01_h1);

                int32x4_t c23 = vmmlaq_s32(vdupq_n_s32(0), pack2_lo(w2l, w3l), b01_l0);
                c23 = vmmlaq_s32(c23, pack2_hi(w2l, w3l), b01_l1);
                c23 = vmmlaq_s32(c23, pack2_lo(w2h, w3h), b01_h0);
                c23 = vmmlaq_s32(c23, pack2_hi(w2h, w3h), b01_h1);

                acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(vuzp1q_s32(c01, c23)), vmulq_n_f32(vd, fp16_to_fp32(ys[0][i].d)));
                acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(vuzp2q_s32(c01, c23)), vmulq_n_f32(vd, fp16_to_fp32(ys[1][i].d)));
            }
            vst1q_f32(dsts[0] + row_off, acc0);
            vst1q_f32(dsts[1] + row_off, acc1);
            return;
        }
    }
#elif defined(__AVX2__) && defined(__FMA__)
    const BlockQ4_0 * xs[4] = {
        static_cast<const BlockQ4_0 *>(vx0), static_cast<const BlockQ4_0 *>(vx1),
        static_cast<const BlockQ4_0 *>(vx2), static_cast<const BlockQ4_0 *>(vx3)
    };
    const int nb = k / 32;
    const __m128i m4b = _mm_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256i ones_u8 = _mm256_set1_epi8(8);
    float acc[4][4] = {};
    for (int i = 0; i < nb; ++i) {
        __m256i yv[4];
        float dy[4];
        int32_t sum8[4];
        for (int b = 0; b < B; ++b) {
            yv[b] = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(ys[b][i].qs));
            dy[b] = fp16_to_fp32(ys[b][i].d);
            sum8[b] = avx2_hsum_epi32(avx2_dot_u8_i8_32(ones_u8, yv[b], ones16));
        }
        for (int r = 0; r < 4; ++r) {
            const float dx = fp16_to_fp32(xs[r][i].d);
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i *>(xs[r][i].qs));
            const __m256i q = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(raw, 4), m4b), _mm_and_si128(raw, m4b));
            for (int b = 0; b < B; ++b) {
                const int32_t si = avx2_hsum_epi32(avx2_dot_u8_i8_32(q, yv[b], ones16)) - sum8[b];
                acc[b][r] += static_cast<float>(si) * dx * dy[b];
            }
        }
    }
    for (int b = 0; b < B; ++b)
        for (int r = 0; r < 4; ++r) dsts[b][row_off + r] = acc[b][r];
    return;
#endif
    for (int b = 0; b < B; ++b) dot_q4_0_q8_0_4r(k, dsts[b] + row_off, vx0, vx1, vx2, vx3, ys[b]);
}

// 4 rows x B (1..4) tokens Q4_0 x PreQ8_0_32 using ARMv8.6 i8mm SMMLA (ZERO vsubq_s8, ZERO fp16_to_fp32 on y!)
inline void dot_q4_0_pre_4r_bn(int k, int B, float * const * dsts, int row_off,
                               const void * vx0, const void * vx1,
                               const void * vx2, const void * vx3,
                               const PreQ8_0_32 * const * pys,
                               [[maybe_unused]] bool strm_w = true) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)
    if (B >= 2) {
        const auto * x0 = static_cast<const BlockQ4_0 *>(vx0);
        const auto * x1 = static_cast<const BlockQ4_0 *>(vx1);
        const auto * x2 = static_cast<const BlockQ4_0 *>(vx2);
        const auto * x3 = static_cast<const BlockQ4_0 *>(vx3);
        const int nb = k / 32;
        const uint8x16_t m4b = vdupq_n_u8(0x0F);
        auto pack2_lo = [](int8x16_t a, int8x16_t b) -> int8x16_t {
            return vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
        };
        auto pack2_hi = [](int8x16_t a, int8x16_t b) -> int8x16_t {
            return vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
        };
        if (B >= 3) {
            const PreQ8_0_32 * py3 = (B == 4) ? pys[3] : pys[2];
            float32x4_t acc0 = vdupq_n_f32(0), acc1 = vdupq_n_f32(0);
            float32x4_t acc2 = vdupq_n_f32(0), acc3 = vdupq_n_f32(0);
            for (int i = 0; i < nb; ++i) {
                if ((i & 3) == 0 && i + 8 < nb) {
                    prefetch_weight_decode(x0 + i + 8, strm_w); prefetch_weight_decode(x1 + i + 8, strm_w);
                    prefetch_weight_decode(x2 + i + 8, strm_w); prefetch_weight_decode(x3 + i + 8, strm_w);
                }
                const uint16_t hd[4] = { x0[i].d, x1[i].d, x2[i].d, x3[i].d };
                const float32x4_t vd = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(hd)));

                const uint8x16_t q0 = vld1q_u8(x0[i].qs), q1 = vld1q_u8(x1[i].qs);
                const uint8x16_t q2 = vld1q_u8(x2[i].qs), q3 = vld1q_u8(x3[i].qs);
                const int8x16_t w0l = vreinterpretq_s8_u8(vandq_u8(q0, m4b));
                const int8x16_t w0h = vreinterpretq_s8_u8(vshrq_n_u8(q0, 4));
                const int8x16_t w1l = vreinterpretq_s8_u8(vandq_u8(q1, m4b));
                const int8x16_t w1h = vreinterpretq_s8_u8(vshrq_n_u8(q1, 4));
                const int8x16_t w2l = vreinterpretq_s8_u8(vandq_u8(q2, m4b));
                const int8x16_t w2h = vreinterpretq_s8_u8(vshrq_n_u8(q2, 4));
                const int8x16_t w3l = vreinterpretq_s8_u8(vandq_u8(q3, m4b));
                const int8x16_t w3h = vreinterpretq_s8_u8(vshrq_n_u8(q3, 4));

                const int8x16_t a01_l0 = pack2_lo(w0l, w1l), a01_l1 = pack2_hi(w0l, w1l);
                const int8x16_t a01_h0 = pack2_lo(w0h, w1h), a01_h1 = pack2_hi(w0h, w1h);
                const int8x16_t a23_l0 = pack2_lo(w2l, w3l), a23_l1 = pack2_hi(w2l, w3l);
                const int8x16_t a23_h0 = pack2_lo(w2h, w3h), a23_h1 = pack2_hi(w2h, w3h);

                const int8x16_t y0l = vld1q_s8(pys[0][i].qs), y0h = vld1q_s8(pys[0][i].qs + 16);
                const int8x16_t y1l = vld1q_s8(pys[1][i].qs), y1h = vld1q_s8(pys[1][i].qs + 16);
                const int8x16_t y2l = vld1q_s8(pys[2][i].qs), y2h = vld1q_s8(pys[2][i].qs + 16);
                const int8x16_t y3l = vld1q_s8(py3[i].qs),    y3h = vld1q_s8(py3[i].qs + 16);

                const int8x16_t b01_l0 = pack2_lo(y0l, y1l), b01_l1 = pack2_hi(y0l, y1l);
                const int8x16_t b01_h0 = pack2_lo(y0h, y1h), b01_h1 = pack2_hi(y0h, y1h);
                const int8x16_t b23_l0 = pack2_lo(y2l, y3l), b23_l1 = pack2_hi(y2l, y3l);
                const int8x16_t b23_h0 = pack2_lo(y2h, y3h), b23_h1 = pack2_hi(y2h, y3h);

                int32x4_t c01_01 = vmmlaq_s32(vdupq_n_s32(0), a01_l0, b01_l0);
                c01_01 = vmmlaq_s32(c01_01, a01_l1, b01_l1);
                c01_01 = vmmlaq_s32(c01_01, a01_h0, b01_h0);
                c01_01 = vmmlaq_s32(c01_01, a01_h1, b01_h1);

                int32x4_t c23_01 = vmmlaq_s32(vdupq_n_s32(0), a23_l0, b01_l0);
                c23_01 = vmmlaq_s32(c23_01, a23_l1, b01_l1);
                c23_01 = vmmlaq_s32(c23_01, a23_h0, b01_h0);
                c23_01 = vmmlaq_s32(c23_01, a23_h1, b01_h1);

                int32x4_t c01_23 = vmmlaq_s32(vdupq_n_s32(0), a01_l0, b23_l0);
                c01_23 = vmmlaq_s32(c01_23, a01_l1, b23_l1);
                c01_23 = vmmlaq_s32(c01_23, a01_h0, b23_h0);
                c01_23 = vmmlaq_s32(c01_23, a01_h1, b23_h1);

                int32x4_t c23_23 = vmmlaq_s32(vdupq_n_s32(0), a23_l0, b23_l0);
                c23_23 = vmmlaq_s32(c23_23, a23_l1, b23_l1);
                c23_23 = vmmlaq_s32(c23_23, a23_h0, b23_h0);
                c23_23 = vmmlaq_s32(c23_23, a23_h1, b23_h1);

                const int32x4_t s_b0 = vsubq_s32(vuzp1q_s32(c01_01, c23_01), vdupq_n_s32(pys[0][i].sum8));
                const int32x4_t s_b1 = vsubq_s32(vuzp2q_s32(c01_01, c23_01), vdupq_n_s32(pys[1][i].sum8));
                const int32x4_t s_b2 = vsubq_s32(vuzp1q_s32(c01_23, c23_23), vdupq_n_s32(pys[2][i].sum8));

                acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(s_b0), vmulq_n_f32(vd, pys[0][i].dy));
                acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(s_b1), vmulq_n_f32(vd, pys[1][i].dy));
                acc2 = vfmaq_f32(acc2, vcvtq_f32_s32(s_b2), vmulq_n_f32(vd, pys[2][i].dy));
                if (B == 4) {
                    const int32x4_t s_b3 = vsubq_s32(vuzp2q_s32(c01_23, c23_23), vdupq_n_s32(py3[i].sum8));
                    acc3 = vfmaq_f32(acc3, vcvtq_f32_s32(s_b3), vmulq_n_f32(vd, py3[i].dy));
                }
            }
            vst1q_f32(dsts[0] + row_off, acc0);
            vst1q_f32(dsts[1] + row_off, acc1);
            vst1q_f32(dsts[2] + row_off, acc2);
            if (B == 4) vst1q_f32(dsts[3] + row_off, acc3);
            return;
        } else {
            float32x4_t acc0 = vdupq_n_f32(0), acc1 = vdupq_n_f32(0);
            for (int i = 0; i < nb; ++i) {
                if ((i & 3) == 0 && i + 8 < nb) {
                    prefetch_weight_decode(x0 + i + 8, strm_w); prefetch_weight_decode(x1 + i + 8, strm_w);
                    prefetch_weight_decode(x2 + i + 8, strm_w); prefetch_weight_decode(x3 + i + 8, strm_w);
                }
                const uint16_t hd[4] = { x0[i].d, x1[i].d, x2[i].d, x3[i].d };
                const float32x4_t vd = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(hd)));
                const uint8x16_t q0 = vld1q_u8(x0[i].qs), q1 = vld1q_u8(x1[i].qs);
                const uint8x16_t q2 = vld1q_u8(x2[i].qs), q3 = vld1q_u8(x3[i].qs);
                const int8x16_t w0l = vreinterpretq_s8_u8(vandq_u8(q0, m4b));
                const int8x16_t w0h = vreinterpretq_s8_u8(vshrq_n_u8(q0, 4));
                const int8x16_t w1l = vreinterpretq_s8_u8(vandq_u8(q1, m4b));
                const int8x16_t w1h = vreinterpretq_s8_u8(vshrq_n_u8(q1, 4));
                const int8x16_t w2l = vreinterpretq_s8_u8(vandq_u8(q2, m4b));
                const int8x16_t w2h = vreinterpretq_s8_u8(vshrq_n_u8(q2, 4));
                const int8x16_t w3l = vreinterpretq_s8_u8(vandq_u8(q3, m4b));
                const int8x16_t w3h = vreinterpretq_s8_u8(vshrq_n_u8(q3, 4));

                const int8x16_t y0l = vld1q_s8(pys[0][i].qs), y0h = vld1q_s8(pys[0][i].qs + 16);
                const int8x16_t y1l = vld1q_s8(pys[1][i].qs), y1h = vld1q_s8(pys[1][i].qs + 16);
                const int8x16_t b01_l0 = pack2_lo(y0l, y1l), b01_l1 = pack2_hi(y0l, y1l);
                const int8x16_t b01_h0 = pack2_lo(y0h, y1h), b01_h1 = pack2_hi(y0h, y1h);

                int32x4_t c01 = vmmlaq_s32(vdupq_n_s32(0), pack2_lo(w0l, w1l), b01_l0);
                c01 = vmmlaq_s32(c01, pack2_hi(w0l, w1l), b01_l1);
                c01 = vmmlaq_s32(c01, pack2_lo(w0h, w1h), b01_h0);
                c01 = vmmlaq_s32(c01, pack2_hi(w0h, w1h), b01_h1);

                int32x4_t c23 = vmmlaq_s32(vdupq_n_s32(0), pack2_lo(w2l, w3l), b01_l0);
                c23 = vmmlaq_s32(c23, pack2_hi(w2l, w3l), b01_l1);
                c23 = vmmlaq_s32(c23, pack2_lo(w2h, w3h), b01_h0);
                c23 = vmmlaq_s32(c23, pack2_hi(w2h, w3h), b01_h1);

                const int32x4_t s_b0 = vsubq_s32(vuzp1q_s32(c01, c23), vdupq_n_s32(pys[0][i].sum8));
                const int32x4_t s_b1 = vsubq_s32(vuzp2q_s32(c01, c23), vdupq_n_s32(pys[1][i].sum8));
                acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(s_b0), vmulq_n_f32(vd, pys[0][i].dy));
                acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(s_b1), vmulq_n_f32(vd, pys[1][i].dy));
            }
            vst1q_f32(dsts[0] + row_off, acc0);
            vst1q_f32(dsts[1] + row_off, acc1);
            return;
        }
    }
#endif
    for (int b = 0; b < B; ++b) dot_q4_0_pre_4r(k, dsts[b] + row_off, vx0, vx1, vx2, vx3, pys[b]);
}

// 4 rows x B (1..4) tokens Q8_0 x PreQ8_0_32 using ARMv8.6 i8mm SMMLA (ZERO fp16_to_fp32 on y, 16B-aligned!)
inline void dot_q8_0_pre_4r_bn(int k, int B, float * const * dsts, int row_off,
                               const void * vx0, const void * vx1,
                               const void * vx2, const void * vx3,
                               const PreQ8_0_32 * const * pys,
                               [[maybe_unused]] bool strm_w = true) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_MATMUL_INT8)
    if (B >= 2) {
        const auto * x0 = static_cast<const BlockQ8_0 *>(vx0);
        const auto * x1 = static_cast<const BlockQ8_0 *>(vx1);
        const auto * x2 = static_cast<const BlockQ8_0 *>(vx2);
        const auto * x3 = static_cast<const BlockQ8_0 *>(vx3);
        const int nb = k / 32;
        auto pack2_lo = [](int8x16_t a, int8x16_t b) -> int8x16_t {
            return vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
        };
        auto pack2_hi = [](int8x16_t a, int8x16_t b) -> int8x16_t {
            return vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
        };
        if (B >= 3) {
            const PreQ8_0_32 * py3 = (B == 4) ? pys[3] : pys[2];
            float32x4_t acc0 = vdupq_n_f32(0), acc1 = vdupq_n_f32(0);
            float32x4_t acc2 = vdupq_n_f32(0), acc3 = vdupq_n_f32(0);
            for (int i = 0; i < nb; ++i) {
                if ((i & 3) == 0 && i + 8 < nb) {
                    prefetch_weight_decode(x0 + i + 8, strm_w); prefetch_weight_decode(x1 + i + 8, strm_w);
                    prefetch_weight_decode(x2 + i + 8, strm_w); prefetch_weight_decode(x3 + i + 8, strm_w);
                }
                const uint16_t hd[4] = { x0[i].d, x1[i].d, x2[i].d, x3[i].d };
                const float32x4_t vd = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(hd)));
                const int8x16_t w0l = vld1q_s8(x0[i].qs), w0h = vld1q_s8(x0[i].qs + 16);
                const int8x16_t w1l = vld1q_s8(x1[i].qs), w1h = vld1q_s8(x1[i].qs + 16);
                const int8x16_t w2l = vld1q_s8(x2[i].qs), w2h = vld1q_s8(x2[i].qs + 16);
                const int8x16_t w3l = vld1q_s8(x3[i].qs), w3h = vld1q_s8(x3[i].qs + 16);

                const int8x16_t a01_l0 = pack2_lo(w0l, w1l), a01_l1 = pack2_hi(w0l, w1l);
                const int8x16_t a01_h0 = pack2_lo(w0h, w1h), a01_h1 = pack2_hi(w0h, w1h);
                const int8x16_t a23_l0 = pack2_lo(w2l, w3l), a23_l1 = pack2_hi(w2l, w3l);
                const int8x16_t a23_h0 = pack2_lo(w2h, w3h), a23_h1 = pack2_hi(w2h, w3h);

                const int8x16_t y0l = vld1q_s8(pys[0][i].qs), y0h = vld1q_s8(pys[0][i].qs + 16);
                const int8x16_t y1l = vld1q_s8(pys[1][i].qs), y1h = vld1q_s8(pys[1][i].qs + 16);
                const int8x16_t y2l = vld1q_s8(pys[2][i].qs), y2h = vld1q_s8(pys[2][i].qs + 16);
                const int8x16_t y3l = vld1q_s8(py3[i].qs),    y3h = vld1q_s8(py3[i].qs + 16);

                const int8x16_t b01_l0 = pack2_lo(y0l, y1l), b01_l1 = pack2_hi(y0l, y1l);
                const int8x16_t b01_h0 = pack2_lo(y0h, y1h), b01_h1 = pack2_hi(y0h, y1h);
                const int8x16_t b23_l0 = pack2_lo(y2l, y3l), b23_l1 = pack2_hi(y2l, y3l);
                const int8x16_t b23_h0 = pack2_lo(y2h, y3h), b23_h1 = pack2_hi(y2h, y3h);

                int32x4_t c01_01 = vmmlaq_s32(vdupq_n_s32(0), a01_l0, b01_l0);
                c01_01 = vmmlaq_s32(c01_01, a01_l1, b01_l1);
                c01_01 = vmmlaq_s32(c01_01, a01_h0, b01_h0);
                c01_01 = vmmlaq_s32(c01_01, a01_h1, b01_h1);

                int32x4_t c23_01 = vmmlaq_s32(vdupq_n_s32(0), a23_l0, b01_l0);
                c23_01 = vmmlaq_s32(c23_01, a23_l1, b01_l1);
                c23_01 = vmmlaq_s32(c23_01, a23_h0, b01_h0);
                c23_01 = vmmlaq_s32(c23_01, a23_h1, b01_h1);

                int32x4_t c01_23 = vmmlaq_s32(vdupq_n_s32(0), a01_l0, b23_l0);
                c01_23 = vmmlaq_s32(c01_23, a01_l1, b23_l1);
                c01_23 = vmmlaq_s32(c01_23, a01_h0, b23_h0);
                c01_23 = vmmlaq_s32(c01_23, a01_h1, b23_h1);

                int32x4_t c23_23 = vmmlaq_s32(vdupq_n_s32(0), a23_l0, b23_l0);
                c23_23 = vmmlaq_s32(c23_23, a23_l1, b23_l1);
                c23_23 = vmmlaq_s32(c23_23, a23_h0, b23_h0);
                c23_23 = vmmlaq_s32(c23_23, a23_h1, b23_h1);

                acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(vuzp1q_s32(c01_01, c23_01)), vmulq_n_f32(vd, pys[0][i].dy));
                acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(vuzp2q_s32(c01_01, c23_01)), vmulq_n_f32(vd, pys[1][i].dy));
                acc2 = vfmaq_f32(acc2, vcvtq_f32_s32(vuzp1q_s32(c01_23, c23_23)), vmulq_n_f32(vd, pys[2][i].dy));
                if (B == 4) {
                    acc3 = vfmaq_f32(acc3, vcvtq_f32_s32(vuzp2q_s32(c01_23, c23_23)), vmulq_n_f32(vd, py3[i].dy));
                }
            }
            vst1q_f32(dsts[0] + row_off, acc0);
            vst1q_f32(dsts[1] + row_off, acc1);
            vst1q_f32(dsts[2] + row_off, acc2);
            if (B == 4) vst1q_f32(dsts[3] + row_off, acc3);
            return;
        } else {
            float32x4_t acc0 = vdupq_n_f32(0), acc1 = vdupq_n_f32(0);
            for (int i = 0; i < nb; ++i) {
                if ((i & 3) == 0 && i + 8 < nb) {
                    prefetch_weight_decode(x0 + i + 8, strm_w); prefetch_weight_decode(x1 + i + 8, strm_w);
                    prefetch_weight_decode(x2 + i + 8, strm_w); prefetch_weight_decode(x3 + i + 8, strm_w);
                }
                const uint16_t hd[4] = { x0[i].d, x1[i].d, x2[i].d, x3[i].d };
                const float32x4_t vd = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(hd)));
                const int8x16_t w0l = vld1q_s8(x0[i].qs), w0h = vld1q_s8(x0[i].qs + 16);
                const int8x16_t w1l = vld1q_s8(x1[i].qs), w1h = vld1q_s8(x1[i].qs + 16);
                const int8x16_t w2l = vld1q_s8(x2[i].qs), w2h = vld1q_s8(x2[i].qs + 16);
                const int8x16_t w3l = vld1q_s8(x3[i].qs), w3h = vld1q_s8(x3[i].qs + 16);
                const int8x16_t y0l = vld1q_s8(pys[0][i].qs), y0h = vld1q_s8(pys[0][i].qs + 16);
                const int8x16_t y1l = vld1q_s8(pys[1][i].qs), y1h = vld1q_s8(pys[1][i].qs + 16);
                const int8x16_t b01_l0 = pack2_lo(y0l, y1l), b01_l1 = pack2_hi(y0l, y1l);
                const int8x16_t b01_h0 = pack2_lo(y0h, y1h), b01_h1 = pack2_hi(y0h, y1h);

                int32x4_t c01 = vmmlaq_s32(vdupq_n_s32(0), pack2_lo(w0l, w1l), b01_l0);
                c01 = vmmlaq_s32(c01, pack2_hi(w0l, w1l), b01_l1);
                c01 = vmmlaq_s32(c01, pack2_lo(w0h, w1h), b01_h0);
                c01 = vmmlaq_s32(c01, pack2_hi(w0h, w1h), b01_h1);

                int32x4_t c23 = vmmlaq_s32(vdupq_n_s32(0), pack2_lo(w2l, w3l), b01_l0);
                c23 = vmmlaq_s32(c23, pack2_hi(w2l, w3l), b01_l1);
                c23 = vmmlaq_s32(c23, pack2_lo(w2h, w3h), b01_h0);
                c23 = vmmlaq_s32(c23, pack2_hi(w2h, w3h), b01_h1);

                acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(vuzp1q_s32(c01, c23)), vmulq_n_f32(vd, pys[0][i].dy));
                acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(vuzp2q_s32(c01, c23)), vmulq_n_f32(vd, pys[1][i].dy));
            }
            vst1q_f32(dsts[0] + row_off, acc0);
            vst1q_f32(dsts[1] + row_off, acc1);
            return;
        }
    }
#endif
    for (int b = 0; b < B; ++b) dot_q8_0_pre_4r(k, dsts[b] + row_off, vx0, vx1, vx2, vx3, pys[b]);
}

inline void matvec_rows_pre32_batch(TensorType type, const uint8_t * base, size_t row_stride, int k,
                                    int r0, int r1, const PreQ8_0_32 * const * pys,
                                    const BlockQ8_0 * const * x_q8, int B, float * const * dsts) {
    const bool strm_w = (B <= 8) && streaming_weight_prefetch_enabled();
    int r = r0;
    if (type == TensorType::Q4_0) {
        for (; r + 3 < r1; r += 4) {
            const uint8_t * p = base + r * row_stride;
            for (int b0 = 0; b0 < B; b0 += 4) {
                const int bn = std::min(4, B - b0);
                dot_q4_0_pre_4r_bn(k, bn, dsts + b0, r, p, p + row_stride, p + 2 * row_stride, p + 3 * row_stride, pys + b0, strm_w);
            }
        }
        for (; r < r1; ++r) {
            const uint8_t * p = base + r * row_stride;
            for (int b = 0; b < B; ++b) dsts[b][r] = dot_q4_0_q8_0_1r(k, p, x_q8[b]);
        }
    } else {
        for (; r + 3 < r1; r += 4) {
            const uint8_t * p = base + r * row_stride;
            for (int b0 = 0; b0 < B; b0 += 4) {
                const int bn = std::min(4, B - b0);
                dot_q8_0_pre_4r_bn(k, bn, dsts + b0, r, p, p + row_stride, p + 2 * row_stride, p + 3 * row_stride, pys + b0, strm_w);
            }
        }
        for (; r < r1; ++r) {
            const uint8_t * p = base + r * row_stride;
            for (int b = 0; b < B; ++b) dsts[b][r] = dot_q8_0_q8_0_1r(k, p, x_q8[b]);
        }
    }
}

// ============================================================================
// Multi-Token Batched Q4_K & Q6_K Kernels (4 rows x up to 4 tokens, ARMv8.6 i8mm SMMLA + NEON SDOT!)
// Reads & unpacks each superblock ONCE across 4 tokens -> 4x DRAM + unpack savings for MiniCPM5/Qwen4!
// ============================================================================
inline void dot_q4_K_q8_K_4r_bn(int n, int B, float * const * dsts, int row_off,
                                const void * vx0, const void * vx1,
                                const void * vx2, const void * vx3,
                                const BlockQ8_K * const * ys) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    if (B == 1) {
        dot_q4_K_q8_K_4r(n, dsts[0] + row_off, vx0, vx1, vx2, vx3, ys[0]);
        return;
    }
    const BlockQ4_K * xs[4] = {
        static_cast<const BlockQ4_K *>(vx0), static_cast<const BlockQ4_K *>(vx1),
        static_cast<const BlockQ4_K *>(vx2), static_cast<const BlockQ4_K *>(vx3)
    };
    const int nb = n / 256;
    const uint8x16_t m4b = vdupq_n_u8(0x0F);
    float32x4_t acc[4] = { vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0) };

#if defined(__ARM_FEATURE_MATMUL_INT8)
    auto pack2_lo = [](int8x16_t a, int8x16_t b) -> int8x16_t {
        return vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
    };
    auto pack2_hi = [](int8x16_t a, int8x16_t b) -> int8x16_t {
        return vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
    };
    const BlockQ8_K * y3 = (B == 4) ? ys[3] : ys[B - 1];
    for (int i = 0; i < nb; ++i) {
        if (i + 2 < nb) {
            prefetch_l1(xs[0] + i + 2); prefetch_l1(xs[1] + i + 2);
            prefetch_l1(xs[2] + i + 2); prefetch_l1(xs[3] + i + 2);
        }
        const uint16_t hd[4]  = { xs[0][i].d,    xs[1][i].d,    xs[2][i].d,    xs[3][i].d    };
        const uint16_t hdm[4] = { xs[0][i].dmin, xs[1][i].dmin, xs[2][i].dmin, xs[3][i].dmin };
        const float32x4_t vd_b  = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(hd)));
        const float32x4_t vdm_b = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(hdm)));
        int32x4_t sumi[4] = { vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0) };
        int32x4_t smin[4] = { vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0) };

        for (int j = 0; j < 4; ++j) {
            const int is = 2 * j;
            int32_t sc1[4], m1[4], sc2[4], m2[4];
            int8x16_t w1a[4], w1b[4], w2a[4], w2b[4];
            for (int r = 0; r < 4; ++r) {
                uint8_t s1u, m1u, s2u, m2u;
                get_scale_min_k4(is + 0, xs[r][i].scales, &s1u, &m1u);
                get_scale_min_k4(is + 1, xs[r][i].scales, &s2u, &m2u);
                sc1[r] = s1u; m1[r] = m1u; sc2[r] = s2u; m2[r] = m2u;
                const uint8_t * q4 = xs[r][i].qs + j * 32;
                const uint8x16_t b0 = vld1q_u8(q4 +  0);
                const uint8x16_t b1 = vld1q_u8(q4 + 16);
                w1a[r] = vreinterpretq_s8_u8(vandq_u8(b0, m4b));
                w1b[r] = vreinterpretq_s8_u8(vandq_u8(b1, m4b));
                w2a[r] = vreinterpretq_s8_u8(vshrq_n_u8(b0, 4));
                w2b[r] = vreinterpretq_s8_u8(vshrq_n_u8(b1, 4));
            }
            const int32x4_t vsc1 = vld1q_s32(sc1), vsc2 = vld1q_s32(sc2);
            const int32x4_t vm1  = vld1q_s32(m1),  vm2  = vld1q_s32(m2);
            for (int b = 0; b < B; ++b) {
                const int32_t bs1 = ys[b][i].bsums[2 * is + 0] + ys[b][i].bsums[2 * is + 1];
                const int32_t bs2 = ys[b][i].bsums[2 * is + 2] + ys[b][i].bsums[2 * is + 3];
                smin[b] = vmlaq_n_s32(smin[b], vm1, bs1);
                smin[b] = vmlaq_n_s32(smin[b], vm2, bs2);
            }

            const int8x16_t a01_1a0 = pack2_lo(w1a[0], w1a[1]), a01_1a1 = pack2_hi(w1a[0], w1a[1]);
            const int8x16_t a01_1b0 = pack2_lo(w1b[0], w1b[1]), a01_1b1 = pack2_hi(w1b[0], w1b[1]);
            const int8x16_t a23_1a0 = pack2_lo(w1a[2], w1a[3]), a23_1a1 = pack2_hi(w1a[2], w1a[3]);
            const int8x16_t a23_1b0 = pack2_lo(w1b[2], w1b[3]), a23_1b1 = pack2_hi(w1b[2], w1b[3]);

            const int8x16_t a01_2a0 = pack2_lo(w2a[0], w2a[1]), a01_2a1 = pack2_hi(w2a[0], w2a[1]);
            const int8x16_t a01_2b0 = pack2_lo(w2b[0], w2b[1]), a01_2b1 = pack2_hi(w2b[0], w2b[1]);
            const int8x16_t a23_2a0 = pack2_lo(w2a[2], w2a[3]), a23_2a1 = pack2_hi(w2a[2], w2a[3]);
            const int8x16_t a23_2b0 = pack2_lo(w2b[2], w2b[3]), a23_2b1 = pack2_hi(w2b[2], w2b[3]);

            auto do_pair = [&](int p0, const BlockQ8_K * ya, const BlockQ8_K * yb, bool write_second) {
                const int8_t * q8a = ya[i].qs + j * 64;
                const int8_t * q8b = yb[i].qs + j * 64;
                const int8x16_t y0a = vld1q_s8(q8a +  0), y0b = vld1q_s8(q8b +  0);
                const int8x16_t y1a = vld1q_s8(q8a + 16), y1b = vld1q_s8(q8b + 16);
                const int8x16_t y2a = vld1q_s8(q8a + 32), y2b = vld1q_s8(q8b + 32);
                const int8x16_t y3a = vld1q_s8(q8a + 48), y3b = vld1q_s8(q8b + 48);

                const int8x16_t b1a0 = pack2_lo(y0a, y0b), b1a1 = pack2_hi(y0a, y0b);
                const int8x16_t b1b0 = pack2_lo(y1a, y1b), b1b1 = pack2_hi(y1a, y1b);
                int32x4_t c01 = vmmlaq_s32(vdupq_n_s32(0), a01_1a0, b1a0);
                c01 = vmmlaq_s32(c01, a01_1a1, b1a1);
                c01 = vmmlaq_s32(c01, a01_1b0, b1b0);
                c01 = vmmlaq_s32(c01, a01_1b1, b1b1);
                int32x4_t c23 = vmmlaq_s32(vdupq_n_s32(0), a23_1a0, b1a0);
                c23 = vmmlaq_s32(c23, a23_1a1, b1a1);
                c23 = vmmlaq_s32(c23, a23_1b0, b1b0);
                c23 = vmmlaq_s32(c23, a23_1b1, b1b1);
                sumi[p0] = vmlaq_s32(sumi[p0], vuzp1q_s32(c01, c23), vsc1);
                if (write_second) sumi[p0 + 1] = vmlaq_s32(sumi[p0 + 1], vuzp2q_s32(c01, c23), vsc1);

                const int8x16_t b2a0 = pack2_lo(y2a, y2b), b2a1 = pack2_hi(y2a, y2b);
                const int8x16_t b2b0 = pack2_lo(y3a, y3b), b2b1 = pack2_hi(y3a, y3b);
                int32x4_t d01 = vmmlaq_s32(vdupq_n_s32(0), a01_2a0, b2a0);
                d01 = vmmlaq_s32(d01, a01_2a1, b2a1);
                d01 = vmmlaq_s32(d01, a01_2b0, b2b0);
                d01 = vmmlaq_s32(d01, a01_2b1, b2b1);
                int32x4_t d23 = vmmlaq_s32(vdupq_n_s32(0), a23_2a0, b2a0);
                d23 = vmmlaq_s32(d23, a23_2a1, b2a1);
                d23 = vmmlaq_s32(d23, a23_2b0, b2b0);
                d23 = vmmlaq_s32(d23, a23_2b1, b2b1);
                sumi[p0] = vmlaq_s32(sumi[p0], vuzp1q_s32(d01, d23), vsc2);
                if (write_second) sumi[p0 + 1] = vmlaq_s32(sumi[p0 + 1], vuzp2q_s32(d01, d23), vsc2);
            };
            do_pair(0, ys[0], ys[1], true);
            if (B >= 3) do_pair(2, ys[2], y3, B == 4);
        }
        for (int b = 0; b < B; ++b) {
            const float dy = ys[b][i].d;
            acc[b] = vfmaq_f32(acc[b], vcvtq_f32_s32(sumi[b]), vmulq_n_f32(vd_b, dy));
            acc[b] = vfmsq_f32(acc[b], vcvtq_f32_s32(smin[b]), vmulq_n_f32(vdm_b, dy));
        }
    }
    for (int b = 0; b < B; ++b) vst1q_f32(dsts[b] + row_off, acc[b]);
    return;
#else
    // NEON SDOT fallback: unpack Q4_K weights ONCE across all B tokens
    for (int i = 0; i < nb; ++i) {
        if (i + 2 < nb) {
            prefetch_l1(xs[0] + i + 2); prefetch_l1(xs[1] + i + 2);
            prefetch_l1(xs[2] + i + 2); prefetch_l1(xs[3] + i + 2);
        }
        const uint16_t hd[4]  = { xs[0][i].d,    xs[1][i].d,    xs[2][i].d,    xs[3][i].d    };
        const uint16_t hdm[4] = { xs[0][i].dmin, xs[1][i].dmin, xs[2][i].dmin, xs[3][i].dmin };
        const float32x4_t vd_b  = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(hd)));
        const float32x4_t vdm_b = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(hdm)));
        int32x4_t sumi[4] = { vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0) };
        int32x4_t smin[4] = { vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0) };
        for (int j = 0; j < 4; ++j) {
            const int is = 2 * j;
            int32_t sc1[4], m1[4], sc2[4], m2[4];
            int8x16_t w1a[4], w1b[4], w2a[4], w2b[4];
            for (int r = 0; r < 4; ++r) {
                uint8_t s1u, m1u, s2u, m2u;
                get_scale_min_k4(is + 0, xs[r][i].scales, &s1u, &m1u);
                get_scale_min_k4(is + 1, xs[r][i].scales, &s2u, &m2u);
                sc1[r] = s1u; m1[r] = m1u; sc2[r] = s2u; m2[r] = m2u;
                const uint8_t * q4 = xs[r][i].qs + j * 32;
                const uint8x16_t b0 = vld1q_u8(q4 +  0);
                const uint8x16_t b1 = vld1q_u8(q4 + 16);
                w1a[r] = vreinterpretq_s8_u8(vandq_u8(b0, m4b));
                w1b[r] = vreinterpretq_s8_u8(vandq_u8(b1, m4b));
                w2a[r] = vreinterpretq_s8_u8(vshrq_n_u8(b0, 4));
                w2b[r] = vreinterpretq_s8_u8(vshrq_n_u8(b1, 4));
            }
            const int32x4_t vsc1 = vld1q_s32(sc1), vsc2 = vld1q_s32(sc2);
            const int32x4_t vm1  = vld1q_s32(m1),  vm2  = vld1q_s32(m2);
            for (int b = 0; b < B; ++b) {
                const int8_t * q8 = ys[b][i].qs + j * 64;
                const int8x16_t y0 = vld1q_s8(q8 +  0), y1 = vld1q_s8(q8 + 16);
                const int8x16_t y2 = vld1q_s8(q8 + 32), y3 = vld1q_s8(q8 + 48);
                int32x4_t p1[4], p2[4];
                for (int r = 0; r < 4; ++r) {
                    p1[r] = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w1a[r], y0), w1b[r], y1);
                    p2[r] = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w2a[r], y2), w2b[r], y3);
                }
                sumi[b] = vmlaq_s32(sumi[b], vpaddq_s32(vpaddq_s32(p1[0], p1[1]), vpaddq_s32(p1[2], p1[3])), vsc1);
                sumi[b] = vmlaq_s32(sumi[b], vpaddq_s32(vpaddq_s32(p2[0], p2[1]), vpaddq_s32(p2[2], p2[3])), vsc2);
                const int32_t bs1 = ys[b][i].bsums[2 * is + 0] + ys[b][i].bsums[2 * is + 1];
                const int32_t bs2 = ys[b][i].bsums[2 * is + 2] + ys[b][i].bsums[2 * is + 3];
                smin[b] = vmlaq_n_s32(smin[b], vm1, bs1);
                smin[b] = vmlaq_n_s32(smin[b], vm2, bs2);
            }
        }
        for (int b = 0; b < B; ++b) {
            const float dy = ys[b][i].d;
            acc[b] = vfmaq_f32(acc[b], vcvtq_f32_s32(sumi[b]), vmulq_n_f32(vd_b, dy));
            acc[b] = vfmsq_f32(acc[b], vcvtq_f32_s32(smin[b]), vmulq_n_f32(vdm_b, dy));
        }
    }
    for (int b = 0; b < B; ++b) vst1q_f32(dsts[b] + row_off, acc[b]);
    return;
#endif
#elif defined(__AVX2__) && defined(__FMA__)
    if (B == 1) {
        dot_q4_K_q8_K_4r(n, dsts[0] + row_off, vx0, vx1, vx2, vx3, ys[0]);
        return;
    }
    // Zero-spill AVX2 (<=12 YMMs live): outer row x inner 4 tokens + fused vpmaddwd(vsc16) (zero vpmulld!)
    const BlockQ4_K * xs[4] = {
        static_cast<const BlockQ4_K *>(vx0), static_cast<const BlockQ4_K *>(vx1),
        static_cast<const BlockQ4_K *>(vx2), static_cast<const BlockQ4_K *>(vx3)
    };
    const int nb = n / 256;
    const __m256i m4b = _mm256_set1_epi8(0x0F);
    for (int r = 0; r < 4; ++r) {
        const BlockQ4_K * xr = xs[r];
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int i = 0; i < nb; ++i) {
            if (i + 2 < nb) _mm_prefetch(reinterpret_cast<const char *>(xr + i + 2), _MM_HINT_T0);
            const float dx  = fp16_to_fp32(xr[i].d);
            const float dmx = fp16_to_fp32(xr[i].dmin);
            __m256i sum0 = _mm256_setzero_si256();
            __m256i sum1 = _mm256_setzero_si256();
            __m256i sum2 = _mm256_setzero_si256();
            __m256i sum3 = _mm256_setzero_si256();
            int32_t sm0 = 0, sm1 = 0, sm2 = 0, sm3 = 0;
            const uint8_t * q4 = xr[i].qs;
            int is = 0;
            for (int j = 0; j < 4; ++j) {
                uint8_t sc1, m1, sc2, m2;
                get_scale_min_k4(is + 0, xr[i].scales, &sc1, &m1);
                get_scale_min_k4(is + 1, xr[i].scales, &sc2, &m2);
                const __m256i vsc1 = _mm256_set1_epi16(sc1);
                const __m256i vsc2 = _mm256_set1_epi16(sc2);
                const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q4 + j * 32));
                const __m256i qlo = _mm256_and_si256(raw, m4b);
                const __m256i qhi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), m4b);
                auto step_tok = [&](const BlockQ8_K & yb, __m256i & sv, int32_t & sm) {
                    const int8_t * q8 = yb.qs + j * 64;
                    sm += m1 * (yb.bsums[2 * is + 0] + yb.bsums[2 * is + 1])
                        + m2 * (yb.bsums[2 * is + 2] + yb.bsums[2 * is + 3]);
                    sv = _mm256_add_epi32(sv, _mm256_madd_epi16(_mm256_maddubs_epi16(qlo, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q8 +  0))), vsc1));
                    sv = _mm256_add_epi32(sv, _mm256_madd_epi16(_mm256_maddubs_epi16(qhi, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q8 + 32))), vsc2));
                };
                step_tok(ys[0][i], sum0, sm0);
                step_tok(ys[1][i], sum1, sm1);
                if (B >= 3) step_tok(ys[2][i], sum2, sm2);
                if (B == 4) step_tok(ys[3][i], sum3, sm3);
                is += 2;
            }
            acc[0] = std::fmaf(dx * ys[0][i].d, static_cast<float>(avx2_hsum_epi32(sum0)), acc[0]);
            acc[0] = std::fmaf(-(dmx * ys[0][i].d), static_cast<float>(sm0), acc[0]);
            acc[1] = std::fmaf(dx * ys[1][i].d, static_cast<float>(avx2_hsum_epi32(sum1)), acc[1]);
            acc[1] = std::fmaf(-(dmx * ys[1][i].d), static_cast<float>(sm1), acc[1]);
            if (B >= 3) {
                acc[2] = std::fmaf(dx * ys[2][i].d, static_cast<float>(avx2_hsum_epi32(sum2)), acc[2]);
                acc[2] = std::fmaf(-(dmx * ys[2][i].d), static_cast<float>(sm2), acc[2]);
            }
            if (B == 4) {
                acc[3] = std::fmaf(dx * ys[3][i].d, static_cast<float>(avx2_hsum_epi32(sum3)), acc[3]);
                acc[3] = std::fmaf(-(dmx * ys[3][i].d), static_cast<float>(sm3), acc[3]);
            }
        }
        for (int b = 0; b < B; ++b) dsts[b][row_off + r] = acc[b];
    }
#else
    for (int b = 0; b < B; ++b) dot_q4_K_q8_K_4r(n, dsts[b] + row_off, vx0, vx1, vx2, vx3, ys[b]);
#endif
}

inline void dot_q5_K_q8_K_4r_bn(int n, int B, float * const * dsts, int row_off,
                                const void * vx0, const void * vx1,
                                const void * vx2, const void * vx3,
                                const BlockQ8_K * const * ys) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    if (B == 1) {
        dot_q5_K_q8_K_4r(n, dsts[0] + row_off, vx0, vx1, vx2, vx3, ys[0]);
        return;
    }
    const BlockQ5_K * xs[4] = {
        static_cast<const BlockQ5_K *>(vx0), static_cast<const BlockQ5_K *>(vx1),
        static_cast<const BlockQ5_K *>(vx2), static_cast<const BlockQ5_K *>(vx3)
    };
    const int nb = n / 256;
    const uint8x16_t m4b = vdupq_n_u8(0x0F);
    const uint8x16_t c16 = vdupq_n_u8(16);
    float32x4_t acc[4] = { vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0) };

#if defined(__ARM_FEATURE_MATMUL_INT8)
    auto pack2_lo = [](int8x16_t a, int8x16_t b) -> int8x16_t {
        return vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
    };
    auto pack2_hi = [](int8x16_t a, int8x16_t b) -> int8x16_t {
        return vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
    };
    const BlockQ8_K * y3 = (B == 4) ? ys[3] : ys[B - 1];
    for (int i = 0; i < nb; ++i) {
        if (i + 2 < nb) {
            prefetch_l1(xs[0] + i + 2); prefetch_l1(xs[1] + i + 2);
            prefetch_l1(xs[2] + i + 2); prefetch_l1(xs[3] + i + 2);
        }
        const uint16_t hd[4]  = { xs[0][i].d,    xs[1][i].d,    xs[2][i].d,    xs[3][i].d    };
        const uint16_t hdm[4] = { xs[0][i].dmin, xs[1][i].dmin, xs[2][i].dmin, xs[3][i].dmin };
        const float32x4_t vd_b  = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(hd)));
        const float32x4_t vdm_b = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(hdm)));
        int32x4_t sumi[4] = { vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0) };
        int32x4_t smin[4] = { vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0) };

        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < 4; ++j) {
            const int is = 2 * j;
            const uint8x16_t mu1 = vdupq_n_u8(u1);
            const uint8x16_t mu2 = vdupq_n_u8(u2);
            int32_t sc1[4], m1[4], sc2[4], m2[4];
            int8x16_t w1a[4], w1b[4], w2a[4], w2b[4];
            for (int r = 0; r < 4; ++r) {
                uint8_t s1u, m1u, s2u, m2u;
                get_scale_min_k4(is + 0, xs[r][i].scales, &s1u, &m1u);
                get_scale_min_k4(is + 1, xs[r][i].scales, &s2u, &m2u);
                sc1[r] = s1u; m1[r] = m1u; sc2[r] = s2u; m2[r] = m2u;
                const uint8_t * ql = xs[r][i].qs + j * 32;
                const uint8_t * qh = xs[r][i].qh;
                const uint8x16_t b0 = vld1q_u8(ql +  0);
                const uint8x16_t b1 = vld1q_u8(ql + 16);
                const uint8x16_t h0 = vld1q_u8(qh +  0);
                const uint8x16_t h1 = vld1q_u8(qh + 16);
                w1a[r] = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(b0, m4b), vandq_u8(vtstq_u8(h0, mu1), c16)));
                w1b[r] = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(b1, m4b), vandq_u8(vtstq_u8(h1, mu1), c16)));
                w2a[r] = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(b0, 4), vandq_u8(vtstq_u8(h0, mu2), c16)));
                w2b[r] = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(b1, 4), vandq_u8(vtstq_u8(h1, mu2), c16)));
            }
            const int32x4_t vsc1 = vld1q_s32(sc1), vsc2 = vld1q_s32(sc2);
            const int32x4_t vm1  = vld1q_s32(m1),  vm2  = vld1q_s32(m2);
            for (int b = 0; b < B; ++b) {
                const int32_t bs1 = ys[b][i].bsums[2 * is + 0] + ys[b][i].bsums[2 * is + 1];
                const int32_t bs2 = ys[b][i].bsums[2 * is + 2] + ys[b][i].bsums[2 * is + 3];
                smin[b] = vmlaq_n_s32(smin[b], vm1, bs1);
                smin[b] = vmlaq_n_s32(smin[b], vm2, bs2);
            }

            const int8x16_t a01_1a0 = pack2_lo(w1a[0], w1a[1]), a01_1a1 = pack2_hi(w1a[0], w1a[1]);
            const int8x16_t a01_1b0 = pack2_lo(w1b[0], w1b[1]), a01_1b1 = pack2_hi(w1b[0], w1b[1]);
            const int8x16_t a23_1a0 = pack2_lo(w1a[2], w1a[3]), a23_1a1 = pack2_hi(w1a[2], w1a[3]);
            const int8x16_t a23_1b0 = pack2_lo(w1b[2], w1b[3]), a23_1b1 = pack2_hi(w1b[2], w1b[3]);

            const int8x16_t a01_2a0 = pack2_lo(w2a[0], w2a[1]), a01_2a1 = pack2_hi(w2a[0], w2a[1]);
            const int8x16_t a01_2b0 = pack2_lo(w2b[0], w2b[1]), a01_2b1 = pack2_hi(w2b[0], w2b[1]);
            const int8x16_t a23_2a0 = pack2_lo(w2a[2], w2a[3]), a23_2a1 = pack2_hi(w2a[2], w2a[3]);
            const int8x16_t a23_2b0 = pack2_lo(w2b[2], w2b[3]), a23_2b1 = pack2_hi(w2b[2], w2b[3]);

            auto do_pair = [&](int p0, const BlockQ8_K * ya, const BlockQ8_K * yb, bool write_second) {
                const int8_t * q8a = ya[i].qs + j * 64;
                const int8_t * q8b = yb[i].qs + j * 64;
                const int8x16_t y0a = vld1q_s8(q8a +  0), y0b = vld1q_s8(q8b +  0);
                const int8x16_t y1a = vld1q_s8(q8a + 16), y1b = vld1q_s8(q8b + 16);
                const int8x16_t y2a = vld1q_s8(q8a + 32), y2b = vld1q_s8(q8b + 32);
                const int8x16_t y3a = vld1q_s8(q8a + 48), y3b = vld1q_s8(q8b + 48);

                const int8x16_t b1a0 = pack2_lo(y0a, y0b), b1a1 = pack2_hi(y0a, y0b);
                const int8x16_t b1b0 = pack2_lo(y1a, y1b), b1b1 = pack2_hi(y1a, y1b);
                int32x4_t c01 = vmmlaq_s32(vdupq_n_s32(0), a01_1a0, b1a0);
                c01 = vmmlaq_s32(c01, a01_1a1, b1a1);
                c01 = vmmlaq_s32(c01, a01_1b0, b1b0);
                c01 = vmmlaq_s32(c01, a01_1b1, b1b1);
                int32x4_t c23 = vmmlaq_s32(vdupq_n_s32(0), a23_1a0, b1a0);
                c23 = vmmlaq_s32(c23, a23_1a1, b1a1);
                c23 = vmmlaq_s32(c23, a23_1b0, b1b0);
                c23 = vmmlaq_s32(c23, a23_1b1, b1b1);
                sumi[p0] = vmlaq_s32(sumi[p0], vuzp1q_s32(c01, c23), vsc1);
                if (write_second) sumi[p0 + 1] = vmlaq_s32(sumi[p0 + 1], vuzp2q_s32(c01, c23), vsc1);

                const int8x16_t b2a0 = pack2_lo(y2a, y2b), b2a1 = pack2_hi(y2a, y2b);
                const int8x16_t b2b0 = pack2_lo(y3a, y3b), b2b1 = pack2_hi(y3a, y3b);
                int32x4_t d01 = vmmlaq_s32(vdupq_n_s32(0), a01_2a0, b2a0);
                d01 = vmmlaq_s32(d01, a01_2a1, b2a1);
                d01 = vmmlaq_s32(d01, a01_2b0, b2b0);
                d01 = vmmlaq_s32(d01, a01_2b1, b2b1);
                int32x4_t d23 = vmmlaq_s32(vdupq_n_s32(0), a23_2a0, b2a0);
                d23 = vmmlaq_s32(d23, a23_2a1, b2a1);
                d23 = vmmlaq_s32(d23, a23_2b0, b2b0);
                d23 = vmmlaq_s32(d23, a23_2b1, b2b1);
                sumi[p0] = vmlaq_s32(sumi[p0], vuzp1q_s32(d01, d23), vsc2);
                if (write_second) sumi[p0 + 1] = vmlaq_s32(sumi[p0 + 1], vuzp2q_s32(d01, d23), vsc2);
            };
            do_pair(0, ys[0], ys[1], true);
            if (B >= 3) do_pair(2, ys[2], y3, B == 4);
            u1 <<= 2; u2 <<= 2;
        }
        for (int b = 0; b < B; ++b) {
            const float dy = ys[b][i].d;
            acc[b] = vfmaq_f32(acc[b], vcvtq_f32_s32(sumi[b]), vmulq_n_f32(vd_b, dy));
            acc[b] = vfmsq_f32(acc[b], vcvtq_f32_s32(smin[b]), vmulq_n_f32(vdm_b, dy));
        }
    }
    for (int b = 0; b < B; ++b) vst1q_f32(dsts[b] + row_off, acc[b]);
    return;
#else
    for (int i = 0; i < nb; ++i) {
        if (i + 2 < nb) {
            prefetch_l1(xs[0] + i + 2); prefetch_l1(xs[1] + i + 2);
            prefetch_l1(xs[2] + i + 2); prefetch_l1(xs[3] + i + 2);
        }
        const uint16_t hd[4]  = { xs[0][i].d,    xs[1][i].d,    xs[2][i].d,    xs[3][i].d    };
        const uint16_t hdm[4] = { xs[0][i].dmin, xs[1][i].dmin, xs[2][i].dmin, xs[3][i].dmin };
        const float32x4_t vd_b  = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(hd)));
        const float32x4_t vdm_b = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(hdm)));
        int32x4_t sumi[4] = { vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0) };
        int32x4_t smin[4] = { vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0) };
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < 4; ++j) {
            const int is = 2 * j;
            const uint8x16_t mu1 = vdupq_n_u8(u1);
            const uint8x16_t mu2 = vdupq_n_u8(u2);
            int32_t sc1[4], m1[4], sc2[4], m2[4];
            int8x16_t w1a[4], w1b[4], w2a[4], w2b[4];
            for (int r = 0; r < 4; ++r) {
                uint8_t s1u, m1u, s2u, m2u;
                get_scale_min_k4(is + 0, xs[r][i].scales, &s1u, &m1u);
                get_scale_min_k4(is + 1, xs[r][i].scales, &s2u, &m2u);
                sc1[r] = s1u; m1[r] = m1u; sc2[r] = s2u; m2[r] = m2u;
                const uint8_t * ql = xs[r][i].qs + j * 32;
                const uint8_t * qh = xs[r][i].qh;
                const uint8x16_t b0 = vld1q_u8(ql +  0);
                const uint8x16_t b1 = vld1q_u8(ql + 16);
                const uint8x16_t h0 = vld1q_u8(qh +  0);
                const uint8x16_t h1 = vld1q_u8(qh + 16);
                w1a[r] = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(b0, m4b), vandq_u8(vtstq_u8(h0, mu1), c16)));
                w1b[r] = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(b1, m4b), vandq_u8(vtstq_u8(h1, mu1), c16)));
                w2a[r] = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(b0, 4), vandq_u8(vtstq_u8(h0, mu2), c16)));
                w2b[r] = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(b1, 4), vandq_u8(vtstq_u8(h1, mu2), c16)));
            }
            const int32x4_t vsc1 = vld1q_s32(sc1), vsc2 = vld1q_s32(sc2);
            const int32x4_t vm1  = vld1q_s32(m1),  vm2  = vld1q_s32(m2);
            for (int b = 0; b < B; ++b) {
                const int8_t * q8 = ys[b][i].qs + j * 64;
                const int8x16_t y0 = vld1q_s8(q8 +  0), y1 = vld1q_s8(q8 + 16);
                const int8x16_t y2 = vld1q_s8(q8 + 32), y3 = vld1q_s8(q8 + 48);
                int32x4_t p1[4], p2[4];
                for (int r = 0; r < 4; ++r) {
                    p1[r] = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w1a[r], y0), w1b[r], y1);
                    p2[r] = vdotq_s32(vdotq_s32(vdupq_n_s32(0), w2a[r], y2), w2b[r], y3);
                }
                sumi[b] = vmlaq_s32(sumi[b], vpaddq_s32(vpaddq_s32(p1[0], p1[1]), vpaddq_s32(p1[2], p1[3])), vsc1);
                sumi[b] = vmlaq_s32(sumi[b], vpaddq_s32(vpaddq_s32(p2[0], p2[1]), vpaddq_s32(p2[2], p2[3])), vsc2);
                const int32_t bs1 = ys[b][i].bsums[2 * is + 0] + ys[b][i].bsums[2 * is + 1];
                const int32_t bs2 = ys[b][i].bsums[2 * is + 2] + ys[b][i].bsums[2 * is + 3];
                smin[b] = vmlaq_n_s32(smin[b], vm1, bs1);
                smin[b] = vmlaq_n_s32(smin[b], vm2, bs2);
            }
            u1 <<= 2; u2 <<= 2;
        }
        for (int b = 0; b < B; ++b) {
            const float dy = ys[b][i].d;
            acc[b] = vfmaq_f32(acc[b], vcvtq_f32_s32(sumi[b]), vmulq_n_f32(vd_b, dy));
            acc[b] = vfmsq_f32(acc[b], vcvtq_f32_s32(smin[b]), vmulq_n_f32(vdm_b, dy));
        }
    }
    for (int b = 0; b < B; ++b) vst1q_f32(dsts[b] + row_off, acc[b]);
    return;
#endif
#else
    for (int b = 0; b < B; ++b) dot_q5_K_q8_K_4r(n, dsts[b] + row_off, vx0, vx1, vx2, vx3, ys[b]);
#endif
}

inline void dot_q6_K_q8_K_4r_bn(int n, int B, float * const * dsts, int row_off,
                                const void * vx0, const void * vx1,
                                const void * vx2, const void * vx3,
                                const BlockQ8_K * const * ys) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    if (B == 1) {
        dot_q6_K_q8_K_4r(n, dsts[0] + row_off, vx0, vx1, vx2, vx3, ys[0]);
        return;
    }
    const BlockQ6_K * xs[4] = {
        static_cast<const BlockQ6_K *>(vx0), static_cast<const BlockQ6_K *>(vx1),
        static_cast<const BlockQ6_K *>(vx2), static_cast<const BlockQ6_K *>(vx3)
    };
    const int nb = n / 256;
    const uint8x16_t m4  = vdupq_n_u8(0x0F);
    const uint8x16_t m03 = vdupq_n_u8(0x03);
    const uint8x16_t m0C = vdupq_n_u8(0x0C);
    const uint8x16_t m30 = vdupq_n_u8(0x30);
    const uint8x16_t mC0 = vdupq_n_u8(0xC0);
    const int8x16_t  v32 = vdupq_n_s8(32);
    float32x4_t acc[4] = { vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0) };

#if defined(__ARM_FEATURE_MATMUL_INT8)
    auto pack2_lo = [](int8x16_t a, int8x16_t b) -> int8x16_t {
        return vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
    };
    auto pack2_hi = [](int8x16_t a, int8x16_t b) -> int8x16_t {
        return vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)));
    };
    const BlockQ8_K * y3 = (B == 4) ? ys[3] : ys[B - 1];
    for (int i = 0; i < nb; ++i) {
        if (i + 2 < nb) {
            prefetch_l1(xs[0] + i + 2); prefetch_l1(xs[1] + i + 2);
            prefetch_l1(xs[2] + i + 2); prefetch_l1(xs[3] + i + 2);
        }
        const uint16_t hd[4] = { xs[0][i].d, xs[1][i].d, xs[2][i].d, xs[3][i].d };
        const float32x4_t vd_b = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(hd)));
        int32x4_t sumi[4] = { vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0) };

        for (int n128 = 0; n128 < 2; ++n128) {
            for (int is = 0; is < 2; ++is) {
                int32_t sc0[4], sc2[4], sc4[4], sc6[4];
                const uint8_t * ql_p[4], * qh_p[4];
                for (int r = 0; r < 4; ++r) {
                    ql_p[r] = xs[r][i].ql + n128 * 64 + 16 * is;
                    qh_p[r] = xs[r][i].qh + n128 * 32 + 16 * is;
                    const int8_t * sc = xs[r][i].scales + n128 * 8 + is;
                    sc0[r] = sc[0]; sc2[r] = sc[2]; sc4[r] = sc[4]; sc6[r] = sc[6];
                }
                // Process 1 of 4 sub-blocks at a time (keeps live NEON regs <= 18 instead of 34 -> eliminates register spills!)
                auto smmla_sub = [&](const int8x16_t w[4], int yoff, int32x4_t vsc) {
                    const int8x16_t a01l = pack2_lo(w[0], w[1]), a01h = pack2_hi(w[0], w[1]);
                    const int8x16_t a23l = pack2_lo(w[2], w[3]), a23h = pack2_hi(w[2], w[3]);
                    auto pair_go = [&](int p0, const BlockQ8_K * ya, const BlockQ8_K * yb, bool wr2) {
                        const int8x16_t va = vld1q_s8(ya[i].qs + n128 * 128 + yoff + 16 * is);
                        const int8x16_t vb = vld1q_s8(yb[i].qs + n128 * 128 + yoff + 16 * is);
                        const int8x16_t bl = pack2_lo(va, vb), bh = pack2_hi(va, vb);
                        int32x4_t c01 = vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), a01l, bl), a01h, bh);
                        int32x4_t c23 = vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), a23l, bl), a23h, bh);
                        sumi[p0] = vmlaq_s32(sumi[p0], vuzp1q_s32(c01, c23), vsc);
                        if (wr2) sumi[p0 + 1] = vmlaq_s32(sumi[p0 + 1], vuzp2q_s32(c01, c23), vsc);
                    };
                    pair_go(0, ys[0], ys[1], true);
                    if (B >= 3) pair_go(2, ys[2], y3, B == 4);
                };
                int8x16_t qw[4];
                for (int r = 0; r < 4; ++r) {
                    qw[r] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(vld1q_u8(ql_p[r]), m4), vshlq_n_u8(vandq_u8(vld1q_u8(qh_p[r]), m03), 4))), v32);
                }
                smmla_sub(qw, 0, vld1q_s32(sc0));
                for (int r = 0; r < 4; ++r) {
                    qw[r] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(vld1q_u8(ql_p[r] + 32), m4), vshlq_n_u8(vandq_u8(vld1q_u8(qh_p[r]), m0C), 2))), v32);
                }
                smmla_sub(qw, 32, vld1q_s32(sc2));
                for (int r = 0; r < 4; ++r) {
                    qw[r] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(vld1q_u8(ql_p[r]), 4), vandq_u8(vld1q_u8(qh_p[r]), m30))), v32);
                }
                smmla_sub(qw, 64, vld1q_s32(sc4));
                for (int r = 0; r < 4; ++r) {
                    qw[r] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(vld1q_u8(ql_p[r] + 32), 4), vshrq_n_u8(vandq_u8(vld1q_u8(qh_p[r]), mC0), 2))), v32);
                }
                smmla_sub(qw, 96, vld1q_s32(sc6));
            }
        }
        for (int b = 0; b < B; ++b) {
            acc[b] = vfmaq_f32(acc[b], vcvtq_f32_s32(sumi[b]), vmulq_n_f32(vd_b, ys[b][i].d));
        }
    }
    for (int b = 0; b < B; ++b) vst1q_f32(dsts[b] + row_off, acc[b]);
    return;
#else
    for (int i = 0; i < nb; ++i) {
        if (i + 2 < nb) {
            prefetch_l1(xs[0] + i + 2); prefetch_l1(xs[1] + i + 2);
            prefetch_l1(xs[2] + i + 2); prefetch_l1(xs[3] + i + 2);
        }
        const uint16_t hd[4] = { xs[0][i].d, xs[1][i].d, xs[2][i].d, xs[3][i].d };
        const float32x4_t vd_b = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(hd)));
        int32x4_t sumi[4] = { vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0) };
        for (int n128 = 0; n128 < 2; ++n128) {
            for (int is = 0; is < 2; ++is) {
                int8x16_t q1[4], q2[4], q3[4], q4[4];
                int32_t sc0[4], sc2[4], sc4[4], sc6[4];
                for (int r = 0; r < 4; ++r) {
                    const uint8_t * ql = xs[r][i].ql + n128 * 64 + 16 * is;
                    const uint8_t * qh = xs[r][i].qh + n128 * 32 + 16 * is;
                    const int8_t  * sc = xs[r][i].scales + n128 * 8 + is;
                    sc0[r] = sc[0]; sc2[r] = sc[2]; sc4[r] = sc[4]; sc6[r] = sc[6];
                    const uint8x16_t ql0 = vld1q_u8(ql), ql1 = vld1q_u8(ql + 32), qh0 = vld1q_u8(qh);
                    q1[r] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0, m4), vshlq_n_u8(vandq_u8(qh0, m03), 4))), v32);
                    q2[r] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1, m4), vshlq_n_u8(vandq_u8(qh0, m0C), 2))), v32);
                    q3[r] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql0, 4), vandq_u8(qh0, m30))), v32);
                    q4[r] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(ql1, 4), vshrq_n_u8(vandq_u8(qh0, mC0), 2))), v32);
                }
                const int32x4_t vsc0 = vld1q_s32(sc0), vsc2 = vld1q_s32(sc2);
                const int32x4_t vsc4 = vld1q_s32(sc4), vsc6 = vld1q_s32(sc6);
                for (int b = 0; b < B; ++b) {
                    const int8_t * q8 = ys[b][i].qs + n128 * 128 + 16 * is;
                    const int8x16_t y0 = vld1q_s8(q8 +  0), y1 = vld1q_s8(q8 + 32);
                    const int8x16_t y2 = vld1q_s8(q8 + 64), y3 = vld1q_s8(q8 + 96);
                    int32x4_t p1[4], p2[4], p3[4], p4[4];
                    for (int r = 0; r < 4; ++r) {
                        p1[r] = vdotq_s32(vdupq_n_s32(0), q1[r], y0);
                        p2[r] = vdotq_s32(vdupq_n_s32(0), q2[r], y1);
                        p3[r] = vdotq_s32(vdupq_n_s32(0), q3[r], y2);
                        p4[r] = vdotq_s32(vdupq_n_s32(0), q4[r], y3);
                    }
                    sumi[b] = vmlaq_s32(sumi[b], vpaddq_s32(vpaddq_s32(p1[0], p1[1]), vpaddq_s32(p1[2], p1[3])), vsc0);
                    sumi[b] = vmlaq_s32(sumi[b], vpaddq_s32(vpaddq_s32(p2[0], p2[1]), vpaddq_s32(p2[2], p2[3])), vsc2);
                    sumi[b] = vmlaq_s32(sumi[b], vpaddq_s32(vpaddq_s32(p3[0], p3[1]), vpaddq_s32(p3[2], p3[3])), vsc4);
                    sumi[b] = vmlaq_s32(sumi[b], vpaddq_s32(vpaddq_s32(p4[0], p4[1]), vpaddq_s32(p4[2], p4[3])), vsc6);
                }
            }
        }
        for (int b = 0; b < B; ++b) {
            acc[b] = vfmaq_f32(acc[b], vcvtq_f32_s32(sumi[b]), vmulq_n_f32(vd_b, ys[b][i].d));
        }
    }
    for (int b = 0; b < B; ++b) vst1q_f32(dsts[b] + row_off, acc[b]);
    return;
#endif
#elif defined(__AVX2__) && defined(__FMA__)
    if (B == 1) {
        dot_q6_K_q8_K_4r(n, dsts[0] + row_off, vx0, vx1, vx2, vx3, ys[0]);
        return;
    }
    // Zero-spill AVX2 (<=13 YMMs live): outer row x inner 4 tokens + fused vpmaddwd(vsc16) (zero vpmulld!)
    const BlockQ6_K * xs[4] = {
        static_cast<const BlockQ6_K *>(vx0), static_cast<const BlockQ6_K *>(vx1),
        static_cast<const BlockQ6_K *>(vx2), static_cast<const BlockQ6_K *>(vx3)
    };
    const int nb = n / 256;
    const __m256i m4b = _mm256_set1_epi8(0x0F);
    const __m256i m03 = _mm256_set1_epi8(0x03);
    const __m256i m0C = _mm256_set1_epi8(0x0C);
    const __m256i m30 = _mm256_set1_epi8(0x30);
    for (int r = 0; r < 4; ++r) {
        const BlockQ6_K * xr = xs[r];
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int i = 0; i < nb; ++i) {
            if (i + 2 < nb) _mm_prefetch(reinterpret_cast<const char *>(xr + i + 2), _MM_HINT_T0);
            const float dx = fp16_to_fp32(xr[i].d);
            const __m256i sc16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i *>(xr[i].scales)));
            int32_t sum_b[4] = {0, 0, 0, 0};
            for (int b = 0; b < B; ++b) {
                sum_b[b] = avx2_hsum_epi32(_mm256_madd_epi16(sc16, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(ys[b][i].bsums))));
            }
            __m256i sum0 = _mm256_setzero_si256();
            __m256i sum1 = _mm256_setzero_si256();
            __m256i sum2 = _mm256_setzero_si256();
            __m256i sum3 = _mm256_setzero_si256();
            for (int n128 = 0; n128 < 2; ++n128) {
                const uint8_t * ql = xr[i].ql + n128 * 64;
                const uint8_t * qh = xr[i].qh + n128 * 32;
                const int8_t  * sc = xr[i].scales + n128 * 8;
                const __m256i ql0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(ql +  0));
                const __m256i ql1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(ql + 32));
                const __m256i qh0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qh));
                auto dot_plane = [&](const __m256i & q, int yoff, int8_t s_lo, int8_t s_hi) {
                    const __m256i vsc = _mm256_set_m128i(_mm_set1_epi16(s_hi), _mm_set1_epi16(s_lo));
                    const int off = n128 * 128 + yoff;
                    sum0 = _mm256_add_epi32(sum0, _mm256_madd_epi16(_mm256_maddubs_epi16(q, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(ys[0][i].qs + off))), vsc));
                    sum1 = _mm256_add_epi32(sum1, _mm256_madd_epi16(_mm256_maddubs_epi16(q, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(ys[1][i].qs + off))), vsc));
                    if (B >= 3) sum2 = _mm256_add_epi32(sum2, _mm256_madd_epi16(_mm256_maddubs_epi16(q, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(ys[2][i].qs + off))), vsc));
                    if (B == 4) sum3 = _mm256_add_epi32(sum3, _mm256_madd_epi16(_mm256_maddubs_epi16(q, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(ys[3][i].qs + off))), vsc));
                };
                dot_plane(_mm256_or_si256(_mm256_and_si256(ql0, m4b), _mm256_slli_epi16(_mm256_and_si256(qh0, m03), 4)),  0, sc[0], sc[1]);
                dot_plane(_mm256_or_si256(_mm256_and_si256(ql1, m4b), _mm256_slli_epi16(_mm256_and_si256(qh0, m0C), 2)), 32, sc[2], sc[3]);
                dot_plane(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), m4b), _mm256_and_si256(qh0, m30)), 64, sc[4], sc[5]);
                dot_plane(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), m4b), _mm256_and_si256(_mm256_srli_epi16(qh0, 2), m30)), 96, sc[6], sc[7]);
            }
            acc[0] = std::fmaf(dx * ys[0][i].d, static_cast<float>(avx2_hsum_epi32(sum0) - 32 * sum_b[0]), acc[0]);
            acc[1] = std::fmaf(dx * ys[1][i].d, static_cast<float>(avx2_hsum_epi32(sum1) - 32 * sum_b[1]), acc[1]);
            if (B >= 3) acc[2] = std::fmaf(dx * ys[2][i].d, static_cast<float>(avx2_hsum_epi32(sum2) - 32 * sum_b[2]), acc[2]);
            if (B == 4) acc[3] = std::fmaf(dx * ys[3][i].d, static_cast<float>(avx2_hsum_epi32(sum3) - 32 * sum_b[3]), acc[3]);
        }
        for (int b = 0; b < B; ++b) dsts[b][row_off + r] = acc[b];
    }
#else
    for (int b = 0; b < B; ++b) dot_q6_K_q8_K_4r(n, dsts[b] + row_off, vx0, vx1, vx2, vx3, ys[b]);
#endif
}

// Generic batched matvec across B tokens (L1D-tiled ARMv8.6 i8mm SMMLA for Q8_0, Q4_0, Q4_K, Q6_K + L1-tiled fallback!)
inline void matvec_rows_batch(TensorType type, const uint8_t * base, size_t row_stride, int k,
                              int r0, int r1, const float * const * x_f32,
                              const BlockQ8_0 * const * x_q8, const BlockQ8_K * const * x_q8k,
                              int B, float * const * dsts) {
    const bool strm_w = (B <= 8) && streaming_weight_prefetch_enabled();
    if (B == 1) {
        matvec_rows(type, base, row_stride, k, r0, r1,
                    x_f32 ? x_f32[0] : nullptr,
                    x_q8 ? x_q8[0] : nullptr,
                    x_q8k ? x_q8k[0] : nullptr, dsts[0]);
        return;
    }
    if (type == TensorType::Q4_K && x_q8k != nullptr) {
        int r = r0;
        for (; r + 3 < r1; r += 4) {
            const uint8_t * p = base + r * row_stride;
            for (int b0 = 0; b0 < B; b0 += 4) {
                const int bn = std::min(4, B - b0);
                dot_q4_K_q8_K_4r_bn(k, bn, dsts + b0, r, p, p + row_stride, p + 2 * row_stride, p + 3 * row_stride, x_q8k + b0);
            }
        }
        for (; r < r1; ++r) {
            const uint8_t * p = base + r * row_stride;
            for (int b = 0; b < B; ++b) dsts[b][r] = dot_q4_K_q8_K_1r(k, p, x_q8k[b]);
        }
        return;
    }
    if (type == TensorType::Q5_K && x_q8k != nullptr) {
        int r = r0;
        for (; r + 3 < r1; r += 4) {
            const uint8_t * p = base + r * row_stride;
            for (int b0 = 0; b0 < B; b0 += 4) {
                const int bn = std::min(4, B - b0);
                dot_q5_K_q8_K_4r_bn(k, bn, dsts + b0, r, p, p + row_stride, p + 2 * row_stride, p + 3 * row_stride, x_q8k + b0);
            }
        }
        for (; r < r1; ++r) {
            const uint8_t * p = base + r * row_stride;
            for (int b = 0; b < B; ++b) dsts[b][r] = dot_q5_K_q8_K_1r(k, p, x_q8k[b]);
        }
        return;
    }
    if (type == TensorType::Q6_K && x_q8k != nullptr) {
        int r = r0;
        for (; r + 3 < r1; r += 4) {
            const uint8_t * p = base + r * row_stride;
            for (int b0 = 0; b0 < B; b0 += 4) {
                const int bn = std::min(4, B - b0);
                dot_q6_K_q8_K_4r_bn(k, bn, dsts + b0, r, p, p + row_stride, p + 2 * row_stride, p + 3 * row_stride, x_q8k + b0);
            }
        }
        for (; r < r1; ++r) {
            const uint8_t * p = base + r * row_stride;
            for (int b = 0; b < B; ++b) dsts[b][r] = dot_q6_K_q8_K_1r(k, p, x_q8k[b]);
        }
        return;
    }
    if (type == TensorType::Q8_0 && x_q8 != nullptr) {
        int r = r0;
        for (; r + 3 < r1; r += 4) {
            const uint8_t * p = base + r * row_stride;
            for (int b0 = 0; b0 < B; b0 += 4) {
                const int bn = std::min(4, B - b0);
                dot_q8_0_q8_0_4r_bn(k, bn, dsts + b0, r, p, p + row_stride, p + 2 * row_stride, p + 3 * row_stride, x_q8 + b0, strm_w);
            }
        }
        for (; r < r1; ++r) {
            const uint8_t * p = base + r * row_stride;
            for (int b = 0; b < B; ++b) dsts[b][r] = dot_q8_0_q8_0_1r(k, p, x_q8[b]);
        }
        return;
    }
    if (type == TensorType::Q4_0 && x_q8 != nullptr) {
        int r = r0;
        for (; r + 3 < r1; r += 4) {
            const uint8_t * p = base + r * row_stride;
            for (int b0 = 0; b0 < B; b0 += 4) {
                const int bn = std::min(4, B - b0);
                dot_q4_0_q8_0_4r_bn(k, bn, dsts + b0, r, p, p + row_stride, p + 2 * row_stride, p + 3 * row_stride, x_q8 + b0, strm_w);
            }
        }
        for (; r < r1; ++r) {
            const uint8_t * p = base + r * row_stride;
            for (int b = 0; b < B; ++b) dsts[b][r] = dot_q4_0_q8_0_1r(k, p, x_q8[b]);
        }
        return;
    }
    // Tile rows by 16 so the weight slice stays hot in L1D across all B tokens!
    for (int rr = r0; rr < r1; rr += 16) {
        const int re = std::min(rr + 16, r1);
        for (int b = 0; b < B; ++b) {
            matvec_rows(type, base, row_stride, k, rr, re,
                        x_f32 ? x_f32[b] : nullptr,
                        x_q8 ? x_q8[b] : nullptr,
                        x_q8k ? x_q8k[b] : nullptr, dsts[b]);
        }
    }
}

} // namespace qc

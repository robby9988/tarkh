#pragma once

// ============================================================================
// DeltaNet 1 MiB On-Chip L2 Single-Pass Head-Tiled Fused Recurrence Kernel
// Target: Snapdragon 8 Elite (SM8750-AB, Oryon v2: 12 MB L2/cluster, 96-128 KB L1D,
//         ARMv8.6-A + FP16 + dotprod + i8mm; strictly NO SVE2 / SME).
//
// Alignment with quanta_core/qwen4exp.hpp (Qwen4-35B-A3B):
//   - 30 Gated DeltaNet layers, nv = 32 (ssm_dt_rank), nk = 16 (ssm_n_group),
//     dk = dv = 128 (ssm_d_state), hk = hv % nk.
//   - State layout: S[hv][j][i] (row j in [0, dv), col i in [0, dk)), FP16 = 32 KiB/head,
//     1 MiB/layer (fits 100% in 12 MB L2; 1 head = 32 KiB fits 100% in L1D).
//   - Exact recurrence order:
//       dot_k = decay * sum_i(S[j][i] * k[i])
//       dj    = (v[j] - dot_k) * beta
//       S[j][i] <- S[j][i] * decay + dj * k[i]
//       y[j]  = scale * sum_i(S_new[j][i] * q[i])
//       (optional) y[j] = y[j] * rsqrt(mean(y^2) + rms_eps) * ssm_nw[j] * sigmoid(z[j])
// ============================================================================

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace qc {
namespace onchip {

// Portable IEEE-754 binary16 <-> binary32 helpers (zero external deps)
inline float fp16_bits_to_f32(uint16_t h) noexcept {
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    __fp16 v;
    std::memcpy(&v, &h, sizeof(v));
    return static_cast<float>(v);
#else
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
#endif
}

inline uint16_t f32_to_fp16_bits(float f) noexcept {
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    const __fp16 v = static_cast<__fp16>(f);
    uint16_t h;
    std::memcpy(&h, &v, sizeof(h));
    return h;
#else
    uint32_t bits;
    std::memcpy(&bits, &f, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant = (mant | 0x00800000u) >> (1 - exp);
        return static_cast<uint16_t>(sign | ((mant + 0x00001000u) >> 13));
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    const uint32_t rounded = (mant + 0x00001000u);
    if (rounded & 0x00800000u) {
        const int32_t exp_inc = exp + 1;
        if (exp_inc >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
        return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp_inc) << 10));
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (rounded >> 13));
#endif
}

inline float sigmoid_fast(float x) noexcept {
    return 1.0f / (1.0f + std::exp(-x));
}

inline float softplus_fast(float x) noexcept {
    if (x > 20.0f) return x;
    if (x < -20.0f) return std::exp(x);
    return std::log1p(std::exp(x));
}

// Explicit ARM64 cache prefetch hints for L1D residency (no-op on non-ARM64)
inline void prefetch_l1_read(const void * ptr) noexcept {
#if defined(__aarch64__)
    __asm__ __volatile__("prfm pldl1keep, [%0]" :: "r"(ptr));
#else
    __builtin_prefetch(ptr, 0, 3);
#endif
}

inline void prefetch_l1_write(void * ptr) noexcept {
#if defined(__aarch64__)
    __asm__ __volatile__("prfm pstl1keep, [%0]" :: "r"(ptr));
#else
    __builtin_prefetch(ptr, 1, 3);
#endif
}

// Configuration matching Qwen4-35B-A3B defaults
struct DeltaNetConfig {
    int dk = 128;          // ssm_d_state (key/value dim per head)
    int nk = 16;           // ssm_n_group (Q/K heads)
    int nv = 32;           // ssm_dt_rank (V/Z/output heads)
    float rms_eps = 1e-6f;
    static constexpr int kMaxDk = 256;
};

struct DeltaNetTrafficStats {
    size_t state_bytes_read = 0;
    size_t state_bytes_written = 0;
    size_t total_state_bytes() const noexcept { return state_bytes_read + state_bytes_written; }
};

// ============================================================================
// Single-Head Single-Step Fused Recurrence (FP16 state stored as uint16_t)
// Loads each FP16 row ONCE into L1D/registers, performs decay + error +
// outer-product update + query dot product in FP32, writes FP16 row ONCE.
// Optional fused output RMSNorm + sigmoid gate when ssm_nw != nullptr && zh != nullptr.
// ============================================================================
inline void deltanet_head_step_fp16(int dk,
                                    uint16_t * __restrict S_fp16,
                                    const float * __restrict qh,
                                    const float * __restrict kh,
                                    const float * __restrict vh,
                                    const float * __restrict zh,
                                    const float * __restrict ssm_nw,
                                    float beta,
                                    float decay,
                                    float scale,
                                    float rms_eps,
                                    float * __restrict yh,
                                    bool write_back_state = true) noexcept {
    alignas(64) float srow_f32[DeltaNetConfig::kMaxDk];
    alignas(64) float y_local[DeltaNetConfig::kMaxDk];

#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    const float32x4_t v_dec = vdupq_n_f32(decay);
    for (int j = 0; j < dk; ++j) {
        __fp16 * srow = reinterpret_cast<__fp16 *>(S_fp16 + static_cast<size_t>(j) * dk);
        if (j + 2 < dk) {
            prefetch_l1_read(S_fp16 + static_cast<size_t>(j + 2) * dk);
            if (write_back_state) prefetch_l1_write(S_fp16 + static_cast<size_t>(j + 2) * dk);
        }

        // Single load of S[j] from FP16 -> FP32 scratch + dot(S[j], k)
        float32x4_t dk0 = vdupq_n_f32(0), dk1 = vdupq_n_f32(0);
        float32x4_t dk2 = vdupq_n_f32(0), dk3 = vdupq_n_f32(0);
        int i = 0;
        for (; i + 15 < dk; i += 16) {
            const float16x8_t h01 = vld1q_f16(srow + i + 0);
            const float16x8_t h23 = vld1q_f16(srow + i + 8);
            const float32x4_t s0 = vcvt_f32_f16(vget_low_f16(h01));
            const float32x4_t s1 = vcvt_f32_f16(vget_high_f16(h01));
            const float32x4_t s2 = vcvt_f32_f16(vget_low_f16(h23));
            const float32x4_t s3 = vcvt_f32_f16(vget_high_f16(h23));
            vst1q_f32(srow_f32 + i +  0, s0);
            vst1q_f32(srow_f32 + i +  4, s1);
            vst1q_f32(srow_f32 + i +  8, s2);
            vst1q_f32(srow_f32 + i + 12, s3);
            dk0 = vfmaq_f32(dk0, s0, vld1q_f32(kh + i +  0));
            dk1 = vfmaq_f32(dk1, s1, vld1q_f32(kh + i +  4));
            dk2 = vfmaq_f32(dk2, s2, vld1q_f32(kh + i +  8));
            dk3 = vfmaq_f32(dk3, s3, vld1q_f32(kh + i + 12));
        }
        float dot_k_tail = 0.0f;
        for (; i < dk; ++i) {
            const float sv = static_cast<float>(srow[i]);
            srow_f32[i] = sv;
            dot_k_tail += sv * kh[i];
        }
        const float dot_k = (vaddvq_f32(vaddq_f32(vaddq_f32(dk0, dk1), vaddq_f32(dk2, dk3))) + dot_k_tail) * decay;
        const float dj = (vh[j] - dot_k) * beta;
        const float32x4_t v_dj = vdupq_n_f32(dj);

        // Update in FP32 + fused dot(S_new[j], q) + single FP16 store
        float32x4_t dq0 = vdupq_n_f32(0), dq1 = vdupq_n_f32(0);
        float32x4_t dq2 = vdupq_n_f32(0), dq3 = vdupq_n_f32(0);
        i = 0;
        for (; i + 15 < dk; i += 16) {
            const float32x4_t s0 = vfmaq_f32(vmulq_f32(vld1q_f32(srow_f32 + i +  0), v_dec), v_dj, vld1q_f32(kh + i +  0));
            const float32x4_t s1 = vfmaq_f32(vmulq_f32(vld1q_f32(srow_f32 + i +  4), v_dec), v_dj, vld1q_f32(kh + i +  4));
            const float32x4_t s2 = vfmaq_f32(vmulq_f32(vld1q_f32(srow_f32 + i +  8), v_dec), v_dj, vld1q_f32(kh + i +  8));
            const float32x4_t s3 = vfmaq_f32(vmulq_f32(vld1q_f32(srow_f32 + i + 12), v_dec), v_dj, vld1q_f32(kh + i + 12));
            if (write_back_state) {
                vst1q_f16(srow + i + 0, vcombine_f16(vcvt_f16_f32(s0), vcvt_f16_f32(s1)));
                vst1q_f16(srow + i + 8, vcombine_f16(vcvt_f16_f32(s2), vcvt_f16_f32(s3)));
            }
            dq0 = vfmaq_f32(dq0, s0, vld1q_f32(qh + i +  0));
            dq1 = vfmaq_f32(dq1, s1, vld1q_f32(qh + i +  4));
            dq2 = vfmaq_f32(dq2, s2, vld1q_f32(qh + i +  8));
            dq3 = vfmaq_f32(dq3, s3, vld1q_f32(qh + i + 12));
        }
        float dot_q_tail = 0.0f;
        for (; i < dk; ++i) {
            const float sv = srow_f32[i] * decay + dj * kh[i];
            if (write_back_state) srow[i] = static_cast<__fp16>(sv);
            dot_q_tail += sv * qh[i];
        }
        y_local[j] = (vaddvq_f32(vaddq_f32(vaddq_f32(dq0, dq1), vaddq_f32(dq2, dq3))) + dot_q_tail) * scale;
    }
#else
    for (int j = 0; j < dk; ++j) {
        uint16_t * srow = S_fp16 + static_cast<size_t>(j) * dk;
        if (j + 2 < dk) {
            prefetch_l1_read(S_fp16 + static_cast<size_t>(j + 2) * dk);
            if (write_back_state) prefetch_l1_write(S_fp16 + static_cast<size_t>(j + 2) * dk);
        }
        float dot_k = 0.0f;
        for (int i = 0; i < dk; ++i) {
            const float sv = fp16_bits_to_f32(srow[i]);
            srow_f32[i] = sv;
            dot_k += sv * kh[i];
        }
        const float dj = (vh[j] - dot_k * decay) * beta;
        float dot_q = 0.0f;
        for (int i = 0; i < dk; ++i) {
            const float sv = srow_f32[i] * decay + dj * kh[i];
            if (write_back_state) srow[i] = f32_to_fp16_bits(sv);
            dot_q += sv * qh[i];
        }
        y_local[j] = dot_q * scale;
    }
#endif

    // Optional fused output RMSNorm + sigmoid gate (hot in L1D stack)
    if (ssm_nw != nullptr && zh != nullptr) {
        float ss = 0.0f;
        for (int j = 0; j < dk; ++j) ss += y_local[j] * y_local[j];
        const float inv = 1.0f / std::sqrt(ss / static_cast<float>(dk) + rms_eps);
        for (int j = 0; j < dk; ++j) {
            yh[j] = y_local[j] * inv * ssm_nw[j] * sigmoid_fast(zh[j]);
        }
    } else if (ssm_nw != nullptr) {
        float ss = 0.0f;
        for (int j = 0; j < dk; ++j) ss += y_local[j] * y_local[j];
        const float inv = 1.0f / std::sqrt(ss / static_cast<float>(dk) + rms_eps);
        for (int j = 0; j < dk; ++j) yh[j] = y_local[j] * inv * ssm_nw[j];
    } else {
        std::memcpy(yh, y_local, static_cast<size_t>(dk) * sizeof(float));
    }
}

// ============================================================================
// Single-Head Single-Step Fused Recurrence (FP32 L1D-Resident Scratch)
// Used inside the multi-token batch loop (B = 4..8) so the head state stays
// 100% resident in L1D across all B tokens with ZERO L2/DRAM traffic!
// ============================================================================
inline void deltanet_head_step_f32_l1(int dk,
                                      float * __restrict S_l1,
                                      const float * __restrict qh,
                                      const float * __restrict kh,
                                      const float * __restrict vh,
                                      const float * __restrict zh,
                                      const float * __restrict ssm_nw,
                                      float beta,
                                      float decay,
                                      float scale,
                                      float rms_eps,
                                      float * __restrict yh) noexcept {
    alignas(64) float y_local[DeltaNetConfig::kMaxDk];

#if defined(__aarch64__)
    const float32x4_t v_dec = vdupq_n_f32(decay);
    for (int j = 0; j < dk; ++j) {
        float * srow = S_l1 + static_cast<size_t>(j) * dk;
        if (j + 2 < dk) prefetch_l1_read(S_l1 + static_cast<size_t>(j + 2) * dk);
        float32x4_t dk0 = vdupq_n_f32(0), dk1 = vdupq_n_f32(0);
        float32x4_t dk2 = vdupq_n_f32(0), dk3 = vdupq_n_f32(0);
        int i = 0;
        for (; i + 15 < dk; i += 16) {
            dk0 = vfmaq_f32(dk0, vld1q_f32(srow + i +  0), vld1q_f32(kh + i +  0));
            dk1 = vfmaq_f32(dk1, vld1q_f32(srow + i +  4), vld1q_f32(kh + i +  4));
            dk2 = vfmaq_f32(dk2, vld1q_f32(srow + i +  8), vld1q_f32(kh + i +  8));
            dk3 = vfmaq_f32(dk3, vld1q_f32(srow + i + 12), vld1q_f32(kh + i + 12));
        }
        float dot_k_tail = 0.0f;
        for (; i < dk; ++i) dot_k_tail += srow[i] * kh[i];
        const float dot_k = (vaddvq_f32(vaddq_f32(vaddq_f32(dk0, dk1), vaddq_f32(dk2, dk3))) + dot_k_tail) * decay;
        const float dj = (vh[j] - dot_k) * beta;
        const float32x4_t v_dj = vdupq_n_f32(dj);

        float32x4_t dq0 = vdupq_n_f32(0), dq1 = vdupq_n_f32(0);
        float32x4_t dq2 = vdupq_n_f32(0), dq3 = vdupq_n_f32(0);
        i = 0;
        for (; i + 15 < dk; i += 16) {
            const float32x4_t s0 = vfmaq_f32(vmulq_f32(vld1q_f32(srow + i +  0), v_dec), v_dj, vld1q_f32(kh + i +  0));
            const float32x4_t s1 = vfmaq_f32(vmulq_f32(vld1q_f32(srow + i +  4), v_dec), v_dj, vld1q_f32(kh + i +  4));
            const float32x4_t s2 = vfmaq_f32(vmulq_f32(vld1q_f32(srow + i +  8), v_dec), v_dj, vld1q_f32(kh + i +  8));
            const float32x4_t s3 = vfmaq_f32(vmulq_f32(vld1q_f32(srow + i + 12), v_dec), v_dj, vld1q_f32(kh + i + 12));
            vst1q_f32(srow + i +  0, s0);
            vst1q_f32(srow + i +  4, s1);
            vst1q_f32(srow + i +  8, s2);
            vst1q_f32(srow + i + 12, s3);
            dq0 = vfmaq_f32(dq0, s0, vld1q_f32(qh + i +  0));
            dq1 = vfmaq_f32(dq1, s1, vld1q_f32(qh + i +  4));
            dq2 = vfmaq_f32(dq2, s2, vld1q_f32(qh + i +  8));
            dq3 = vfmaq_f32(dq3, s3, vld1q_f32(qh + i + 12));
        }
        float dot_q_tail = 0.0f;
        for (; i < dk; ++i) {
            const float sv = srow[i] * decay + dj * kh[i];
            srow[i] = sv;
            dot_q_tail += sv * qh[i];
        }
        y_local[j] = (vaddvq_f32(vaddq_f32(vaddq_f32(dq0, dq1), vaddq_f32(dq2, dq3))) + dot_q_tail) * scale;
    }
#else
    for (int j = 0; j < dk; ++j) {
        float * srow = S_l1 + static_cast<size_t>(j) * dk;
        float dot_k = 0.0f;
        for (int i = 0; i < dk; ++i) dot_k += srow[i] * kh[i];
        const float dj = (vh[j] - dot_k * decay) * beta;
        float dot_q = 0.0f;
        for (int i = 0; i < dk; ++i) {
            const float sv = srow[i] * decay + dj * kh[i];
            srow[i] = sv;
            dot_q += sv * qh[i];
        }
        y_local[j] = dot_q * scale;
    }
#endif

    if (ssm_nw != nullptr && zh != nullptr) {
        float ss = 0.0f;
        for (int j = 0; j < dk; ++j) ss += y_local[j] * y_local[j];
        const float inv = 1.0f / std::sqrt(ss / static_cast<float>(dk) + rms_eps);
        for (int j = 0; j < dk; ++j) yh[j] = y_local[j] * inv * ssm_nw[j] * sigmoid_fast(zh[j]);
    } else if (ssm_nw != nullptr) {
        float ss = 0.0f;
        for (int j = 0; j < dk; ++j) ss += y_local[j] * y_local[j];
        const float inv = 1.0f / std::sqrt(ss / static_cast<float>(dk) + rms_eps);
        for (int j = 0; j < dk; ++j) yh[j] = y_local[j] * inv * ssm_nw[j];
    } else {
        std::memcpy(yh, y_local, static_cast<size_t>(dk) * sizeof(float));
    }
}

// ============================================================================
// Head-Tiled Multi-Token Fused Recurrence (B = 1 or B = 4..8 Speculative Verify)
// Loads 1 head's 32 KiB FP16 state from L2 into 64 KiB L1D FP32 tile ONCE,
// advances all B tokens continuously in L1D, and writes back ONCE -> Bx less L2 BW!
//
// Input layouts (matching qwen4exp.hpp):
//   - S_layer_fp16: [nv, dk, dk] uint16_t FP16 state (1 MiB for nv=32, dk=128)
//   - q_b:  [B, nk * dk] (L2-normalized)
//   - k_b:  [B, nk * dk] (L2-normalized)
//   - v_b:  [B, nv * dk]
//   - z_b:  [B, nv * dk] (nullable if gate disabled)
//   - beta_b:  [B, nv] (already sigmoid-activated)
//   - decay_b: [B, nv] (already exp(ssm_a * softplus(alpha + dt)))
//   - ssm_nw:  [dk]    (nullable if RMSNorm disabled)
//   - y_b:  [B, nv * dk] output
// ============================================================================
inline void deltanet_head_range_fused_fp16(const DeltaNetConfig & cfg,
                                           int h0,
                                           int h1,
                                           int B,
                                           uint16_t * __restrict S_layer_fp16,
                                           const float * __restrict q_b,
                                           const float * __restrict k_b,
                                           const float * __restrict v_b,
                                           const float * __restrict z_b,
                                           const float * __restrict beta_b,
                                           const float * __restrict decay_b,
                                           const float * __restrict ssm_nw,
                                           float * __restrict y_b,
                                           bool write_back_state = true,
                                           DeltaNetTrafficStats * stats = nullptr,
                                           size_t q_stride = 0,
                                           size_t k_stride = 0,
                                           size_t v_stride = 0,
                                           size_t z_stride = 0) noexcept {
    const int dk = cfg.dk;
    const int nk = cfg.nk;
    const int nv = cfg.nv;
    if (dk <= 0 || dk > DeltaNetConfig::kMaxDk || B <= 0 || h0 >= h1) return;
    const size_t qs = (q_stride != 0) ? q_stride : static_cast<size_t>(nk) * dk;
    const size_t ks = (k_stride != 0) ? k_stride : static_cast<size_t>(nk) * dk;
    const size_t vs = (v_stride != 0) ? v_stride : static_cast<size_t>(nv) * dk;
    const size_t zs = (z_stride != 0) ? z_stride : static_cast<size_t>(nv) * dk;
    const size_t v_dim = static_cast<size_t>(nv) * dk;
    const size_t head_elems = static_cast<size_t>(dk) * dk;
    const float scale = 1.0f / std::sqrt(static_cast<float>(dk));

    if (B == 1 || dk > 128) {
        for (int hv = h0; hv < h1; ++hv) {
            const int hk = hv % nk;
            uint16_t * S_head = S_layer_fp16 + static_cast<size_t>(hv) * head_elems;
            for (int t = 0; t < B; ++t) {
                deltanet_head_step_fp16(
                    dk, S_head,
                    q_b + static_cast<size_t>(t) * qs + hk * dk,
                    k_b + static_cast<size_t>(t) * ks + hk * dk,
                    v_b + static_cast<size_t>(t) * vs + hv * dk,
                    z_b ? (z_b + static_cast<size_t>(t) * zs + hv * dk) : nullptr,
                    ssm_nw,
                    beta_b[static_cast<size_t>(t) * nv + hv],
                    decay_b[static_cast<size_t>(t) * nv + hv],
                    scale,
                    cfg.rms_eps,
                    y_b + static_cast<size_t>(t) * v_dim + hv * dk,
                    write_back_state);
            }
        }
    } else {
        // Stack-allocated 64 KiB L1D tile (for dk <= 128) — ZERO heap allocation!
        alignas(64) float S_l1[128 * 128];
        for (int hv = h0; hv < h1; ++hv) {
            const int hk = hv % nk;
            uint16_t * S_head = S_layer_fp16 + static_cast<size_t>(hv) * head_elems;

            // 1. Load 32 KiB FP16 state ONCE from L2 -> L1D FP32 tile
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
            const __fp16 * src16 = reinterpret_cast<const __fp16 *>(S_head);
            size_t idx = 0;
            for (; idx + 7 < head_elems; idx += 8) {
                const float16x8_t h = vld1q_f16(src16 + idx);
                vst1q_f32(S_l1 + idx + 0, vcvt_f32_f16(vget_low_f16(h)));
                vst1q_f32(S_l1 + idx + 4, vcvt_f32_f16(vget_high_f16(h)));
            }
            for (; idx < head_elems; ++idx) S_l1[idx] = static_cast<float>(src16[idx]);
#else
            for (size_t idx = 0; idx < head_elems; ++idx) S_l1[idx] = fp16_bits_to_f32(S_head[idx]);
#endif

            // 2. Advance all B tokens while S_l1 stays 100% locked in L1D!
            for (int t = 0; t < B; ++t) {
                deltanet_head_step_f32_l1(
                    dk, S_l1,
                    q_b + static_cast<size_t>(t) * qs + hk * dk,
                    k_b + static_cast<size_t>(t) * ks + hk * dk,
                    v_b + static_cast<size_t>(t) * vs + hv * dk,
                    z_b ? (z_b + static_cast<size_t>(t) * zs + hv * dk) : nullptr,
                    ssm_nw,
                    beta_b[static_cast<size_t>(t) * nv + hv],
                    decay_b[static_cast<size_t>(t) * nv + hv],
                    scale,
                    cfg.rms_eps,
                    y_b + static_cast<size_t>(t) * v_dim + hv * dk);
            }

            // 3. Write back final FP16 state ONCE to L2 (skipped in read-only spec verify!)
            if (write_back_state) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
                __fp16 * dst16 = reinterpret_cast<__fp16 *>(S_head);
                size_t idx = 0;
                for (; idx + 7 < head_elems; idx += 8) {
                    const float16x4_t lo = vcvt_f16_f32(vld1q_f32(S_l1 + idx + 0));
                    const float16x4_t hi = vcvt_f16_f32(vld1q_f32(S_l1 + idx + 4));
                    vst1q_f16(dst16 + idx, vcombine_f16(lo, hi));
                }
                for (; idx < head_elems; ++idx) dst16[idx] = static_cast<__fp16>(S_l1[idx]);
#else
                for (size_t idx = 0; idx < head_elems; ++idx) S_head[idx] = f32_to_fp16_bits(S_l1[idx]);
#endif
            }
        }
    }

    if (stats != nullptr) {
        const size_t n_heads = static_cast<size_t>(h1 - h0);
        const size_t bytes_per_head = head_elems * sizeof(uint16_t);
        stats->state_bytes_read += n_heads * bytes_per_head;
        if (write_back_state) {
            stats->state_bytes_written += n_heads * bytes_per_head;
        }
    }
}

// Convenience single-threaded layer entry point (callers with ThreadPool can invoke
// deltanet_head_range_fused_fp16(cfg, h0, h1, ...) directly inside pool_.parallel_steal).
inline void deltanet_layer_fused_fp16(const DeltaNetConfig & cfg,
                                      int B,
                                      uint16_t * __restrict S_layer_fp16,
                                      const float * __restrict q_b,
                                      const float * __restrict k_b,
                                      const float * __restrict v_b,
                                      const float * __restrict z_b,
                                      const float * __restrict beta_b,
                                      const float * __restrict decay_b,
                                      const float * __restrict ssm_nw,
                                      float * __restrict y_b,
                                      bool write_back_state = true,
                                      DeltaNetTrafficStats * stats = nullptr,
                                      size_t q_stride = 0,
                                      size_t k_stride = 0,
                                      size_t v_stride = 0,
                                      size_t z_stride = 0) noexcept {
    deltanet_head_range_fused_fp16(cfg, 0, cfg.nv, B, S_layer_fp16, q_b, k_b, v_b, z_b,
                                   beta_b, decay_b, ssm_nw, y_b, write_back_state, stats,
                                   q_stride, k_stride, v_stride, z_stride);
}

} // namespace onchip
} // namespace qc

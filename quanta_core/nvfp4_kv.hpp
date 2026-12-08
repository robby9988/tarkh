#pragma once

// ============================================================================
// Qwen4 Native QAT NVFP4 KV Cache Kernel
// Format: FP4 E2M1 (4-bit) + per-16-element FP8 E4M3 block scale + FP32 tensor scale.
//
// Alignment with quanta_core/qwen4exp.hpp (10 full/sparse attention layers):
//   - head_dim = 256, n_kv_heads = 2.
//   - Existing K8V4 footprint:
//       K (8 x BlockQ8_0 @ 34 B) + V (8 x BlockQ4_0 @ 18 B) = 272 + 144 = 416 B / head / token.
//   - NVFP4 footprint:
//       NvFp4Block16 = 1 B (FP8 E4M3 scale) + 8 B (16 x 4-bit E2M1) = 9 B / 16 elems.
//       K (16 x 9 B = 144 B) + V (16 x 9 B = 144 B) = 288 B / head / token!
//       Exact bandwidth & Prefix Cache savings vs K8V4: (416 - 288) / 416 = 30.77%.
//   - Includes scalar reference + ARM64 NEON vqtbl1q_s8 LUT vectorized fast path
//     (strictly NO SVE2/SME), plus binary serialize/deserialize for save_slot/restore_slot.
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

// Standard NVFP4 micro-block: 16 FP4 E2M1 values + 1 FP8 E4M3 positive scale = 9 bytes
struct NvFp4Block16 {
    uint8_t scale_e4m3; // Positive OCP FP8 E4M3 scale (bias=7, range [2^-9, 448.0])
    uint8_t qs[8];      // Low nibble = even index (0,2..14), High nibble = odd index (1,3..15)
};
static_assert(sizeof(NvFp4Block16) == 9, "NvFp4Block16 must be strictly 9 bytes");

// Exact FP4 E2M1 decode table (16 codes -> float)
inline constexpr float kFp4E2M1Lut[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

// Exact 2x-scaled INT8 LUT for single-instruction ARM64 NEON vqtbl1q_s8 decode:
// kFp4E2M1Lut[c] == 0.5f * static_cast<float>(kFp4E2M1Lut2xI8[c])
alignas(16) inline constexpr int8_t kFp4E2M1Lut2xI8[16] = {
    0,  1,  2,  3,  4,  6,  8,  12,
    0, -1, -2, -3, -4, -6, -8, -12
};

// Encode positive float -> OCP FP8 E4M3 (sign=0, exp=4 bits bias=7, mant=3 bits, max=448.0)
inline uint8_t fp32_to_fp8_e4m3_pos(float x) noexcept {
    if (!(x > 0.0f)) return 0u;
    if (x >= 448.0f) return 0x7Eu; // max finite E4M3 (exp=15, mant=6 -> 448.0; 0x7F is NaN)
    if (x < 0.0009765625f) return 0u; // < 2^-10 rounds to 0

    uint32_t bits;
    std::memcpy(&bits, &x, sizeof(bits));
    const int exp_unbiased = static_cast<int>((bits >> 23) & 0xFFu) - 127;
    const uint32_t mant23 = bits & 0x007FFFFFu;

    if (exp_unbiased < -6) {
        // Subnormal E4M3: value = mant3 * 2^-9
        const int m = static_cast<int>(std::lrintf(x * 512.0f));
        if (m <= 0) return 0u;
        if (m >= 8) return 0x08u; // smallest normal 2^-6
        return static_cast<uint8_t>(m);
    }

    int e4 = exp_unbiased + 7;
    // Round mantissa to 3 bits (round-to-nearest)
    uint32_t m3 = (mant23 + (1u << 19)) >> 20;
    if (m3 >= 8u) {
        m3 = 0;
        ++e4;
    }
    if (e4 >= 15 && m3 > 6u) {
        return 0x7Eu; // clamp to 448.0, never emit NaN (0x7F)
    }
    if (e4 > 15) return 0x7Eu;
    return static_cast<uint8_t>((static_cast<uint32_t>(e4) << 3) | (m3 & 0x7u));
}

// Decode positive OCP FP8 E4M3 -> float
inline float fp8_e4m3_pos_to_fp32(uint8_t code) noexcept {
    const uint32_t c = code & 0x7Fu;
    if (c == 0u) return 0.0f;
    const uint32_t e4 = (c >> 3) & 0x0Fu;
    const uint32_t m3 = c & 0x07u;
    if (e4 == 0u) {
        // Subnormal: m3 * 2^-9
        return static_cast<float>(m3) * (1.0f / 512.0f);
    }
    if (e4 == 15u && m3 == 7u) return 448.0f; // guard against NaN
    const uint32_t exp_f32 = (e4 - 7u + 127u) << 23;
    const uint32_t mant_f32 = m3 << 20;
    const uint32_t bits = exp_f32 | mant_f32;
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

// Quantize a single normalized float (already divided by effective scale) to 4-bit E2M1 code
inline uint8_t quantize_e2m1_scalar(float x) noexcept {
    const uint8_t sign = (x < 0.0f) ? 8u : 0u;
    const float a = std::fabs(x);
    uint8_t mag = 0u;
    if (a < 0.25f)      mag = 0u; // 0.0
    else if (a < 0.75f) mag = 1u; // 0.5
    else if (a < 1.25f) mag = 2u; // 1.0
    else if (a < 1.75f) mag = 3u; // 1.5
    else if (a < 2.50f) mag = 4u; // 2.0
    else if (a < 3.50f) mag = 5u; // 3.0
    else if (a < 5.00f) mag = 6u; // 4.0
    else                mag = 7u; // 6.0
    return static_cast<uint8_t>(sign | mag);
}

// ============================================================================
// Quantize FP32 vector (length n, multiple of 16) -> NVFP4 blocks
// ============================================================================
inline void quantize_kv_nvfp4(const float * __restrict src,
                              NvFp4Block16 * __restrict dst,
                              int n,
                              float tensor_scale = 1.0f) noexcept {
    const int n_blk = n / 16;
    const float safe_ts = (tensor_scale > 1e-12f) ? tensor_scale : 1.0f;
    const float inv_6_ts = 1.0f / (6.0f * safe_ts);

    for (int b = 0; b < n_blk; ++b) {
        const float * x = src + b * 16;
        float amax = 0.0f;
        for (int i = 0; i < 16; ++i) {
            const float v = std::fabs(x[i]);
            if (v > amax) amax = v;
        }
        const uint8_t s_e4m3 = fp32_to_fp8_e4m3_pos(amax * inv_6_ts);
        dst[b].scale_e4m3 = s_e4m3;
        const float eff_scale = fp8_e4m3_pos_to_fp32(s_e4m3) * safe_ts;
        if (eff_scale <= 0.0f) {
            std::memset(dst[b].qs, 0, 8);
            continue;
        }
        const float inv_s = 1.0f / eff_scale;
        for (int i = 0; i < 8; ++i) {
            const uint8_t lo = quantize_e2m1_scalar(x[2 * i + 0] * inv_s);
            const uint8_t hi = quantize_e2m1_scalar(x[2 * i + 1] * inv_s);
            dst[b].qs[i] = static_cast<uint8_t>((lo & 0x0Fu) | ((hi & 0x0Fu) << 4));
        }
    }
}

// ============================================================================
// Dequantize NVFP4 blocks -> FP32 (Scalar + ARM64 NEON vqtbl1q_s8 LUT)
// ============================================================================
inline void dequantize_nvfp4(const NvFp4Block16 * __restrict src,
                             float * __restrict dst,
                             int n,
                             float tensor_scale = 1.0f) noexcept {
    const int n_blk = n / 16;
#if defined(__aarch64__)
    const int8x16_t lut = vld1q_s8(kFp4E2M1Lut2xI8);
    const uint8x8_t mask_lo = vdup_n_u8(0x0Fu);
    for (int b = 0; b < n_blk; ++b) {
        const float half_scale = 0.5f * fp8_e4m3_pos_to_fp32(src[b].scale_e4m3) * tensor_scale;
        const float32x4_t vs = vdupq_n_f32(half_scale);
        const uint8x8_t packed = vld1_u8(src[b].qs);
        const uint8x8_t lo_nib = vand_u8(packed, mask_lo);
        const uint8x8_t hi_nib = vshr_n_u8(packed, 4);
        // Interleave back to original element order: [0,1,2,3,4,5,6,7 | 8,9,10,11,12,13,14,15]
        const uint8x8x2_t zipped = vzip_u8(lo_nib, hi_nib);
        const uint8x16_t idx = vcombine_u8(zipped.val[0], zipped.val[1]);
        const int8x16_t v2x = vqtbl1q_s8(lut, idx);

        const int16x8_t lo16 = vmovl_s8(vget_low_s8(v2x));
        const int16x8_t hi16 = vmovl_s8(vget_high_s8(v2x));
        float * out = dst + b * 16;
        vst1q_f32(out +  0, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16))),  vs));
        vst1q_f32(out +  4, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16))), vs));
        vst1q_f32(out +  8, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16))),  vs));
        vst1q_f32(out + 12, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16))), vs));
    }
#else
    for (int b = 0; b < n_blk; ++b) {
        const float eff_scale = fp8_e4m3_pos_to_fp32(src[b].scale_e4m3) * tensor_scale;
        float * out = dst + b * 16;
        for (int i = 0; i < 8; ++i) {
            const uint8_t byte = src[b].qs[i];
            out[2 * i + 0] = kFp4E2M1Lut[byte & 0x0Fu] * eff_scale;
            out[2 * i + 1] = kFp4E2M1Lut[byte >> 4]    * eff_scale;
        }
    }
#endif
}

// ============================================================================
// Fused Attention Query-Key Dot Product: dot(q_f32, k_nvfp4)
// ARM64 NEON uses single-instruction vqtbl1q_s8 LUT unpack!
// ============================================================================
inline float dot_q_k_nvfp4(const float * __restrict q,
                           const NvFp4Block16 * __restrict k_blocks,
                           int head_dim,
                           float k_tensor_scale = 1.0f) noexcept {
    const int n_blk = head_dim / 16;
#if defined(__aarch64__)
    const int8x16_t lut = vld1q_s8(kFp4E2M1Lut2xI8);
    const uint8x8_t mask_lo = vdup_n_u8(0x0Fu);
    float32x4_t acc0 = vdupq_n_f32(0), acc1 = vdupq_n_f32(0);
    for (int b = 0; b < n_blk; ++b) {
        const float half_scale = 0.5f * fp8_e4m3_pos_to_fp32(k_blocks[b].scale_e4m3) * k_tensor_scale;
        const float32x4_t vs = vdupq_n_f32(half_scale);
        const uint8x8_t packed = vld1_u8(k_blocks[b].qs);
        const uint8x8x2_t zipped = vzip_u8(vand_u8(packed, mask_lo), vshr_n_u8(packed, 4));
        const int8x16_t v2x = vqtbl1q_s8(lut, vcombine_u8(zipped.val[0], zipped.val[1]));

        const int16x8_t lo16 = vmovl_s8(vget_low_s8(v2x));
        const int16x8_t hi16 = vmovl_s8(vget_high_s8(v2x));
        const float * qb = q + b * 16;
        float32x4_t bsum = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16))), vld1q_f32(qb + 0));
        bsum = vfmaq_f32(bsum, vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16))), vld1q_f32(qb + 4));
        float32x4_t bsum2 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16))), vld1q_f32(qb + 8));
        bsum2 = vfmaq_f32(bsum2, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16))), vld1q_f32(qb + 12));
        acc0 = vfmaq_f32(acc0, bsum, vs);
        acc1 = vfmaq_f32(acc1, bsum2, vs);
    }
    return vaddvq_f32(vaddq_f32(acc0, acc1));
#else
    float total = 0.0f;
    for (int b = 0; b < n_blk; ++b) {
        const float eff_scale = fp8_e4m3_pos_to_fp32(k_blocks[b].scale_e4m3) * k_tensor_scale;
        const float * qb = q + b * 16;
        float bsum = 0.0f;
        for (int i = 0; i < 8; ++i) {
            const uint8_t byte = k_blocks[b].qs[i];
            bsum += qb[2 * i + 0] * kFp4E2M1Lut[byte & 0x0Fu];
            bsum += qb[2 * i + 1] * kFp4E2M1Lut[byte >> 4];
        }
        total += bsum * eff_scale;
    }
    return total;
#endif
}

// 4Q x 1K GQA-4x Fused Dot Product (loads & unpacks NVFP4 K ONCE across 4 Q heads!)
inline void dot_q_k_nvfp4_4q(const float * __restrict q0,
                             const float * __restrict q1,
                             const float * __restrict q2,
                             const float * __restrict q3,
                             const NvFp4Block16 * __restrict k_blocks,
                             int head_dim,
                             float scale_with_tensor,
                             float out_scores[4]) noexcept {
    const int n_blk = head_dim / 16;
#if defined(__aarch64__)
    const int8x16_t lut = vld1q_s8(kFp4E2M1Lut2xI8);
    const uint8x8_t mask_lo = vdup_n_u8(0x0Fu);
    float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0);
    float32x4_t a2 = vdupq_n_f32(0), a3 = vdupq_n_f32(0);
    for (int b = 0; b < n_blk; ++b) {
        const float half_scale = 0.5f * fp8_e4m3_pos_to_fp32(k_blocks[b].scale_e4m3) * scale_with_tensor;
        const float32x4_t vs = vdupq_n_f32(half_scale);
        const uint8x8_t packed = vld1_u8(k_blocks[b].qs);
        const uint8x8x2_t zipped = vzip_u8(vand_u8(packed, mask_lo), vshr_n_u8(packed, 4));
        const int8x16_t v2x = vqtbl1q_s8(lut, vcombine_u8(zipped.val[0], zipped.val[1]));
        const int16x8_t lo16 = vmovl_s8(vget_low_s8(v2x));
        const int16x8_t hi16 = vmovl_s8(vget_high_s8(v2x));
        const float32x4_t k0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16)));
        const float32x4_t k1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16)));
        const float32x4_t k2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16)));
        const float32x4_t k3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16)));
        const int off = b * 16;
        auto acc_q = [&](const float * q, float32x4_t & acc) {
            float32x4_t s = vmulq_f32(k0, vld1q_f32(q + off +  0));
            s = vfmaq_f32(s, k1, vld1q_f32(q + off +  4));
            s = vfmaq_f32(s, k2, vld1q_f32(q + off +  8));
            s = vfmaq_f32(s, k3, vld1q_f32(q + off + 12));
            acc = vfmaq_f32(acc, s, vs);
        };
        acc_q(q0, a0); acc_q(q1, a1); acc_q(q2, a2); acc_q(q3, a3);
    }
    out_scores[0] = vaddvq_f32(a0);
    out_scores[1] = vaddvq_f32(a1);
    out_scores[2] = vaddvq_f32(a2);
    out_scores[3] = vaddvq_f32(a3);
#else
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int b = 0; b < n_blk; ++b) {
        const float eff_scale = fp8_e4m3_pos_to_fp32(k_blocks[b].scale_e4m3) * scale_with_tensor;
        const int off = b * 16;
        float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
        for (int i = 0; i < 8; ++i) {
            const uint8_t byte = k_blocks[b].qs[i];
            const float k0 = kFp4E2M1Lut[byte & 0x0Fu];
            const float k1 = kFp4E2M1Lut[byte >> 4];
            const int j0 = off + 2 * i;
            const int j1 = j0 + 1;
            b0 += q0[j0] * k0 + q0[j1] * k1;
            b1 += q1[j0] * k0 + q1[j1] * k1;
            b2 += q2[j0] * k0 + q2[j1] * k1;
            b3 += q3[j0] * k0 + q3[j1] * k1;
        }
        s0 += b0 * eff_scale;
        s1 += b1 * eff_scale;
        s2 += b2 * eff_scale;
        s3 += b3 * eff_scale;
    }
    out_scores[0] = s0;
    out_scores[1] = s1;
    out_scores[2] = s2;
    out_scores[3] = s3;
#endif
}

// ============================================================================
// Fused Attention Value Weighted Accumulation: acc[i] += weight * dequant(v[i])
// ============================================================================
inline void axpy_v_nvfp4(float * __restrict acc,
                         const NvFp4Block16 * __restrict v_blocks,
                         int head_dim,
                         float weight,
                         float v_tensor_scale = 1.0f) noexcept {
    if (weight == 0.0f) return;
    const int n_blk = head_dim / 16;
    const float wt = weight * v_tensor_scale;
#if defined(__aarch64__)
    const int8x16_t lut = vld1q_s8(kFp4E2M1Lut2xI8);
    const uint8x8_t mask_lo = vdup_n_u8(0x0Fu);
    for (int b = 0; b < n_blk; ++b) {
        const float half_w = 0.5f * fp8_e4m3_pos_to_fp32(v_blocks[b].scale_e4m3) * wt;
        const float32x4_t vw = vdupq_n_f32(half_w);
        const uint8x8_t packed = vld1_u8(v_blocks[b].qs);
        const uint8x8x2_t zipped = vzip_u8(vand_u8(packed, mask_lo), vshr_n_u8(packed, 4));
        const int8x16_t v2x = vqtbl1q_s8(lut, vcombine_u8(zipped.val[0], zipped.val[1]));

        const int16x8_t lo16 = vmovl_s8(vget_low_s8(v2x));
        const int16x8_t hi16 = vmovl_s8(vget_high_s8(v2x));
        float * dst = acc + b * 16;
        vst1q_f32(dst +  0, vfmaq_f32(vld1q_f32(dst +  0), vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16))),  vw));
        vst1q_f32(dst +  4, vfmaq_f32(vld1q_f32(dst +  4), vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16))), vw));
        vst1q_f32(dst +  8, vfmaq_f32(vld1q_f32(dst +  8), vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16))),  vw));
        vst1q_f32(dst + 12, vfmaq_f32(vld1q_f32(dst + 12), vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16))), vw));
    }
#else
    for (int b = 0; b < n_blk; ++b) {
        const float eff_w = fp8_e4m3_pos_to_fp32(v_blocks[b].scale_e4m3) * wt;
        float * dst = acc + b * 16;
        for (int i = 0; i < 8; ++i) {
            const uint8_t byte = v_blocks[b].qs[i];
            dst[2 * i + 0] += kFp4E2M1Lut[byte & 0x0Fu] * eff_w;
            dst[2 * i + 1] += kFp4E2M1Lut[byte >> 4]    * eff_w;
        }
    }
#endif
}

// 4Q x 1V GQA-4x Fused Value Accumulation (loads & unpacks NVFP4 V ONCE across 4 Q heads!)
inline void axpy_v_nvfp4_4q(float * __restrict acc0,
                            float * __restrict acc1,
                            float * __restrict acc2,
                            float * __restrict acc3,
                            const NvFp4Block16 * __restrict v_blocks,
                            int head_dim,
                            const float w[4],
                            float v_tensor_scale = 1.0f) noexcept {
    if (w[0] == 0.0f && w[1] == 0.0f && w[2] == 0.0f && w[3] == 0.0f) return;
    const int n_blk = head_dim / 16;
#if defined(__aarch64__)
    const int8x16_t lut = vld1q_s8(kFp4E2M1Lut2xI8);
    const uint8x8_t mask_lo = vdup_n_u8(0x0Fu);
    for (int b = 0; b < n_blk; ++b) {
        const float half_eff = 0.5f * fp8_e4m3_pos_to_fp32(v_blocks[b].scale_e4m3) * v_tensor_scale;
        const float32x4_t vw0 = vdupq_n_f32(w[0] * half_eff);
        const float32x4_t vw1 = vdupq_n_f32(w[1] * half_eff);
        const float32x4_t vw2 = vdupq_n_f32(w[2] * half_eff);
        const float32x4_t vw3 = vdupq_n_f32(w[3] * half_eff);
        const uint8x8_t packed = vld1_u8(v_blocks[b].qs);
        const uint8x8x2_t zipped = vzip_u8(vand_u8(packed, mask_lo), vshr_n_u8(packed, 4));
        const int8x16_t v2x = vqtbl1q_s8(lut, vcombine_u8(zipped.val[0], zipped.val[1]));
        const int16x8_t lo16 = vmovl_s8(vget_low_s8(v2x));
        const int16x8_t hi16 = vmovl_s8(vget_high_s8(v2x));
        const float32x4_t v0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16)));
        const float32x4_t v1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16)));
        const float32x4_t v2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16)));
        const float32x4_t v3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16)));
        const int off = b * 16;
        auto upd = [&](float * dst, float32x4_t vw) {
            vst1q_f32(dst + off +  0, vfmaq_f32(vld1q_f32(dst + off +  0), v0, vw));
            vst1q_f32(dst + off +  4, vfmaq_f32(vld1q_f32(dst + off +  4), v1, vw));
            vst1q_f32(dst + off +  8, vfmaq_f32(vld1q_f32(dst + off +  8), v2, vw));
            vst1q_f32(dst + off + 12, vfmaq_f32(vld1q_f32(dst + off + 12), v3, vw));
        };
        upd(acc0, vw0); upd(acc1, vw1); upd(acc2, vw2); upd(acc3, vw3);
    }
#else
    for (int b = 0; b < n_blk; ++b) {
        const float eff = fp8_e4m3_pos_to_fp32(v_blocks[b].scale_e4m3) * v_tensor_scale;
        const float w0 = w[0] * eff, w1 = w[1] * eff, w2 = w[2] * eff, w3 = w[3] * eff;
        const int off = b * 16;
        for (int i = 0; i < 8; ++i) {
            const uint8_t byte = v_blocks[b].qs[i];
            const float v0 = kFp4E2M1Lut[byte & 0x0Fu];
            const float v1 = kFp4E2M1Lut[byte >> 4];
            const int j0 = off + 2 * i;
            const int j1 = j0 + 1;
            acc0[j0] += v0 * w0; acc0[j1] += v1 * w0;
            acc1[j0] += v0 * w1; acc1[j1] += v1 * w1;
            acc2[j0] += v0 * w2; acc2[j1] += v1 * w2;
            acc3[j0] += v0 * w3; acc3[j1] += v1 * w3;
        }
    }
#endif
}

// ============================================================================
// NVFP4 KV Cache Container + Binary Serialization for save_slot / restore_slot
// ============================================================================
struct NvFp4KvCache {
    static constexpr uint32_t kMagic = 0x4B34564Eu; // "NV4K"
    static constexpr uint32_t kVersion = 1u;

    struct SerialHeader {
        uint32_t magic;
        uint32_t version;
        int32_t n_kv;
        int32_t d_head;
        int32_t seq_len;
        float k_tensor_scale;
        float v_tensor_scale;
        uint32_t reserved;
        uint64_t payload_fnv1a;
    };
    static_assert(sizeof(SerialHeader) == 40, "SerialHeader must be 40 bytes with no implicit padding");

    int max_ctx = 0;
    int n_kv = 0;
    int d_head = 0;
    int n_blk = 0;
    float k_tensor_scale = 1.0f;
    float v_tensor_scale = 1.0f;
    std::vector<NvFp4Block16> k; // [max_ctx, n_kv, d_head / 16]
    std::vector<NvFp4Block16> v; // [max_ctx, n_kv, d_head / 16]

    void init(int ctx, int nkv, int dh, float k_ts = 1.0f, float v_ts = 1.0f) {
        max_ctx = ctx;
        n_kv = nkv;
        d_head = dh;
        n_blk = dh / 16;
        k_tensor_scale = k_ts;
        v_tensor_scale = v_ts;
        const size_t total = static_cast<size_t>(ctx) * nkv * n_blk;
        k.resize(total);
        v.resize(total);
    }

    NvFp4Block16 * k_ptr(int pos, int h) noexcept {
        return k.data() + (static_cast<size_t>(pos) * n_kv + h) * n_blk;
    }
    const NvFp4Block16 * k_ptr(int pos, int h) const noexcept {
        return k.data() + (static_cast<size_t>(pos) * n_kv + h) * n_blk;
    }
    NvFp4Block16 * v_ptr(int pos, int h) noexcept {
        return v.data() + (static_cast<size_t>(pos) * n_kv + h) * n_blk;
    }
    const NvFp4Block16 * v_ptr(int pos, int h) const noexcept {
        return v.data() + (static_cast<size_t>(pos) * n_kv + h) * n_blk;
    }

    void write_kv(int pos, int h, const float * __restrict kh, const float * __restrict vh) noexcept {
        quantize_kv_nvfp4(kh, k_ptr(pos, h), d_head, k_tensor_scale);
        quantize_kv_nvfp4(vh, v_ptr(pos, h), d_head, v_tensor_scale);
    }

    size_t bytes_per_head_per_token() const noexcept {
        return static_cast<size_t>(n_blk) * sizeof(NvFp4Block16) * 2u;
    }

    static uint64_t fnv1a_64(const uint8_t * data, size_t len) noexcept {
        uint64_t h = 14695981039346656037ull;
        for (size_t i = 0; i < len; ++i) {
            h ^= static_cast<uint64_t>(data[i]);
            h *= 1099511628211ull;
        }
        return h;
    }

    // Serialize active prefix [0, seq_len) into a compact binary blob (for save_slot)
    bool serialize(int seq_len, std::vector<uint8_t> & out) const {
        if (seq_len < 0 || seq_len > max_ctx) return false;
        const size_t n_blocks = static_cast<size_t>(seq_len) * n_kv * n_blk;
        const size_t half_bytes = n_blocks * sizeof(NvFp4Block16);
        const size_t payload_bytes = half_bytes * 2u;

        out.resize(sizeof(SerialHeader) + payload_bytes);
        uint8_t * payload = out.data() + sizeof(SerialHeader);
        if (half_bytes > 0) {
            std::memcpy(payload, k.data(), half_bytes);
            std::memcpy(payload + half_bytes, v.data(), half_bytes);
        }

        SerialHeader hdr{};
        hdr.magic = kMagic;
        hdr.version = kVersion;
        hdr.n_kv = n_kv;
        hdr.d_head = d_head;
        hdr.seq_len = seq_len;
        hdr.k_tensor_scale = k_tensor_scale;
        hdr.v_tensor_scale = v_tensor_scale;
        hdr.payload_fnv1a = fnv1a_64(payload, payload_bytes);
        std::memcpy(out.data(), &hdr, sizeof(SerialHeader));
        return true;
    }

    // Deserialize prefix from binary blob (for restore_slot) with magic/version/checksum checks
    bool deserialize(const uint8_t * data, size_t size, int & out_seq_len) {
        if (data == nullptr || size < sizeof(SerialHeader)) return false;
        SerialHeader hdr{};
        std::memcpy(&hdr, data, sizeof(SerialHeader));
        if (hdr.magic != kMagic || hdr.version != kVersion) return false;
        if (hdr.n_kv != n_kv || hdr.d_head != d_head) return false;
        if (hdr.seq_len < 0 || hdr.seq_len > max_ctx) return false;

        const size_t n_blocks = static_cast<size_t>(hdr.seq_len) * n_kv * n_blk;
        const size_t half_bytes = n_blocks * sizeof(NvFp4Block16);
        const size_t payload_bytes = half_bytes * 2u;
        if (size != sizeof(SerialHeader) + payload_bytes) return false;

        const uint8_t * payload = data + sizeof(SerialHeader);
        if (fnv1a_64(payload, payload_bytes) != hdr.payload_fnv1a) return false;

        k_tensor_scale = hdr.k_tensor_scale;
        v_tensor_scale = hdr.v_tensor_scale;
        if (half_bytes > 0) {
            std::memcpy(k.data(), payload, half_bytes);
            std::memcpy(v.data(), payload + half_bytes, half_bytes);
        }
        out_seq_len = hdr.seq_len;
        return true;
    }
};

} // namespace onchip
} // namespace qc

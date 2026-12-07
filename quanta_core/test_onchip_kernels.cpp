// ============================================================================
// Standalone Unit Tests & Microbenchmarks for On-Chip DeltaNet & Long-Ctx Kernels
// Build & Run:
//   g++ -std=c++20 -O3 -Wall -Wextra -Iquanta_core quanta_core/test_onchip_kernels.cpp -o /tmp/test_onchip_kernels && /tmp/test_onchip_kernels
// ============================================================================

#include "deltanet_fused_l2.hpp"
#include "nvfp4_kv.hpp"
#include "qsa_indexer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <unordered_set>
#include <vector>

using namespace qc::onchip;

namespace {

int g_failures = 0;

void check(bool cond, const char * msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        ++g_failures;
    } else {
        std::printf("[PASS] %s\n", msg);
    }
}

// Reference step-by-step FP32 DeltaNet recurrence matching quanta_core/qwen4exp.hpp
void deltanet_reference_step(const DeltaNetConfig & cfg,
                             int B,
                             std::vector<float> & S_f32,
                             const std::vector<float> & q_b,
                             const std::vector<float> & k_b,
                             const std::vector<float> & v_b,
                             const std::vector<float> & z_b,
                             const std::vector<float> & beta_b,
                             const std::vector<float> & decay_b,
                             const std::vector<float> & ssm_nw,
                             std::vector<float> & y_b) {
    const int dk = cfg.dk;
    const int nk = cfg.nk;
    const int nv = cfg.nv;
    const int k_dim = nk * dk;
    const int v_dim = nv * dk;
    const float scale = 1.0f / std::sqrt(static_cast<float>(dk));
    y_b.assign(static_cast<size_t>(B) * v_dim, 0.0f);

    for (int t = 0; t < B; ++t) {
        for (int hv = 0; hv < nv; ++hv) {
            const int hk = hv % nk;
            float * S = S_f32.data() + static_cast<size_t>(hv) * dk * dk;
            const float * qh = q_b.data() + static_cast<size_t>(t) * k_dim + hk * dk;
            const float * kh = k_b.data() + static_cast<size_t>(t) * k_dim + hk * dk;
            const float * vh = v_b.data() + static_cast<size_t>(t) * v_dim + hv * dk;
            const float * zh = z_b.data() + static_cast<size_t>(t) * v_dim + hv * dk;
            const float beta = beta_b[static_cast<size_t>(t) * nv + hv];
            const float decay = decay_b[static_cast<size_t>(t) * nv + hv];
            float * yh = y_b.data() + static_cast<size_t>(t) * v_dim + hv * dk;

            for (int j = 0; j < dk; ++j) {
                float * srow = S + static_cast<size_t>(j) * dk;
                float dot_k = 0.0f;
                for (int i = 0; i < dk; ++i) {
                    const float sv = srow[i] * decay;
                    srow[i] = sv;
                    dot_k += sv * kh[i];
                }
                const float dj = (vh[j] - dot_k) * beta;
                float dot_q = 0.0f;
                for (int i = 0; i < dk; ++i) {
                    const float sv = srow[i] + dj * kh[i];
                    srow[i] = sv;
                    dot_q += sv * qh[i];
                }
                yh[j] = dot_q * scale;
            }
            float ss = 0.0f;
            for (int j = 0; j < dk; ++j) ss += yh[j] * yh[j];
            const float inv = 1.0f / std::sqrt(ss / static_cast<float>(dk) + cfg.rms_eps);
            for (int j = 0; j < dk; ++j) yh[j] = yh[j] * inv * ssm_nw[j] * sigmoid_fast(zh[j]);
        }
    }
}

// Naive separated multi-pass DeltaNet baseline (separate decay, retrieve, outer-update, query-dot)
// Simulates unfused token-outer memory traffic across the 1 MiB FP16 layer state.
void deltanet_unfused_separated_fp16(const DeltaNetConfig & cfg,
                                     int B,
                                     std::vector<uint16_t> & S_fp16,
                                     const std::vector<float> & q_b,
                                     const std::vector<float> & k_b,
                                     const std::vector<float> & v_b,
                                     const std::vector<float> & z_b,
                                     const std::vector<float> & beta_b,
                                     const std::vector<float> & decay_b,
                                     const std::vector<float> & ssm_nw,
                                     std::vector<float> & y_b,
                                     DeltaNetTrafficStats & stats) {
    const int dk = cfg.dk;
    const int nk = cfg.nk;
    const int nv = cfg.nv;
    const int k_dim = nk * dk;
    const int v_dim = nv * dk;
    const size_t head_elems = static_cast<size_t>(dk) * dk;
    const size_t layer_bytes = static_cast<size_t>(nv) * head_elems * sizeof(uint16_t);
    const float scale = 1.0f / std::sqrt(static_cast<float>(dk));
    std::vector<float> err_buf(static_cast<size_t>(nv) * dk);

    for (int t = 0; t < B; ++t) {
        // Pass 1: Decay entire layer state (Read 1 MiB + Write 1 MiB)
        for (int hv = 0; hv < nv; ++hv) {
            const float decay = decay_b[static_cast<size_t>(t) * nv + hv];
            uint16_t * S = S_fp16.data() + static_cast<size_t>(hv) * head_elems;
            for (size_t idx = 0; idx < head_elems; ++idx) {
                S[idx] = f32_to_fp16_bits(fp16_bits_to_f32(S[idx]) * decay);
            }
        }
        stats.state_bytes_read += layer_bytes;
        stats.state_bytes_written += layer_bytes;

        // Pass 2: Retrieve S*k and compute gated error (Read 1 MiB)
        for (int hv = 0; hv < nv; ++hv) {
            const int hk = hv % nk;
            const float beta = beta_b[static_cast<size_t>(t) * nv + hv];
            const float * kh = k_b.data() + static_cast<size_t>(t) * k_dim + hk * dk;
            const float * vh = v_b.data() + static_cast<size_t>(t) * v_dim + hv * dk;
            const uint16_t * S = S_fp16.data() + static_cast<size_t>(hv) * head_elems;
            for (int j = 0; j < dk; ++j) {
                float dot_k = 0.0f;
                const uint16_t * srow = S + static_cast<size_t>(j) * dk;
                for (int i = 0; i < dk; ++i) dot_k += fp16_bits_to_f32(srow[i]) * kh[i];
                err_buf[static_cast<size_t>(hv) * dk + j] = (vh[j] - dot_k) * beta;
            }
        }
        stats.state_bytes_read += layer_bytes;

        // Pass 3: Outer-product state update (Read 1 MiB + Write 1 MiB)
        for (int hv = 0; hv < nv; ++hv) {
            const int hk = hv % nk;
            const float * kh = k_b.data() + static_cast<size_t>(t) * k_dim + hk * dk;
            uint16_t * S = S_fp16.data() + static_cast<size_t>(hv) * head_elems;
            for (int j = 0; j < dk; ++j) {
                const float dj = err_buf[static_cast<size_t>(hv) * dk + j];
                uint16_t * srow = S + static_cast<size_t>(j) * dk;
                for (int i = 0; i < dk; ++i) {
                    srow[i] = f32_to_fp16_bits(fp16_bits_to_f32(srow[i]) + dj * kh[i]);
                }
            }
        }
        stats.state_bytes_read += layer_bytes;
        stats.state_bytes_written += layer_bytes;

        // Pass 4: Query dot product + RMSNorm + sigmoid gate (Read 1 MiB)
        for (int hv = 0; hv < nv; ++hv) {
            const int hk = hv % nk;
            const float * qh = q_b.data() + static_cast<size_t>(t) * k_dim + hk * dk;
            const float * zh = z_b.data() + static_cast<size_t>(t) * v_dim + hv * dk;
            const uint16_t * S = S_fp16.data() + static_cast<size_t>(hv) * head_elems;
            float * yh = y_b.data() + static_cast<size_t>(t) * v_dim + hv * dk;
            float ss = 0.0f;
            for (int j = 0; j < dk; ++j) {
                float dot_q = 0.0f;
                const uint16_t * srow = S + static_cast<size_t>(j) * dk;
                for (int i = 0; i < dk; ++i) dot_q += fp16_bits_to_f32(srow[i]) * qh[i];
                yh[j] = dot_q * scale;
                ss += yh[j] * yh[j];
            }
            const float inv = 1.0f / std::sqrt(ss / static_cast<float>(dk) + cfg.rms_eps);
            for (int j = 0; j < dk; ++j) yh[j] = yh[j] * inv * ssm_nw[j] * sigmoid_fast(zh[j]);
        }
        stats.state_bytes_read += layer_bytes;
    }
}

void test_deltanet_fused_l2() {
    std::printf("\n=== 1. DeltaNet 1 MiB On-Chip L2 Single-Pass Fused Kernel ===\n");
    DeltaNetConfig cfg; // nv=32, nk=16, dk=128 -> 1 MiB FP16 state/layer
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 0.25f);
    std::uniform_real_distribution<float> u_beta(0.05f, 0.65f);
    std::uniform_real_distribution<float> u_decay(0.80f, 0.99f);

    const size_t state_elems = static_cast<size_t>(cfg.nv) * cfg.dk * cfg.dk;
    std::vector<float> S_init_f32(state_elems);
    std::vector<uint16_t> S_init_fp16(state_elems);
    for (size_t i = 0; i < state_elems; ++i) {
        const uint16_t h = f32_to_fp16_bits(dist(rng) * 0.2f);
        S_init_fp16[i] = h;
        S_init_f32[i] = fp16_bits_to_f32(h);
    }

    std::vector<float> ssm_nw(cfg.dk);
    for (int i = 0; i < cfg.dk; ++i) ssm_nw[i] = 0.8f + 0.4f * (static_cast<float>(i) / cfg.dk);

    auto run_case = [&](int B) {
        const int k_dim = cfg.nk * cfg.dk;
        const int v_dim = cfg.nv * cfg.dk;
        std::vector<float> q_b(static_cast<size_t>(B) * k_dim);
        std::vector<float> k_b(static_cast<size_t>(B) * k_dim);
        std::vector<float> v_b(static_cast<size_t>(B) * v_dim);
        std::vector<float> z_b(static_cast<size_t>(B) * v_dim);
        std::vector<float> beta_b(static_cast<size_t>(B) * cfg.nv);
        std::vector<float> decay_b(static_cast<size_t>(B) * cfg.nv);

        for (float & x : q_b) x = dist(rng);
        for (float & x : k_b) x = dist(rng);
        // L2-normalize Q and K per head (matching qwen4exp.hpp)
        for (int t = 0; t < B; ++t) {
            for (int hk = 0; hk < cfg.nk; ++hk) {
                float * qh = q_b.data() + static_cast<size_t>(t) * k_dim + hk * cfg.dk;
                float * kh = k_b.data() + static_cast<size_t>(t) * k_dim + hk * cfg.dk;
                float sq = 0.0f, sk = 0.0f;
                for (int i = 0; i < cfg.dk; ++i) { sq += qh[i] * qh[i]; sk += kh[i] * kh[i]; }
                const float invq = 1.0f / std::sqrt(sq + cfg.rms_eps);
                const float invk = 1.0f / std::sqrt(sk + cfg.rms_eps);
                for (int i = 0; i < cfg.dk; ++i) { qh[i] *= invq; kh[i] *= invk; }
            }
        }
        for (float & x : v_b) x = dist(rng);
        for (float & x : z_b) x = dist(rng) * 2.0f;
        for (float & x : beta_b) x = u_beta(rng);
        for (float & x : decay_b) x = u_decay(rng);

        // Reference FP32
        std::vector<float> S_ref = S_init_f32;
        std::vector<float> y_ref;
        deltanet_reference_step(cfg, B, S_ref, q_b, k_b, v_b, z_b, beta_b, decay_b, ssm_nw, y_ref);

        // Fused L2 FP16
        std::vector<uint16_t> S_fused = S_init_fp16;
        std::vector<float> y_fused(static_cast<size_t>(B) * v_dim, 0.0f);
        DeltaNetTrafficStats fused_stats{};
        deltanet_layer_fused_fp16(cfg, B, S_fused.data(), q_b.data(), k_b.data(), v_b.data(),
                                  z_b.data(), beta_b.data(), decay_b.data(), ssm_nw.data(),
                                  y_fused.data(), true, &fused_stats);

        float max_y_err = 0.0f;
        for (size_t i = 0; i < y_ref.size(); ++i) {
            max_y_err = std::max(max_y_err, std::fabs(y_ref[i] - y_fused[i]));
        }
        float max_s_err = 0.0f;
        for (size_t i = 0; i < S_ref.size(); ++i) {
            max_s_err = std::max(max_s_err, std::fabs(S_ref[i] - fp16_bits_to_f32(S_fused[i])));
        }
        std::printf("  B=%d | max |y_ref - y_fused| = %.6e | max |S_ref - S_fused| = %.6e\n",
                    B, max_y_err, max_s_err);
        check(max_y_err < 1e-3f && max_s_err < 1e-3f,
              B == 1 ? "DeltaNet B=1 numerical parity (< 1e-3)"
                     : "DeltaNet B=8 numerical parity (< 1e-3)");

        // Verify read-only speculative mode leaves S_init_fp16 completely untouched
        if (B == 8) {
            std::vector<uint16_t> S_ro = S_init_fp16;
            std::vector<float> y_ro(static_cast<size_t>(B) * v_dim, 0.0f);
            deltanet_layer_fused_fp16(cfg, B, S_ro.data(), q_b.data(), k_b.data(), v_b.data(),
                                      z_b.data(), beta_b.data(), decay_b.data(), ssm_nw.data(),
                                      y_ro.data(), false, nullptr);
            float ro_y_err = 0.0f;
            for (size_t i = 0; i < y_fused.size(); ++i) {
                ro_y_err = std::max(ro_y_err, std::fabs(y_ro[i] - y_fused[i]));
            }
            const bool state_untouched = (S_ro == S_init_fp16);
            check(state_untouched && ro_y_err < 1e-6f,
                  "DeltaNet B=8 speculative read-only mode (0 state mutation, exact y)");

            // Verify interleaved qkvz_dim stride layout (exact match to qwen4exp.hpp ba_.qkvz_b)
            const size_t qkvz_dim = static_cast<size_t>(2 * k_dim + 2 * v_dim);
            std::vector<float> qkvz_b(static_cast<size_t>(B) * qkvz_dim, 0.0f);
            for (int t = 0; t < B; ++t) {
                float * dst = qkvz_b.data() + static_cast<size_t>(t) * qkvz_dim;
                std::memcpy(dst, q_b.data() + static_cast<size_t>(t) * k_dim, static_cast<size_t>(k_dim) * sizeof(float));
                std::memcpy(dst + k_dim, k_b.data() + static_cast<size_t>(t) * k_dim, static_cast<size_t>(k_dim) * sizeof(float));
                std::memcpy(dst + 2 * k_dim, v_b.data() + static_cast<size_t>(t) * v_dim, static_cast<size_t>(v_dim) * sizeof(float));
                std::memcpy(dst + 2 * k_dim + v_dim, z_b.data() + static_cast<size_t>(t) * v_dim, static_cast<size_t>(v_dim) * sizeof(float));
            }
            std::vector<uint16_t> S_strided = S_init_fp16;
            std::vector<float> y_strided(static_cast<size_t>(B) * v_dim, 0.0f);
            deltanet_layer_fused_fp16(cfg, B, S_strided.data(),
                                      qkvz_b.data(), qkvz_b.data() + k_dim,
                                      qkvz_b.data() + 2 * k_dim, qkvz_b.data() + 2 * k_dim + v_dim,
                                      beta_b.data(), decay_b.data(), ssm_nw.data(), y_strided.data(),
                                      true, nullptr, qkvz_dim, qkvz_dim, qkvz_dim, qkvz_dim);
            float strided_err = 0.0f;
            for (size_t i = 0; i < y_fused.size(); ++i) strided_err = std::max(strided_err, std::fabs(y_strided[i] - y_fused[i]));
            check(strided_err < 1e-6f && S_strided == S_fused,
                  "DeltaNet B=8 interleaved qkvz_dim stride parity (qwen4exp.hpp zero-copy)");
        }

        // Microbenchmark: Fused Single-Pass vs Separated Multi-Pass
        constexpr int kIters = 10;
        std::vector<uint16_t> S_bench_fused = S_init_fp16;
        DeltaNetTrafficStats stats_f{};
        auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < kIters; ++it) {
            deltanet_layer_fused_fp16(cfg, B, S_bench_fused.data(), q_b.data(), k_b.data(), v_b.data(),
                                      z_b.data(), beta_b.data(), decay_b.data(), ssm_nw.data(),
                                      y_fused.data(), true, &stats_f);
        }
        auto t1 = std::chrono::steady_clock::now();
        const double fused_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / kIters;

        std::vector<uint16_t> S_bench_sep = S_init_fp16;
        std::vector<float> y_sep(static_cast<size_t>(B) * v_dim, 0.0f);
        DeltaNetTrafficStats stats_s{};
        auto t2 = std::chrono::steady_clock::now();
        for (int it = 0; it < kIters; ++it) {
            deltanet_unfused_separated_fp16(cfg, B, S_bench_sep, q_b, k_b, v_b, z_b,
                                            beta_b, decay_b, ssm_nw, y_sep, stats_s);
        }
        auto t3 = std::chrono::steady_clock::now();
        const double sep_us = std::chrono::duration<double, std::micro>(t3 - t2).count() / kIters;

        const double fused_mib = static_cast<double>(stats_f.total_state_bytes()) / (kIters * 1048576.0);
        const double sep_mib   = static_cast<double>(stats_s.total_state_bytes()) / (kIters * 1048576.0);
        std::printf("  [Bench B=%d] Fused: %.1f us/layer (%.2f MiB state I/O) vs Separated: %.1f us/layer (%.2f MiB state I/O) -> %.2fx speedup, %.1fx less state traffic\n",
                    B, fused_us, fused_mib, sep_us, sep_mib, sep_us / fused_us, sep_mib / fused_mib);
        check(fused_mib < sep_mib && fused_us < sep_us,
              B == 1 ? "DeltaNet B=1 fused beats separated in latency & traffic"
                     : "DeltaNet B=8 fused beats separated in latency & traffic");
    };

    run_case(1);
    run_case(8);
}

void test_nvfp4_kv() {
    std::printf("\n=== 2. Qwen4 Native QAT NVFP4 KV Cache Kernel ===\n");
    constexpr int dh = 256;
    constexpr int n_kv = 2;
    std::mt19937 rng(1337);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    // 1. Exact byte savings vs K8V4
    constexpr size_t kBlockQ8_0Bytes = 34; // 2 B fp16 scale + 32 B int8
    constexpr size_t kBlockQ4_0Bytes = 18; // 2 B fp16 scale + 16 B 4-bit
    constexpr size_t k8v4_bytes_per_head = (dh / 32) * (kBlockQ8_0Bytes + kBlockQ4_0Bytes); // 272 + 144 = 416 B
    constexpr size_t nvfp4_bytes_per_head = (dh / 16) * sizeof(NvFp4Block16) * 2;           // 144 + 144 = 288 B
    const double savings_pct = 100.0 * static_cast<double>(k8v4_bytes_per_head - nvfp4_bytes_per_head) /
                               static_cast<double>(k8v4_bytes_per_head);
    std::printf("  Footprint per head/token: K8V4 = %zu B vs NVFP4 = %zu B -> exact savings = %.2f%%\n",
                k8v4_bytes_per_head, nvfp4_bytes_per_head, savings_pct);
    check(nvfp4_bytes_per_head == 288 && k8v4_bytes_per_head == 416 && savings_pct > 30.0,
          "NVFP4 achieves >30% exact byte reduction vs K8V4 (288 B vs 416 B = 30.77%)");

    // 2. Cosine similarity across 256 random K/V vectors (head_dim=256)
    double min_cos = 1.0;
    double sum_cos = 0.0;
    constexpr int kTrials = 256;
    std::vector<float> orig(dh), recon(dh);
    std::vector<NvFp4Block16> packed(dh / 16);

    for (int t = 0; t < kTrials; ++t) {
        for (int i = 0; i < dh; ++i) orig[i] = dist(rng) * 1.5f;
        // Inject occasional realistic outlier channels
        orig[t % dh] *= 3.0f;
        quantize_kv_nvfp4(orig.data(), packed.data(), dh, 1.0f);
        dequantize_nvfp4(packed.data(), recon.data(), dh, 1.0f);

        double dot = 0.0, n1 = 0.0, n2 = 0.0;
        for (int i = 0; i < dh; ++i) {
            dot += static_cast<double>(orig[i]) * recon[i];
            n1  += static_cast<double>(orig[i]) * orig[i];
            n2  += static_cast<double>(recon[i]) * recon[i];
        }
        const double cos_sim = dot / (std::sqrt(n1 * n2) + 1e-12);
        min_cos = std::min(min_cos, cos_sim);
        sum_cos += cos_sim;
    }
    const double avg_cos = sum_cos / kTrials;
    std::printf("  NVFP4 E2M1 encode/decode (%d x dim=%d): avg cosine = %.5f, min cosine = %.5f\n",
                kTrials, dh, avg_cos, min_cos);
    check(avg_cos >= 0.992 && min_cos >= 0.985, "NVFP4 cosine similarity >= 0.992");

    // 3. Fused dot_q_k_nvfp4, dot_q_k_nvfp4_4q, axpy_v_nvfp4, axpy_v_nvfp4_4q exactness
    std::vector<float> q[4];
    for (int r = 0; r < 4; ++r) {
        q[r].resize(dh);
        for (int i = 0; i < dh; ++i) q[r][i] = dist(rng);
    }
    std::vector<float> k_src(dh), v_src(dh), k_deq(dh), v_deq(dh);
    for (int i = 0; i < dh; ++i) { k_src[i] = dist(rng); v_src[i] = dist(rng); }
    std::vector<NvFp4Block16> k_nv(dh / 16), v_nv(dh / 16);
    quantize_kv_nvfp4(k_src.data(), k_nv.data(), dh, 1.25f);
    quantize_kv_nvfp4(v_src.data(), v_nv.data(), dh, 0.75f);
    dequantize_nvfp4(k_nv.data(), k_deq.data(), dh, 1.25f);
    dequantize_nvfp4(v_nv.data(), v_deq.data(), dh, 0.75f);

    float dot_ref = 0.0f;
    for (int i = 0; i < dh; ++i) dot_ref += q[0][i] * k_deq[i];
    const float dot_fused = dot_q_k_nvfp4(q[0].data(), k_nv.data(), dh, 1.25f);
    float scores_4q[4];
    dot_q_k_nvfp4_4q(q[0].data(), q[1].data(), q[2].data(), q[3].data(), k_nv.data(), dh, 1.25f, scores_4q);
    float max_dot_err = std::fabs(dot_ref - dot_fused);
    for (int r = 0; r < 4; ++r) {
        float sr = 0.0f;
        for (int i = 0; i < dh; ++i) sr += q[r][i] * k_deq[i];
        max_dot_err = std::max(max_dot_err, std::fabs(sr - scores_4q[r]));
    }

    std::vector<float> acc_ref(dh, 0.5f), acc_fused(dh, 0.5f);
    const float w4[4] = {0.35f, 0.25f, 0.15f, 0.25f};
    for (int i = 0; i < dh; ++i) acc_ref[i] += w4[0] * v_deq[i];
    axpy_v_nvfp4(acc_fused.data(), v_nv.data(), dh, w4[0], 0.75f);
    float max_axpy_err = 0.0f;
    for (int i = 0; i < dh; ++i) max_axpy_err = std::max(max_axpy_err, std::fabs(acc_ref[i] - acc_fused[i]));

    std::vector<float> a4[4];
    for (int r = 0; r < 4; ++r) a4[r].assign(dh, 0.0f);
    axpy_v_nvfp4_4q(a4[0].data(), a4[1].data(), a4[2].data(), a4[3].data(), v_nv.data(), dh, w4, 0.75f);
    for (int r = 0; r < 4; ++r) {
        for (int i = 0; i < dh; ++i) {
            max_axpy_err = std::max(max_axpy_err, std::fabs(a4[r][i] - w4[r] * v_deq[i]));
        }
    }
    std::printf("  Fused dot_q_k max err = %.6e | axpy_v max err = %.6e\n", max_dot_err, max_axpy_err);
    check(max_dot_err < 1e-4f && max_axpy_err < 1e-5f, "NVFP4 fused dot_q_k & axpy_v exact parity");

    // 4. Binary serialization / deserialization round-trip (save_slot / restore_slot readiness)
    NvFp4KvCache cache_a, cache_b;
    cache_a.init(128, n_kv, dh, 1.1f, 0.9f);
    cache_b.init(128, n_kv, dh, 1.0f, 1.0f);
    for (int pos = 0; pos < 32; ++pos) {
        for (int h = 0; h < n_kv; ++h) {
            for (int i = 0; i < dh; ++i) { k_src[i] = dist(rng); v_src[i] = dist(rng); }
            cache_a.write_kv(pos, h, k_src.data(), v_src.data());
        }
    }
    std::vector<uint8_t> blob;
    const bool ser_ok = cache_a.serialize(32, blob);
    int restored_len = 0;
    const bool deser_ok = cache_b.deserialize(blob.data(), blob.size(), restored_len);
    const size_t check_blocks = static_cast<size_t>(32) * n_kv * (dh / 16);
    const bool bit_exact = (restored_len == 32) &&
                           (std::memcmp(cache_a.k.data(), cache_b.k.data(), check_blocks * sizeof(NvFp4Block16)) == 0) &&
                           (std::memcmp(cache_a.v.data(), cache_b.v.data(), check_blocks * sizeof(NvFp4Block16)) == 0);
    // Flip 1 bit to verify checksum rejects corrupted slot
    blob.back() ^= 0x01u;
    int bad_len = 0;
    const bool corrupt_rejected = !cache_b.deserialize(blob.data(), blob.size(), bad_len);
    check(ser_ok && deser_ok && bit_exact && corrupt_rejected,
          "NVFP4 binary serialize/deserialize round-trip & checksum validation");
}

void test_qsa_indexer() {
    std::printf("\n=== 3. Qwen4 Native Sparse Attention (QSA) Block Indexer ===\n");
    QsaConfig cfg;
    cfg.n_kv_heads = 2;
    cfg.head_dim = 256;
    cfg.block_size = 4;
    cfg.dense_threshold = 2048;
    cfg.top_k_blocks = 512;
    cfg.sink_blocks = 16;
    cfg.local_blocks = 64;
    cfg.max_ctx = 65536;

    QsaBlockIndexer indexer(cfg);
    QsaWorkspace ws;
    QsaSelection sel;

    // 1. Zero-overhead passthrough for seq_len <= 2048
    std::vector<float> q_4x(4 * cfg.head_dim, 0.1f);
    indexer.select_blocks(0, 2048, q_4x.data(), 4, ws, sel);
    check(sel.is_dense_passthrough && sel.active_tokens == 2048 && sel.selected_blocks.empty(),
          "QSA seq_len=2048 zero-overhead dense passthrough");

    // 2. Populate seq_len = 32768 (8192 blocks) with planted high-relevance needle blocks
    constexpr int kSeqLen = 32768;
    constexpr int kTotalBlocks = kSeqLen / 4; // 8192
    std::mt19937 rng(2026);
    std::normal_distribution<float> noise(0.0f, 0.35f);

    // Create 4 unit-normalized query heads (4Q/1K MQA group)
    for (int r = 0; r < 4; ++r) {
        float * qr = q_4x.data() + static_cast<size_t>(r) * cfg.head_dim;
        float ss = 0.0f;
        for (int i = 0; i < cfg.head_dim; ++i) { qr[i] = noise(rng); ss += qr[i] * qr[i]; }
        const float inv = 1.0f / std::sqrt(ss);
        for (int i = 0; i < cfg.head_dim; ++i) qr[i] *= inv;
    }

    // Plant 20 high-relevance blocks across the middle context [16, 8128)
    const std::vector<int> needle_blocks = {
        42, 128, 333, 512, 777, 1024, 1500, 2048, 2500, 3000,
        3555, 4096, 4800, 5200, 5777, 6100, 6666, 7100, 7500, 8000
    };
    std::unordered_set<int> needle_set(needle_blocks.begin(), needle_blocks.end());

    std::vector<float> k_buf(cfg.head_dim);
    for (int b = 0; b < kTotalBlocks; ++b) {
        if (needle_set.count(b)) {
            // Align block summary with one of the 4 query heads + mild noise
            const int target_q = b % 4;
            const float * qt = q_4x.data() + static_cast<size_t>(target_q) * cfg.head_dim;
            for (int i = 0; i < cfg.head_dim; ++i) k_buf[i] = qt[i] * 2.5f + noise(rng) * 0.1f;
        } else {
            for (int i = 0; i < cfg.head_dim; ++i) k_buf[i] = noise(rng);
        }
        indexer.set_block_summary(0, b, k_buf.data());
    }

    // Run selection & verify recall, sink/local retention, and sorted order
    indexer.select_blocks(0, kSeqLen, q_4x.data(), 4, ws, sel);
    std::unordered_set<int> selected_set(sel.selected_blocks.begin(), sel.selected_blocks.end());

    int needle_hits = 0;
    for (int nb : needle_blocks) {
        if (selected_set.count(nb)) ++needle_hits;
    }
    const double recall = 100.0 * static_cast<double>(needle_hits) / static_cast<double>(needle_blocks.size());

    bool all_sink = true;
    for (int b = 0; b < cfg.sink_blocks; ++b) {
        if (!selected_set.count(b)) all_sink = false;
    }
    bool all_local = true;
    for (int b = kTotalBlocks - cfg.local_blocks; b < kTotalBlocks; ++b) {
        if (!selected_set.count(b)) all_local = false;
    }
    bool strictly_sorted = true;
    for (size_t i = 1; i < sel.selected_blocks.size(); ++i) {
        if (sel.selected_blocks[i] <= sel.selected_blocks[i - 1]) strictly_sorted = false;
    }

    // Measure single-selection microsecond latency at seq_len = 32768
    constexpr int kRuns = 200;
    auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < kRuns; ++r) {
        indexer.select_blocks(0, kSeqLen, q_4x.data(), 4, ws, sel);
    }
    auto t1 = std::chrono::steady_clock::now();
    const double avg_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / kRuns;

    std::printf("  QSA @ seq_len=%d (%d blocks -> top %zu blocks = %d tokens): recall = %.1f%% (%d/%zu), latency = %.1f us/select\n",
                kSeqLen, kTotalBlocks, sel.selected_blocks.size(), sel.active_tokens,
                recall, needle_hits, needle_blocks.size(), avg_us);
    check(!sel.is_dense_passthrough && sel.selected_blocks.size() == static_cast<size_t>(cfg.top_k_blocks) &&
          sel.active_tokens == 2048,
          "QSA caps active context at 512 blocks (2048 tokens)");
    check(recall >= 95.0, "QSA high-relevance needle block recall >= 95%");
    check(all_sink && all_local && strictly_sorted,
          "QSA preserves all 16 Sink + 64 Local blocks in strictly ascending order");

    // 3. Verify token-by-token append_key + interleaved 2*head_dim q_stride (attn_q_full_ layout)
    QsaBlockIndexer idx_tok(cfg);
    std::vector<float> k_tok(cfg.head_dim, 0.0f);
    for (int pos = 0; pos < 2560; ++pos) {
        const int blk = pos / cfg.block_size;
        if (blk == 200) {
            std::memcpy(k_tok.data(), q_4x.data(), static_cast<size_t>(cfg.head_dim) * sizeof(float));
            for (float & v : k_tok) v *= 3.0f;
        } else {
            for (int i = 0; i < cfg.head_dim; ++i) k_tok[i] = noise(rng) * 0.2f;
        }
        idx_tok.append_key(0, pos, k_tok.data());
    }
    std::vector<float> q_interleaved(4 * 2 * cfg.head_dim, -99.0f);
    for (int r = 0; r < 4; ++r) {
        std::memcpy(q_interleaved.data() + static_cast<size_t>(r) * 2 * cfg.head_dim,
                    q_4x.data() + static_cast<size_t>(r) * cfg.head_dim,
                    static_cast<size_t>(cfg.head_dim) * sizeof(float));
    }
    QsaSelection sel_tok;
    idx_tok.select_blocks(0, 2560, q_interleaved.data(), 4, ws, sel_tok, 2 * cfg.head_dim);
    const bool hit_200 = std::binary_search(sel_tok.selected_blocks.begin(), sel_tok.selected_blocks.end(), 200);
    check(!sel_tok.is_dense_passthrough && hit_200,
          "QSA append_key token ingestion + 2*head_dim q_stride (attn_q_full_ zero-copy)");
}

} // namespace

int main() {
    test_deltanet_fused_l2();
    test_nvfp4_kv();
    test_qsa_indexer();

    if (g_failures == 0) {
        std::printf("\nALL ON-CHIP KERNEL TESTS PASSED!\n");
        return 0;
    }
    std::fprintf(stderr, "\n%d TEST(S) FAILED!\n", g_failures);
    return 1;
}

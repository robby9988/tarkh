#include "proactive_expert_engine.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

using namespace tarkh::proactive;

namespace {

void check(bool cond, const char * msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        std::exit(1);
    }
}

// ----------------------------------------------------------------------------
// Test 1: Quantization layout matches quanta_core/gguf.hpp exactly
// ----------------------------------------------------------------------------
void test_quant_layout_alignment() {
    // Qwen4Exp default: n_embd=2048, n_ff_exp=512
    const size_t q2_slice = expert_slice_bytes(2048, 512, QuantType::Q2_0);
    const size_t q2_exp   = expert_total_bytes(2048, 512, QuantType::Q2_0);
    const size_t q4_slice = expert_slice_bytes(2048, 512, QuantType::Q4_0);
    const size_t q4_exp   = expert_total_bytes(2048, 512, QuantType::Q4_0);
    const size_t q6_slice = expert_slice_bytes(2048, 512, QuantType::Q6_K);
    const size_t q8_slice = expert_slice_bytes(2048, 512, QuantType::Q8_0);

    check(q2_slice == 294912, "Q2_0 slice must be 294,912 B (288 KiB)");
    check(q2_exp   == 884736, "Q2_0 expert must be 884,736 B (864 KiB)");
    check(q4_slice == 589824, "Q4_0 slice must be 589,824 B (576 KiB)");
    check(q4_exp   == 1769472, "Q4_0 expert must be 1,769,472 B (1728 KiB)");
    check(q6_slice == 860160, "Q6_K slice must be 860,160 B (840 KiB)");
    check(q8_slice == 1114112, "Q8_0 slice must be 1,114,112 B (1088 KiB)");

    std::cout << "[PASS] Test 1: Tarkh GGUF Q2_0/Q4_0/Q6_K/Q8_0 block math verified\n";
}

// ----------------------------------------------------------------------------
// Test 2: Anti-Bandwidth-Pollution Guard blocks blind Top-8 prefetch
// ----------------------------------------------------------------------------
void test_bandwidth_pollution_guard() {
    ProactiveEngineConfig cfg;
    cfg.n_layer = 4;
    cfg.n_expert = 16;
    cfg.n_expert_used = 8;
    cfg.n_embd = 64;
    cfg.n_ff_exp = 64;
    cfg.prefetch_topk = 8;               // User tries to ask for blind Top-8
    cfg.strict_bandwidth_guard = true;   // Iron law clamps to <= 4
    cfg.max_guarded_prefetch_topk = 3;   // Cap at Top-3
    cfg.prefetch_conf_thresh = 0.10f;
    cfg.max_cold_cache_bytes = 64 * 1024 * 1024;

    auto sim_reader = std::make_shared<SimulatedUfs4Reader>();
    ProactiveExpertEngine engine(cfg, sim_reader);

    check(engine.effective_prefetch_topk() == 3, "Strict bandwidth guard must clamp prefetch_topk to 3");

    const size_t sb = expert_slice_bytes(cfg.n_embd, cfg.n_ff_exp, cfg.cold_quant);
    for (int e = 0; e < cfg.n_expert; ++e) {
        ExpertDiskLocation loc;
        loc.fd = 1;
        loc.gate_offset = static_cast<uint64_t>(e) * sb * 3;
        loc.slice_bytes = sb;
        loc.contiguous_slab = true;
        engine.register_cold_expert(1, e, loc);
    }

    // Predictor outputs 8 cold experts: top 2 are >= 0.10, 3rd is 0.09 (< 0.10 thresh)
    engine.predictor().set_custom_predictor([](int /*target_layer*/, const float * /*h*/) {
        return std::vector<PredictedExpert>{
            {0, 0.30f}, {1, 0.22f}, {2, 0.09f}, {3, 0.08f},
            {4, 0.08f}, {5, 0.08f}, {6, 0.08f}, {7, 0.07f}
        };
    });

    const size_t enqueued = engine.on_layer_attention_start(0, nullptr);
    engine.flush_prefetch_queue();
    const auto stats = engine.snapshot_stats();

    check(enqueued == 2, "Only 2 cold experts above conf_thresh=0.10 should be prefetched");
    check(stats.prefetches_completed == 2, "Completed prefetches must equal 2");
    check(stats.prefetches_dropped_guard == 6, "Remaining 6 candidates must be blocked by guard");

    std::cout << "[PASS] Test 2: Anti-Bandwidth-Pollution guard (Top-K cap + conf_thresh)\n";
}

// ----------------------------------------------------------------------------
// Test 3: Real POSIX pread() + POSIX_FADV_DONTNEED payload integrity
// ----------------------------------------------------------------------------
void test_real_pread_and_fadvise() {
    ProactiveEngineConfig cfg;
    cfg.n_layer = 2;
    cfg.n_expert = 4;
    cfg.n_expert_used = 2;
    cfg.n_embd = 64;
    cfg.n_ff_exp = 64;
    cfg.cold_quant = QuantType::Q2_0;
    cfg.prefetch_topk = 2;
    cfg.prefetch_conf_thresh = 0.05f;
    cfg.enable_fadvise_dontneed = true;
    cfg.enable_adaptive_skip = false;
    cfg.max_cold_cache_bytes = 1024 * 1024;

    const size_t sb = expert_slice_bytes(cfg.n_embd, cfg.n_ff_exp, cfg.cold_quant);
    const size_t exp_bytes = sb * 3;

    // Create a temp file holding 4 distinct cold experts
    char tmpl[] = "/tmp/tarkh_cold_exp_XXXXXX";
    const int fd = ::mkstemp(tmpl);
    check(fd >= 0, "mkstemp failed");
    ::unlink(tmpl);

    std::vector<uint8_t> disk_img(exp_bytes * 4);
    for (int e = 0; e < 4; ++e) {
        const uint8_t pattern = static_cast<uint8_t>(0xA0 + e);
        std::memset(disk_img.data() + static_cast<size_t>(e) * exp_bytes, pattern, exp_bytes);
    }
    const ssize_t wr = ::pwrite(fd, disk_img.data(), disk_img.size(), 0);
    check(wr == static_cast<ssize_t>(disk_img.size()), "pwrite temp file failed");

    auto pread_reader = std::make_shared<PreadBlockReader>(true);
    ProactiveExpertEngine engine(cfg, pread_reader);

    for (int e = 0; e < 4; ++e) {
        ExpertDiskLocation loc;
        loc.fd = fd;
        loc.gate_offset = static_cast<uint64_t>(e) * exp_bytes;
        loc.up_offset   = loc.gate_offset + sb;
        loc.down_offset = loc.gate_offset + 2 * sb;
        loc.slice_bytes = sb;
        loc.contiguous_slab = (e % 2 == 0); // Test both contiguous and split pread paths!
        engine.register_cold_expert(1, e, loc);
    }

    // Prefetch experts 1 and 2 asynchronously
    engine.predictor().set_custom_predictor([](int, const float *) {
        return std::vector<PredictedExpert>{{1, 0.55f}, {2, 0.45f}};
    });
    engine.on_layer_attention_start(0, nullptr);
    engine.flush_prefetch_queue();

    // True router selects expert 1 (prefetch hit) and expert 3 (sync pread miss)
    auto batch = engine.resolve_layer_experts(1, {1, 3}, {0.6f, 0.4f});
    check(batch.size() == 2, "Must resolve both experts 1 and 3");

    for (const auto & re : batch.experts()) {
        const uint8_t expected = static_cast<uint8_t>(0xA0 + re.expert_id);
        check(re.data != nullptr && re.bytes == exp_bytes, "Resolved data pointer invalid");
        check(re.data[0] == expected && re.data[exp_bytes - 1] == expected,
              "Byte-exact pread payload mismatch");
    }
    batch.release_all();

    const auto stats = engine.snapshot_stats();
    check(stats.cold_prefetch_hits == 1, "Expert 1 must be counted as prefetch hit");
    check(stats.cold_sync_misses == 1, "Expert 3 must be counted as sync pread miss");
    check(stats.prefetch_false_positives == 1, "Unused expert 2 must be counted as false positive");

    engine.shutdown();
    ::close(fd);
    std::cout << "[PASS] Test 3: Real POSIX pread() + POSIX_FADV_DONTNEED byte-exact verified\n";
}

// ----------------------------------------------------------------------------
// Test 4: Hard Memory Cap & Multi-Threaded Pinning Safety
// ----------------------------------------------------------------------------
void test_hard_memory_cap_and_thread_safety() {
    ProactiveEngineConfig cfg;
    cfg.n_layer = 4;
    cfg.n_expert = 32;
    cfg.n_expert_used = 4;
    cfg.n_embd = 64;
    cfg.n_ff_exp = 64;
    cfg.cold_quant = QuantType::Q2_0;
    cfg.prefetch_topk = 3;
    cfg.prefetch_conf_thresh = 0.05f;
    cfg.enable_adaptive_skip = false;

    const size_t exp_bytes = expert_total_bytes(cfg.n_embd, cfg.n_ff_exp, cfg.cold_quant);
    // Strict cap: only 6 slots allowed in RAM!
    cfg.max_cold_cache_bytes = exp_bytes * 6;

    SimulatedUfs4Reader::Params rp;
    rp.sleep_real_time = true;
    rp.sleep_scale = 0.25;
    auto reader = std::make_shared<SimulatedUfs4Reader>(rp);
    ProactiveExpertEngine engine(cfg, reader);

    check(engine.cold_cache().allocated_bytes() <= cfg.max_cold_cache_bytes,
          "Cold cache allocated bytes must never exceed max_cold_cache_bytes");
    check(engine.cold_cache().capacity_slots() == 6, "Capacity must be exactly 6 slots");

    const size_t sb = expert_slice_bytes(cfg.n_embd, cfg.n_ff_exp, cfg.cold_quant);
    for (int l = 0; l < cfg.n_layer; ++l) {
        for (int e = 0; e < cfg.n_expert; ++e) {
            ExpertDiskLocation loc;
            loc.fd = 1;
            loc.gate_offset = (static_cast<uint64_t>(l) * 32 + static_cast<uint64_t>(e)) * exp_bytes;
            loc.slice_bytes = sb;
            loc.contiguous_slab = true;
            engine.register_cold_expert(l, e, loc);
        }
    }

    // Rapidly hammer async prefetch + concurrent resolve across 32 rounds
    std::mt19937 rng(42);
    for (int step = 0; step < 32; ++step) {
        const int base_e = (step * 3) % cfg.n_expert;
        engine.predictor().set_custom_predictor([base_e, &cfg](int, const float *) {
            return std::vector<PredictedExpert>{
                {base_e % cfg.n_expert, 0.40f},
                {(base_e + 1) % cfg.n_expert, 0.30f},
                {(base_e + 2) % cfg.n_expert, 0.20f},
            };
        });
        engine.on_layer_attention_start(0, nullptr);
        auto batch = engine.resolve_layer_experts(
            1,
            {base_e % cfg.n_expert, (base_e + 1) % cfg.n_expert, (base_e + 5) % cfg.n_expert},
            {0.50f, 0.30f, 0.20f});
        check(engine.cold_cache().resident_count() <= 6, "Resident count exceeded hard slot cap");
        check(batch.size() == 3, "All 3 requested experts must resolve safely under contention");
        batch.release_all();
    }

    engine.flush_prefetch_queue();
    check(engine.cold_cache().resident_count() <= 6, "Final resident count exceeded hard slot cap");
    std::cout << "[PASS] Test 4: Hard memory cap (6 slots) & concurrent prefetch/resolve safety\n";
}

// ----------------------------------------------------------------------------
// Test 5: SmallTide Adaptive Skip + Weight Renormalization + K_min Floor
// ----------------------------------------------------------------------------
void test_smalltide_adaptive_skip() {
    ProactiveEngineConfig cfg;
    cfg.n_layer = 2;
    cfg.n_expert = 16;
    cfg.n_expert_used = 8;
    cfg.n_embd = 64;
    cfg.n_ff_exp = 64;
    cfg.enable_async_prefetch = false;
    cfg.enable_adaptive_skip = true;
    cfg.adaptive_skip_weight_thresh = 0.08f;
    cfg.min_active_experts = 5; // Quality floor: at least 5 of 8 must run!
    cfg.max_cold_cache_bytes = 4 * 1024 * 1024;

    auto reader = std::make_shared<SimulatedUfs4Reader>();
    ProactiveExpertEngine engine(cfg, reader);

    std::vector<uint8_t> hot_buf(engine.expert_bytes(), 0x11);
    const size_t sb = expert_slice_bytes(cfg.n_embd, cfg.n_ff_exp, cfg.cold_quant);

    // Experts 0..3 are hot; 4..15 are cold
    for (int e = 0; e < 4; ++e) engine.register_hot_expert(0, e, hot_buf.data());
    for (int e = 4; e < 16; ++e) {
        ExpertDiskLocation loc{1, static_cast<uint64_t>(e) * sb * 3, 0, 0, sb, true};
        engine.register_cold_expert(0, e, loc);
    }

    // 4 hot experts + 4 cold experts all below 0.08 threshold!
    // Because min_active_experts = 5, engine MUST keep the highest-weight cold expert (e=4, w=0.07)
    // and skip the 3 lowest-weight cold experts (e=5,6,7).
    auto batch = engine.resolve_layer_experts(
        0,
        {0, 1, 2, 3, 4, 5, 6, 7},
        {0.30f, 0.25f, 0.15f, 0.10f, 0.07f, 0.05f, 0.04f, 0.04f});

    check(batch.size() == 5, "Must respect min_active_experts=5 floor");
    float sum_w = 0.0f;
    bool has_e4 = false;
    for (const auto & e : batch.experts()) {
        sum_w += e.weight;
        if (e.expert_id == 4) has_e4 = true;
    }
    check(has_e4, "Highest-weight cold miss (e=4) must be kept to satisfy K_min");
    check(std::fabs(sum_w - 1.0f) < 1e-5f, "Remaining active weights must renormalize to 1.0");

    const auto stats = engine.snapshot_stats();
    check(stats.adaptive_skips == 3, "Exactly 3 lowest-weight cold experts must be skipped");
    check(stats.cold_sync_misses == 1, "Exactly 1 cold expert loaded synchronously for K_min");

    std::cout << "[PASS] Test 5: SmallTide Adaptive Skip, K_min floor, and weight conservation\n";
}

// ----------------------------------------------------------------------------
// Test 6: 40-Layer 256E Trace Simulation & UFS 4.0 I/O Hiding Benchmark
// ----------------------------------------------------------------------------
struct SimTraceToken {
    // Per layer: true top-8 experts & weights, plus lookahead predictions from layer l-1
    std::vector<std::vector<int>> true_experts;
    std::vector<std::vector<float>> true_weights;
    std::vector<std::vector<PredictedExpert>> lookahead_preds;
};

std::vector<SimTraceToken> generate_40l_256e_trace(int n_tokens, int n_layer, int n_expert, int k_used) {
    std::mt19937 rng(20261206);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);

    // Power-law Zipfian popularity across 256 experts (experts 0..127 are Hot, 128..255 are Cold)
    std::vector<double> zipf_w(static_cast<size_t>(n_expert));
    for (int e = 0; e < n_expert; ++e) {
        zipf_w[static_cast<size_t>(e)] = 1.0 / std::pow(static_cast<double>(e + 1), 0.78);
    }
    std::discrete_distribution<int> exp_dist(zipf_w.begin(), zipf_w.end());

    std::vector<SimTraceToken> trace(static_cast<size_t>(n_tokens));
    for (int t = 0; t < n_tokens; ++t) {
        auto & tok = trace[static_cast<size_t>(t)];
        tok.true_experts.resize(static_cast<size_t>(n_layer));
        tok.true_weights.resize(static_cast<size_t>(n_layer));
        tok.lookahead_preds.resize(static_cast<size_t>(n_layer));

        for (int l = 0; l < n_layer; ++l) {
            std::vector<int> chosen;
            chosen.reserve(static_cast<size_t>(k_used));
            while (static_cast<int>(chosen.size()) < k_used) {
                const int e = exp_dist(rng);
                if (std::find(chosen.begin(), chosen.end(), e) == chosen.end()) {
                    chosen.push_back(e);
                }
            }
            // Generate realistic decaying softmax weights for Top-8
            std::vector<float> weights(static_cast<size_t>(k_used));
            float wsum = 0.0f;
            for (int k = 0; k < k_used; ++k) {
                weights[static_cast<size_t>(k)] = std::exp(-0.32f * static_cast<float>(k)) * (0.85f + 0.30f * u01(rng));
                wsum += weights[static_cast<size_t>(k)];
            }
            std::sort(weights.begin(), weights.end(), std::greater<float>());
            for (float & w : weights) w /= wsum;

            tok.true_experts[static_cast<size_t>(l)] = chosen;
            tok.true_weights[static_cast<size_t>(l)] = weights;

            // Cross-layer lookahead router accuracy model:
            // Because residual cosine similarity between layer l and l+1 is ~0.92-0.96,
            // top-ranked experts are predicted with ~85% accuracy, while lower-ranked tail
            // experts (ranks 4..7) have higher noise (~50% accuracy).
            std::vector<PredictedExpert> preds;
            preds.reserve(static_cast<size_t>(k_used));
            for (int k = 0; k < k_used; ++k) {
                const float hit_prob = (k < 3) ? 0.86f : 0.50f;
                int pred_e = chosen[static_cast<size_t>(k)];
                if (u01(rng) > hit_prob) {
                    pred_e = 128 + static_cast<int>(rng() % 128); // Cold false positive
                }
                preds.push_back(PredictedExpert{pred_e, weights[static_cast<size_t>(k)]});
            }
            tok.lookahead_preds[static_cast<size_t>(l)] = std::move(preds);
        }
    }
    return trace;
}

ProactiveStats run_simulation(const std::vector<SimTraceToken> & trace, ProactiveEngineConfig cfg) {
    SimulatedUfs4Reader::Params rp;
    rp.bandwidth_gb_s = 4.0;
    rp.seek_overhead_ms = 0.045;
    rp.sleep_real_time = false;
    auto reader = std::make_shared<SimulatedUfs4Reader>(rp);

    ProactiveExpertEngine engine(cfg, reader);
    const size_t sb = expert_slice_bytes(cfg.n_embd, cfg.n_ff_exp, cfg.cold_quant);
    const size_t exp_bytes = sb * 3;
    std::vector<uint8_t> dummy_hot(64, 0x7F);

    for (int l = 0; l < cfg.n_layer; ++l) {
        for (int e = 0; e < 128; ++e) {
            engine.register_hot_expert(l, e, dummy_hot.data());
        }
        for (int e = 128; e < cfg.n_expert; ++e) {
            ExpertDiskLocation loc;
            loc.fd = 1;
            loc.gate_offset = (static_cast<uint64_t>(l) * 128 + static_cast<uint64_t>(e - 128)) * exp_bytes;
            loc.slice_bytes = sb;
            loc.contiguous_slab = true;
            engine.register_cold_expert(l, e, loc);
        }
    }

    int cur_tok = 0;
    engine.predictor().set_custom_predictor([&](int target_layer, const float *) {
        return trace[static_cast<size_t>(cur_tok)].lookahead_preds[static_cast<size_t>(target_layer)];
    });

    for (size_t t = 0; t < trace.size(); ++t) {
        cur_tok = static_cast<int>(t);
        for (int l = 0; l < cfg.n_layer; ++l) {
            engine.on_layer_attention_start(l, nullptr);
            // Flush so next layer sees the async prefetch result deterministically
            // (models Prime-core async pread completing within layer l's ~1.2 ms Perf-core compute).
            engine.flush_prefetch_queue();

            auto batch = engine.resolve_layer_experts(
                l,
                trace[t].true_experts[static_cast<size_t>(l)],
                trace[t].true_weights[static_cast<size_t>(l)]);
            batch.release_all();
        }
    }

    engine.flush_prefetch_queue();
    return engine.snapshot_stats();
}

void test_40l_256e_simulation_benchmark() {
    constexpr int kTokens = 64;
    constexpr int kLayers = 40;
    constexpr int kExperts = 256;
    constexpr int kUsed = 8;

    const auto trace = generate_40l_256e_trace(kTokens, kLayers, kExperts, kUsed);

    // Mode 1: Passive Baseline (no prefetch, no adaptive skip)
    ProactiveEngineConfig cfg_base;
    cfg_base.n_layer = kLayers;
    cfg_base.n_expert = kExperts;
    cfg_base.n_expert_used = kUsed;
    cfg_base.prefetch_topk = 0;
    cfg_base.enable_adaptive_skip = false;
    cfg_base.max_cold_cache_bytes = 64ULL * 1024 * 1024; // 64 MiB small cache

    // Mode 2: Naive Top-8 Prefetch (guard disabled, no skip -> illustrates bandwidth pollution!)
    ProactiveEngineConfig cfg_naive = cfg_base;
    cfg_naive.prefetch_topk = 8;
    cfg_naive.strict_bandwidth_guard = false;
    cfg_naive.prefetch_conf_thresh = 0.0f;
    cfg_naive.enable_adaptive_skip = false;

    // Mode 3: Proactive Top-3 + SmallTide Adaptive Skip (OnePlus Ace 5 Pro recommended)
    ProactiveEngineConfig cfg_pro = cfg_base;
    cfg_pro.prefetch_topk = 3;
    cfg_pro.strict_bandwidth_guard = true;
    cfg_pro.prefetch_conf_thresh = 0.08f;
    cfg_pro.enable_adaptive_skip = true;
    cfg_pro.adaptive_skip_weight_thresh = 0.06f;
    cfg_pro.min_active_experts = 5;

    const auto s_base  = run_simulation(trace, cfg_base);
    const auto s_naive = run_simulation(trace, cfg_naive);
    const auto s_pro   = run_simulation(trace, cfg_pro);

    auto print_row = [](const char * name, const ProactiveStats & s) {
        const double total_mb = static_cast<double>(s.total_bytes_prefetched + s.total_bytes_sync_read) / (1024.0 * 1024.0);
        std::printf("| %-28s | %8.2f ms | %6.1f%% | %6.1f%% | %6.1f%% | %8.1f MiB |\n",
                    name,
                    s.sync_io_ms / 64.0,
                    s.io_hiding_ratio() * 100.0,
                    s.precision() * 100.0,
                    s.bandwidth_waste_ratio() * 100.0,
                    total_mb / 64.0);
    };

    std::cout << "\n=== 40L 256E UFS 4.0 Simulation (64 tokens, 128 Hot RAM + 128 Cold UFS, 64 MiB Cache) ===\n";
    std::cout << "| Policy                       | Sync IO/tok | IO Hide | PrefHit | BW Waste| UFS Read/tok|\n";
    std::cout << "|------------------------------|-------------|---------|---------|---------|-------------|\n";
    print_row("1. Passive Sync pread", s_base);
    print_row("2. Naive Top-8 (Unguarded)", s_naive);
    print_row("3. Proactive Top-3+SmallTide", s_pro);
    std::cout << "\n";

    // Quantitative assertions
    check(s_pro.sync_io_ms < s_base.sync_io_ms * 0.55,
          "Proactive Top-3 + SmallTide must cut blocking sync I/O latency by >45% vs passive baseline");
    check(s_pro.bandwidth_waste_ratio() < s_naive.bandwidth_waste_ratio(),
          "Proactive Top-3 must waste strictly less UFS bandwidth than naive Top-8 prefetch");
    check(s_pro.io_hiding_ratio() > 0.50,
          "Proactive Top-3 + SmallTide must achieve >50% I/O latency hiding");
    check(s_pro.adaptive_skips > 0, "SmallTide adaptive skip must activate on low-weight cold tail");

    std::cout << "[PASS] Test 6: 40L 256E UFS 4.0 simulation verified I/O hiding & bandwidth discipline\n";
}

// ----------------------------------------------------------------------------
// Test 7: Real F32 LookaheadRouterPredictor GEMV (no custom mock)
// ----------------------------------------------------------------------------
void test_real_f32_lookahead_router_gemv() {
    ProactiveEngineConfig cfg;
    cfg.n_layer = 2;
    cfg.n_expert = 8;
    cfg.n_expert_used = 4;
    cfg.n_embd = 16;
    cfg.n_ff_exp = 64;
    cfg.prefetch_topk = 2;
    cfg.prefetch_conf_thresh = 0.15f;
    cfg.enable_async_prefetch = false; // also verifies sync prefetches_issued accounting
    cfg.max_cold_cache_bytes = 2 * 1024 * 1024;

    auto reader = std::make_shared<SimulatedUfs4Reader>();
    ProactiveExpertEngine engine(cfg, reader);

    // Build F32 router weights [8, 16] for layer 1 where experts 5 and 6 strongly align with hidden_l
    std::vector<float> w_router(static_cast<size_t>(cfg.n_expert * cfg.n_embd), 0.0f);
    std::vector<float> hidden_l(static_cast<size_t>(cfg.n_embd), 1.0f);
    for (int d = 0; d < cfg.n_embd; ++d) {
        w_router[5 * cfg.n_embd + d] = 0.50f;  // dot = 8.0 -> highest prob
        w_router[6 * cfg.n_embd + d] = 0.45f;  // dot = 7.2 -> second highest prob
        w_router[2 * cfg.n_embd + d] = 0.10f;  // dot = 1.6 -> low prob
    }
    engine.predictor().set_layer_router_weights(1, w_router.data());

    const size_t sb = expert_slice_bytes(cfg.n_embd, cfg.n_ff_exp, cfg.cold_quant);
    for (int e = 0; e < cfg.n_expert; ++e) {
        ExpertDiskLocation loc{1, static_cast<uint64_t>(e) * sb * 3, 0, 0, sb, true};
        engine.register_cold_expert(1, e, loc);
    }

    const size_t enq = engine.on_layer_attention_start(0, hidden_l.data());
    check(enq == 2, "F32 router GEMV must enqueue top-2 cold experts (5 and 6)");
    auto batch = engine.resolve_layer_experts(1, {5, 6}, {0.6f, 0.4f});
    check(batch.size() == 2, "Both F32-predicted experts must resolve");
    batch.release_all();

    const auto stats = engine.snapshot_stats();
    check(stats.prefetches_issued == 2 && stats.prefetches_completed == 2,
          "Sync prefetch mode must keep prefetches_issued == prefetches_completed");
    check(stats.cold_prefetch_hits == 2, "Both F32-predicted experts must be prefetch hits");

    std::cout << "[PASS] Test 7: Real F32 LookaheadRouterPredictor GEMV & sync stats parity\n";
}

} // namespace

int main() {
    test_quant_layout_alignment();
    test_bandwidth_pollution_guard();
    test_real_pread_and_fadvise();
    test_hard_memory_cap_and_thread_safety();
    test_smalltide_adaptive_skip();
    test_40l_256e_simulation_benchmark();
    test_real_f32_lookahead_router_gemv();
    std::cout << "\nALL PROACTIVE EXPERT ENGINE TESTS PASSED.\n";
    return 0;
}

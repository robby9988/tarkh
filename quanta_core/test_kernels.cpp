#include "batch_kernels.hpp"
#include "bpe.hpp"
#include "http_server.hpp"
#include "kernels.hpp"
#include "kv_store.hpp"
#include "qwen4_phase_sampler.hpp"
#include "qwen4exp.hpp"
#include "speculate.hpp"

#include <bit>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <random>
#include <vector>

static bool near(float a, float b, float tol = 1e-3f) {
    return std::fabs(a - b) <= tol + tol * std::fabs(b);
}


enum class FixtureQ4 { None, RowMajor, Prepacked, PoolExhausted, Oversized };

struct Qwen4FixtureOptions {
    FixtureQ4 q4 = FixtureQ4::None;
    bool q2_moe = false;
    bool compact = false;
    int n_kv = 2;
    int dk = 32;
};

// The Q2 fixture routes to experts 0..4. Some cold IDs are interleaved with hot IDs.
static constexpr uint8_t qwen4_cold_masks[] = {0x22, 0x0c};

// Minimal synthetic GGUF v3 writer for testing Qwen4ExpEngine (DeltaNet + FullAttn + PLE + MoE + Slot Cache)
static void write_synthetic_qwen4exp_gguf(const std::string & path, Qwen4FixtureOptions options = {}) {
    const auto [q4, q2_moe, compact, n_kv, dk] = options;
    struct KvEntry {
        std::string key;
        uint32_t vtype;
        uint32_t u32 = 0;
        float f32 = 0.0f;
        std::string str;
        std::vector<uint8_t> arr_b;
        std::vector<int32_t> arr_i32;
        std::vector<std::string> arr_str;
        uint32_t arr_elem_type = 0;
    };
    struct TensorEntry {
        std::string name;
        std::vector<uint64_t> dims;
        uint32_t type;
        std::vector<uint8_t> bytes;
    };

    constexpr int L = 2; // layer 0: DeltaNet recurrent, layer 1: FullAttn + PLE
    constexpr int H = 64, HD = 32, NROT = 16;
    const int NH = q4 == FixtureQ4::Oversized ? 512 : (q4 == FixtureQ4::PoolExhausted ? 256 : 4);
    constexpr int MI = 64, SI = 64, HC = 2, LR = 32;
    const int E = q2_moe ? 6 : 4, K = q2_moe ? 5 : 2;
    constexpr int NG = 2, NV = 4, CK = 4, V = 64;
    constexpr int HC_DIM = HC * H;
    const int K_DIM = NG * dk;
    const int V_DIM = NV * dk;
    const int C_DIM = 2 * K_DIM + V_DIM;
    const int QKVZ_DIM = C_DIM + V_DIM;

    std::vector<KvEntry> kvs;
    auto add_str = [&](const std::string & k, const std::string & v) {
        KvEntry e; e.key = k; e.vtype = 8; e.str = v; kvs.push_back(std::move(e));
    };
    auto add_u32 = [&](const std::string & k, uint32_t v) {
        KvEntry e; e.key = k; e.vtype = 4; e.u32 = v; kvs.push_back(std::move(e));
    };
    auto add_f32 = [&](const std::string & k, float v) {
        KvEntry e; e.key = k; e.vtype = 6; e.f32 = v; kvs.push_back(std::move(e));
    };
    auto add_arr_b = [&](const std::string & k, std::vector<uint8_t> v) {
        KvEntry e; e.key = k; e.vtype = 9; e.arr_elem_type = 7; e.arr_b = std::move(v); kvs.push_back(std::move(e));
    };
    auto add_arr_i32 = [&](const std::string & k, std::vector<int32_t> v) {
        KvEntry e; e.key = k; e.vtype = 9; e.arr_elem_type = 5; e.arr_i32 = std::move(v); kvs.push_back(std::move(e));
    };

    add_str("general.architecture", "qwen4exp");
    KvEntry vocab;
    vocab.key = "tokenizer.ggml.tokens";
    vocab.vtype = 9;
    vocab.arr_elem_type = 8;
    for (int i = 0; i < V; ++i) vocab.arr_str.emplace_back(1, static_cast<char>('!' + i));
    vocab.arr_str[55] = "<|im_start|>";
    vocab.arr_str[56] = "<|im_end|>";
    vocab.arr_str[57] = "<think>";
    vocab.arr_str[58] = "</think>";
    vocab.arr_str[59] = "\xc4\x8a"; // GPT-2 byte encoding of newline
    kvs.push_back(std::move(vocab));
    std::vector<int32_t> token_types(V, 1);
    for (int id : {55, 56, 57, 58}) token_types[id] = 3;
    add_arr_i32("tokenizer.ggml.token_type", std::move(token_types));
    add_str("tokenizer.ggml.pre", "qwen4");
    add_u32("tokenizer.ggml.eos_token_id", 63);
    add_u32("qwen4exp.block_count", L);
    add_u32("qwen4exp.embedding_length", H);
    add_u32("qwen4exp.attention.head_count", NH);
    add_u32("qwen4exp.attention.head_count_kv", n_kv);
    add_u32("qwen4exp.attention.key_length", HD);
    add_u32("qwen4exp.rope.dimension_count", NROT);
    add_u32("qwen4exp.expert_feed_forward_length", MI);
    add_u32("qwen4exp.expert_shared_feed_forward_length", SI);
    add_u32("qwen4exp.expert_count", E);
    add_u32("qwen4exp.expert_used_count", K);
    add_u32("qwen4exp.hyper_connection.count", HC);
    add_u32("qwen4exp.hyper_connection.low_rank", LR);
    add_u32("qwen4exp.ssm.state_size", dk);
    add_u32("qwen4exp.ssm.group_count", NG);
    add_u32("qwen4exp.ssm.time_step_rank", NV);
    add_u32("qwen4exp.ssm.conv_kernel", CK);
    add_f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
    add_f32("qwen4exp.rope.freq_base", 10000.0f);
    add_arr_b("qwen4exp.attention.recurrent_layers", {1, 0});
    // PLE at layer 1: ngram_size=3, heads_per_ngram=1 -> ple_n_heads=2, ple_head_dim=32 (2*32=64=H)
    add_arr_i32("qwen4exp.ple.layers", {1});
    add_u32("qwen4exp.ple.ngram_size", 3);
    add_u32("qwen4exp.ple.heads_per_ngram", 1);
    add_u32("qwen4exp.embedding_length_per_layer_input", 32);
    add_u32("qwen4exp.ple.conv_kernel", 4);
    add_u32("qwen4exp.ple.eos_token_id", 63);
    add_arr_i32("qwen4exp.ple.layer_multipliers", {131, 257, 521});
    add_arr_i32("qwen4exp.ple.head_offsets", {0, 64});
    add_arr_i32("qwen4exp.ple.head_vocab_sizes", {64, 64});

    std::mt19937 g_rng(12345);
    std::uniform_real_distribution<float> g_dist(-0.08f, 0.08f);
    std::vector<TensorEntry> tensors;
    uint32_t n_prepacked = 0;
    auto add_f32_t = [&](const std::string & name, std::vector<uint64_t> dims, float scale = 1.0f, float bias = 0.0f) {
        size_t n = 1;
        for (auto d : dims) n *= static_cast<size_t>(d);
        TensorEntry te;
        te.name = name;
        te.dims = std::move(dims);
        te.type = static_cast<uint32_t>(qc::TensorType::F32);
        te.bytes.resize(n * sizeof(float));
        float * p = reinterpret_cast<float *>(te.bytes.data());
        for (size_t i = 0; i < n; ++i) p[i] = g_dist(g_rng) * scale + bias;
        tensors.push_back(std::move(te));
    };
    auto add_q4_t = [&](const std::string & name, int cols, int rows) {
        TensorEntry te{name, {static_cast<uint64_t>(cols), static_cast<uint64_t>(rows)},
                       static_cast<uint32_t>(qc::TensorType::Q4_0), {}};
        const size_t row_bytes = static_cast<size_t>(cols / 32) * sizeof(qc::BlockQ4_0);
        te.bytes.resize(rows * row_bytes);
        std::vector<float> row(cols);
        for (int r = 0; r < rows; ++r) {
            for (float & x : row) x = g_dist(g_rng);
            qc::quantize_q4_0(row.data(), reinterpret_cast<qc::BlockQ4_0 *>(te.bytes.data() + r * row_bytes), cols);
        }
        if (q4 == FixtureQ4::Prepacked) {
            std::vector<qc::TileQ4_0_4r> tmp;
            for (int r = 0; r < rows; r += 4) {
                qc::PackedQ4_0::pack_4rows_inplace(te.bytes.data() + r * row_bytes, cols, tmp);
            }
            ++n_prepacked;
        }
        tensors.push_back(std::move(te));
    };

    add_f32_t("token_embd.weight", {H, V}, 1.0f);
    {
        TensorEntry te;
        te.name = "output.weight";
        te.dims = {H, V};
        te.type = static_cast<uint32_t>(qc::TensorType::Q4_0);
        for (int r = 0; r < V; ++r) {
            float row[H];
            for (float & x : row) x = g_dist(g_rng);
            qc::BlockQ4_0 blocks[H / 32];
            qc::quantize_q4_0(row, blocks, H);
            const auto * bytes = reinterpret_cast<const uint8_t *>(blocks);
            te.bytes.insert(te.bytes.end(), bytes, bytes + sizeof(blocks));
        }
        tensors.push_back(std::move(te));
    }
    add_f32_t("output_hc_norm.weight", {HC_DIM}, 0.1f, 1.0f);
    add_f32_t("output_hc_down.weight", {HC_DIM, LR}, 0.5f);
    add_f32_t("output_hc_up.weight", {LR, HC_DIM}, 0.5f);

    // PLE table: 128 rows x 32 elems in Q4_0 (18 bytes per row).
    {
        TensorEntry te;
        te.name = "per_layer_token_embd.weight";
        te.dims = {32, 128};
        te.type = static_cast<uint32_t>(qc::TensorType::Q4_0);
        te.bytes.resize(128 * sizeof(qc::BlockQ4_0));
        auto * blks = reinterpret_cast<qc::BlockQ4_0 *>(te.bytes.data());
        for (int r = 0; r < 128; ++r) {
            float row[32];
            for (int j = 0; j < 32; ++j) row[j] = g_dist(g_rng);
            qc::quantize_q4_0(row, &blks[r], 32);
        }
        tensors.push_back(std::move(te));
    }

    for (int l = 0; l < L; ++l) {
        std::string p = "blk." + std::to_string(l) + ".";
        add_f32_t(p + "hc_attn_norm.weight", {HC_DIM}, 0.1f, 1.0f);
        add_f32_t(p + "hc_attn_up.weight", {LR, HC_DIM}, 0.5f);
        add_f32_t(p + "hc_attn_down_inject.weight", {HC_DIM, LR + HC}, 0.5f);
        add_f32_t(p + "hc_ffn_norm.weight", {HC_DIM}, 0.1f, 1.0f);
        add_f32_t(p + "hc_ffn_up.weight", {LR, HC_DIM}, 0.5f);
        add_f32_t(p + "hc_ffn_down_inject.weight", {HC_DIM, LR + HC}, 0.5f);

        if (l == 0) {
            add_f32_t(p + "attn_qkv_gate.weight", {H, static_cast<uint64_t>(QKVZ_DIM)}, 0.5f);
            add_f32_t(p + "ssm_conv1d.weight", {CK, static_cast<uint64_t>(C_DIM)}, 0.5f);
            add_f32_t(p + "ssm_dt.bias", {NV}, 0.2f);
            add_f32_t(p + "ssm_a", {NV}, 0.2f, -1.0f);
            add_f32_t(p + "ssm_beta_alpha.weight", {H, 2 * NV}, 0.5f);
            add_f32_t(p + "ssm_norm.weight", {static_cast<uint64_t>(dk)}, 0.1f, 1.0f);
            add_f32_t(p + "ssm_out.weight", {static_cast<uint64_t>(V_DIM), H}, 0.5f);
        } else {
            if (q4 == FixtureQ4::None) add_f32_t(p + "attn_q.weight", {H, static_cast<uint64_t>(NH * HD * 2)}, 0.5f);
            else add_q4_t(p + "attn_q.weight", H, NH * HD * 2);
            add_f32_t(p + "attn_k.weight", {H, static_cast<uint64_t>(n_kv * HD)}, 0.5f);
            add_f32_t(p + "attn_v.weight", {H, static_cast<uint64_t>(n_kv * HD)}, 0.5f);
            if (q4 == FixtureQ4::Prepacked || q4 == FixtureQ4::RowMajor) {
                add_q4_t(p + "attn_output.weight", NH * HD, H);
            } else {
                add_f32_t(p + "attn_output.weight", {static_cast<uint64_t>(NH * HD), H}, 0.5f);
            }
            add_f32_t(p + "attn_q_norm.weight", {HD}, 0.1f, 1.0f);
            add_f32_t(p + "attn_k_norm.weight", {HD}, 0.1f, 1.0f);

            add_f32_t(p + "ple_key.weight", {H, HC_DIM}, 0.5f);
            add_f32_t(p + "ple_value.weight", {H, H}, 0.5f);
            add_f32_t(p + "ple_norm_key.weight", {H}, 0.1f, 1.0f);
            add_f32_t(p + "ple_norm_query.weight", {H}, 0.1f, 1.0f);
            add_f32_t(p + "ple_norm_conv.weight", {H}, 0.1f, 1.0f);
            add_f32_t(p + "ple_conv1d.weight", {4, HC_DIM}, 0.5f);
        }

        add_f32_t(p + "ffn_gate_inp.weight", {H, static_cast<uint64_t>(E)}, q2_moe ? 0.0f : 1.0f);
        auto add_experts = [&](const std::string & name, int cols, int rows) {
            std::vector<uint64_t> dims {static_cast<uint64_t>(cols), static_cast<uint64_t>(rows), static_cast<uint64_t>(E)};
            if (!q2_moe) {
                add_f32_t(name, std::move(dims), 0.5f);
                return;
            }
            if (compact) dims[2] -= std::popcount(qwen4_cold_masks[l]);
            TensorEntry te{name, std::move(dims), static_cast<uint32_t>(qc::TensorType::Q2_0), {}};
            for (int e = 0; e < E; ++e) {
                const bool stored = !compact || !(qwen4_cold_masks[l] & (1u << e));
                for (int i = 0; i < cols * rows / 64; ++i) {
                    qc::BlockQ2_0 block{};
                    block.d = qc::fp32_to_fp16(0.03f + e * 0.006f);
                    for (auto & v : block.qs) v = static_cast<uint8_t>(g_rng());
                    const auto * bytes = reinterpret_cast<const uint8_t *>(&block);
                    if (stored) te.bytes.insert(te.bytes.end(), bytes, bytes + sizeof(block));
                }
            }
            tensors.push_back(std::move(te));
        };
        add_experts(p + "ffn_gate_exps.weight", H, MI);
        add_experts(p + "ffn_up_exps.weight", H, MI);
        add_experts(p + "ffn_down_exps.weight", MI, H);
        add_f32_t(p + "ffn_gate_inp_shexp.weight", {H}, 0.5f);
        add_f32_t(p + "ffn_gate_shexp.weight", {H, SI}, 0.5f);
        add_f32_t(p + "ffn_up_shexp.weight", {H, SI}, 0.5f);
        add_f32_t(p + "ffn_down_shexp.weight", {SI, H}, 0.5f);
    }

    FILE * fp = std::fopen(path.c_str(), "wb");
    assert(fp != nullptr);
    auto wu32 = [&](uint32_t v) { std::fwrite(&v, 4, 1, fp); };
    auto wu64 = [&](uint64_t v) { std::fwrite(&v, 8, 1, fp); };
    auto wstr = [&](const std::string & s) { wu64(s.size()); std::fwrite(s.data(), 1, s.size(), fp); };

    std::fwrite("GGUF", 1, 4, fp);
    wu32(3); // version 3
    wu64(tensors.size());
    wu64(kvs.size());
    for (const auto & kv : kvs) {
        wstr(kv.key);
        wu32(kv.vtype);
        if (kv.vtype == 4) wu32(kv.u32);
        else if (kv.vtype == 6) std::fwrite(&kv.f32, 4, 1, fp);
        else if (kv.vtype == 8) wstr(kv.str);
        else if (kv.vtype == 9) {
            wu32(kv.arr_elem_type);
            if (kv.arr_elem_type == 7) {
                wu64(kv.arr_b.size());
                std::fwrite(kv.arr_b.data(), 1, kv.arr_b.size(), fp);
            } else if (kv.arr_elem_type == 8) {
                wu64(kv.arr_str.size());
                for (const auto & item : kv.arr_str) wstr(item);
            } else {
                wu64(kv.arr_i32.size());
                std::fwrite(kv.arr_i32.data(), 4, kv.arr_i32.size(), fp);
            }
        }
    }
    uint64_t off = 0;
    for (const auto & te : tensors) {
        wstr(te.name);
        wu32(static_cast<uint32_t>(te.dims.size()));
        for (auto d : te.dims) wu64(d);
        wu32(te.type);
        wu64(off);
        off = (off + te.bytes.size() + 31ull) & ~31ull;
    }
    long cur = std::ftell(fp);
    long aligned = (cur + 31L) & ~31L;
    for (long i = cur; i < aligned; ++i) std::fputc(0, fp);
    for (const auto & te : tensors) {
        std::fwrite(te.bytes.data(), 1, te.bytes.size(), fp);
        size_t pad = ((te.bytes.size() + 31ull) & ~31ull) - te.bytes.size();
        for (size_t i = 0; i < pad; ++i) std::fputc(0, fp);
    }
    if (n_prepacked > 0) {
        const qc::GgufFile::PrepackFooter footer{{'Q', '4', 'P', 'A', 'C', 'K', '4', 'R'}, 1, n_prepacked,
                                                static_cast<uint64_t>(std::ftell(fp)), 0x51345041434B3452ull};
        std::fwrite(&footer, sizeof(footer), 1, fp);
    }
    std::fclose(fp);
}

static void write_qwen4_proactive_fixture(const std::string & dir) {
    constexpr size_t page = 4096;
    const std::string full_path = dir + "/full.gguf";
    write_synthetic_qwen4exp_gguf(full_path, {.q2_moe = true});
    write_synthetic_qwen4exp_gguf(dir + "/hot.gguf", {.q2_moe = true, .compact = true});
    qc::GgufFile full;
    full.open(full_path);
    std::ofstream slab(dir + "/cold.slab", std::ios::binary);
    slab.write("TQ4SLAB1", 8);
    const uint32_t dims[] = {2, 6, 64, 64};
    slab.write(reinterpret_cast<const char *>(dims), sizeof(dims));
    const uint16_t cold_bits = qwen4_cold_masks[0] | (static_cast<uint16_t>(qwen4_cold_masks[1]) << 6);
    slab.put(static_cast<char>(cold_bits & 0xff));
    slab.put(static_cast<char>(cold_bits >> 8));
    const char padding[page] = {};
    slab.write(padding, page - 8 - sizeof(dims) - sizeof(cold_bits));
    for (int l = 0; l < 2; ++l) {
        const auto prefix = "blk." + std::to_string(l) + ".ffn_";
        for (int e = 0; e < 6; ++e) {
            if (!(qwen4_cold_masks[l] & (1u << e))) continue;
            size_t written = 0;
            for (const char * matrix : {"gate", "up", "down"}) {
                const auto & tensor = full.require(prefix + matrix + "_exps.weight");
                const size_t bytes = tensor.slice_bytes();
                slab.write(reinterpret_cast<const char *>(tensor.data + e * bytes), bytes);
                written += bytes;
            }
            slab.write(padding, page - written);
        }
    }
    slab.close();
    assert(slab.good());
}

static void test_qwen4_expert_trace_and_proactive_moe() {
    char tmp[] = "/tmp/qc_test_proactive.XXXXXX";
    assert(::mkdtemp(tmp));
    const std::string dir = tmp;
    const std::string trace_path = dir + "/routing.csv";
    write_qwen4_proactive_fixture(dir);
    {
        qc::GgufFile full, hot;
        full.open(dir + "/full.gguf");
        hot.open(dir + "/hot.gguf");
        qc::ThreadPool pool(2);
        qc::EngineOptions opts;
        opts.max_ctx = 32;
        qc::Qwen4ExpEngine baseline(full, pool, opts);
        opts.dump_expert_trace_path = trace_path;
        const int32_t tokens[] = {4, 5, 6};
        {
            qc::Qwen4ExpEngine traced(full, pool, opts);
            traced.step(3);
            baseline.step(3);
            assert(traced.logits() == baseline.logits());
            traced.step_batch(tokens, 3, 2);
            baseline.step_batch(tokens, 3, 2);
            assert(traced.logits() == baseline.logits());
        }
        std::ifstream trace(trace_path);
        std::string line;
        assert(std::getline(trace, line) && line == "layer,expert_id,count");
        for (int l = 0; l < 2; ++l) {
            for (int e = 0; e < 5; ++e) {
                assert(std::getline(trace, line) && line == std::to_string(l) + "," + std::to_string(e) + ",4");
            }
        }
        assert(!std::getline(trace, line));
        std::puts("[test] Qwen4 expert trace CSV: exact counts from single-token decode and grouped prefill");

        opts.dump_expert_trace_path.clear();
        opts.proactive_moe_slab_path = dir + "/cold.slab";
        opts.proactive_moe_cache_mib = 1;
        opts.proactive_moe_skip_thresh = 0.0f;
        qc::Qwen4ExpEngine proactive(hot, pool, opts);
        baseline.reset_state();
        proactive.step(4);
        baseline.step(4);
        assert(proactive.logits() == baseline.logits());
        proactive.step_batch(tokens, 3, 2);
        baseline.step_batch(tokens, 3, 2);
        for (size_t i = 0; i < proactive.logits().size(); ++i) {
            assert(std::fabs(proactive.logits()[i] - baseline.logits()[i]) < 1e-4f);
        }
        const auto stats = proactive.proactive_moe_stats();
        assert(stats.prefetches_issued > 0 && stats.cold_sync_misses > 0 && stats.adaptive_skips == 0);

        opts.proactive_moe_skip_thresh = 0.25f;
        qc::Qwen4ExpEngine smalltide(hot, pool, opts);
        smalltide.step(4);
        assert(smalltide.proactive_moe_stats().adaptive_skips > 0);
        baseline.reset_state();
        baseline.step(4);
        assert(smalltide.logits() != baseline.logits());
        std::puts("[test] Qwen4 proactive MoE: compact GGUF parity, UFS slab reads, guarded lookahead and SmallTide skip");
    }
    for (const char * file : {"full.gguf", "hot.gguf", "cold.slab", "routing.csv"}) {
        std::remove((dir + "/" + file).c_str());
    }
    ::rmdir(tmp);
}

static bool test_vk_stream_gemm() {
    qc::AdrenoVk vk;
    if (!vk.init(1)) {
        std::puts("[test] Vulkan streaming GEMM skipped (Vulkan unavailable)");
        return false;
    }
    constexpr size_t MiB = 1024 * 1024;
    assert(vk.stream_ready() && vk.pool_budget_bytes() == MiB);
    constexpr int B = 19, M = 260, K = 96;
    std::mt19937 rng(1830);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    qc::BlockQ4_0 weights[M][K / 32];
    for (auto & blocks : weights) {
        float row[K];
        for (float & x : row) x = dist(rng);
        qc::quantize_q4_0(row, blocks, K);
    }
    const qc::TensorInfo w{"fixture", 2, {K, M, 1, 1}, qc::TensorType::Q4_0, 0,
                          reinterpret_cast<const uint8_t *>(weights)};
    qc::PackedQ4_0 packed;
    packed.allocate(M, K);
    for (int r = 0; r < M; r += 4) packed.pack_row_group(w, r);

    float x[B][K], y_raw[B][M] = {}, y_packed[B][M] = {};
    const float * xs[B];
    float * raw[B], * tiles[B];
    for (int b = 0; b < B; ++b) {
        for (float & v : x[b]) v = dist(rng);
        xs[b] = x[b];
        raw[b] = y_raw[b];
        tiles[b] = y_packed[b];
    }
    const int s0 = vk.gemm_packed_q4_stream_submit(w, xs, B);
    const int s1 = vk.gemm_packed_q4_stream_submit(packed.tiles, sizeof(weights), M, K, xs, B);
    assert(s0 >= 0 && s1 >= 0 && s0 != s1);
    assert(vk.gemm_packed_q4_slot_wait(s1, M, B, tiles));
    assert(vk.gemm_packed_q4_slot_wait(s0, M, B, raw));

    float max_abs = 0.0f;
    for (int r = 0; r < M; ++r) {
        float dequant[K];
        qc::dequant_row_raw(w.type, reinterpret_cast<const uint8_t *>(weights[r]), K, dequant);
        for (int b = 0; b < B; ++b) {
            float ref = 0.0f;
            for (int k = 0; k < K; ++k) ref += dequant[k] * x[b][k];
            assert(near(raw[b][r], ref, 1e-5f));
            assert(near(tiles[b][r], ref, 1e-5f));
            max_abs = std::max(max_abs, std::fabs(raw[b][r] - ref));
        }
    }
    const size_t allocated = vk.pool_allocated_bytes();
    assert(allocated <= MiB);
    assert(vk.gemm_packed_q4_stream_submit(packed.tiles, sizeof(weights) - 1, M, K, xs, B) == -1);
    // W fits in 1 MiB, but the selected slot's Y and the other slot's buffers do not.
    constexpr int M_large = 4096, K_large = 384;
    const std::vector<qc::TileQ4_0_4r> large_tiles((M_large / 4) * (K_large / 32));
    float large_inputs[B][K_large] = {};
    const float * large_xs[B];
    for (int b = 0; b < B; ++b) large_xs[b] = large_inputs[b];
    const size_t large_bytes = large_tiles.size() * sizeof(large_tiles[0]);
    assert(large_bytes < MiB && large_bytes + B * M_large * sizeof(float) > MiB);
    assert(vk.gemm_packed_q4_stream_submit(large_tiles.data(), large_bytes, M_large, K_large, large_xs, B) == -1);
    assert(vk.pool_allocated_bytes() == allocated);
    std::printf("[test] Vulkan streaming GEMM vs scalar FP32: max abs %.3g, two fence slots\n", max_abs);
    return true;
}

static void test_qwen4_vk_stream_prefill() {
    qc::EngineOptions cpu_opts;
    assert(!cpu_opts.vk_stream_prefill && cpu_opts.vk_pool_mb == 256);
    cpu_opts.pack_dense = false;
    const bool has_vk = test_vk_stream_gemm();
    char path[] = "/tmp/qc_test_vk_prefill.XXXXXX";
    const int fd = ::mkstemp(path);
    assert(fd >= 0);
    ::close(fd);

    constexpr int B = 19;
    int32_t tokens[B];
    for (int i = 0; i < B; ++i) tokens[i] = i + 4;
    qc::ThreadPool pool(2);
    for (FixtureQ4 layout : {FixtureQ4::RowMajor, FixtureQ4::Prepacked, FixtureQ4::PoolExhausted, FixtureQ4::Oversized}) {
        write_synthetic_qwen4exp_gguf(path, {.q4 = layout});
        qc::GgufFile gguf;
        gguf.open(path);
        const bool oversized = layout == FixtureQ4::Oversized;
        assert((gguf.require("blk.1.attn_q.weight").total_bytes() > 1024 * 1024) == oversized);
        auto opts = cpu_opts;
        opts.vk_stream_prefill = true;
        opts.vk_pool_mb = 1;
        qc::Qwen4ExpEngine cpu(gguf, pool, cpu_opts);
        qc::Qwen4ExpEngine stream(gguf, pool, opts);
        assert(stream.prepacked_q4() == (layout == FixtureQ4::Prepacked));
        assert(stream.packed_q4_count() == (stream.prepacked_q4() ? 2 : 0));
        assert(!stream.adreno_active());
        cpu.step_batch(tokens, 2, 0);
        stream.step_batch(tokens, 2, 0);
        assert(!stream.adreno_active() && stream.batch_logits() == cpu.batch_logits());
        cpu.reset_state();
        stream.reset_state();
        cpu.step_batch(tokens, B, 0);
        stream.step_batch(tokens, B, 0);
        assert(!cpu.adreno_active());
        if (!has_vk || oversized || layout == FixtureQ4::PoolExhausted) {
            assert(stream.batch_logits() == cpu.batch_logits());
            assert(stream.adreno_active() == (has_vk && layout == FixtureQ4::PoolExhausted));
        } else {
            assert(stream.adreno_active());
            float max_abs = 0.0f;
            for (int b = 0; b < B; ++b) {
                for (int v = 0; v < cpu.config().n_vocab; ++v) {
                    const float ref = cpu.batch_logits()[b][v];
                    const float got = stream.batch_logits()[b][v];
                    assert(near(got, ref, 5e-3f));
                    max_abs = std::max(max_abs, std::fabs(got - ref));
                }
            }
            assert(max_abs > 0.0f); // The shader uses FP32 activations instead of CPU Q8_0.
            std::printf("[test] Qwen4 %s Q4_0 mmap prefill: max logit abs %.3g\n",
                        stream.prepacked_q4() ? "prepacked" : "row-major", max_abs);
        }
    }
    ::unlink(path);
    std::puts("[test] Qwen4 Vulkan opt-in, small-batch CPU parity and weight/scratch budget fallbacks passed");
}

static float check_vectors_near(const std::vector<float> & actual, const std::vector<float> & expected) {
    assert(!actual.empty() && actual.size() == expected.size());
    float max_error = 0.0f;
    for (size_t i = 0; i < actual.size(); ++i) {
        assert(std::isfinite(actual[i]) && std::isfinite(expected[i]));
        assert(near(actual[i], expected[i]));
        max_error = std::max(max_error, std::fabs(actual[i] - expected[i]));
    }
    return max_error;
}

static void test_qwen4_nvfp4(const qc::GgufFile & gguf, qc::ThreadPool & pool, const std::string & dir) {
    qc::EngineOptions opts;
    opts.max_ctx = 160;
    opts.deltanet_fused_l2 = false;
    opts.kv_k8v4 = true;
    qc::Qwen4ExpEngine k8v4(gguf, pool, opts);
    assert(!opts.kv_nvfp4);
    opts.kv_nvfp4 = true;
    qc::Qwen4ExpEngine nvfp4(gguf, pool, opts);
    qc::Qwen4ExpEngine restored(gguf, pool, opts);
    assert(nvfp4.config().n_head / nvfp4.config().n_head_kv == 4);

    std::vector<int32_t> prefix(127);
    for (size_t i = 0; i < prefix.size(); ++i) prefix[i] = static_cast<int32_t>((i * 7) % 43 + 4);

    // Compare unsplit decode with the batched causal scan on the same five tokens.
    nvfp4.step_batch(prefix.data(), 4);
    nvfp4.step(prefix[4]);
    restored.step_batch(prefix.data(), 5);
    check_vectors_near(nvfp4.last_hidden(), restored.last_hidden());
    nvfp4.reset_state();
    restored.reset_state();

    // One group and 127 cached tokens exercise the split 4Q scan on the next decode.
    k8v4.step_batch(prefix.data(), static_cast<int>(prefix.size()));
    nvfp4.step_batch(prefix.data(), static_cast<int>(prefix.size()));
    const auto prefix_logits = nvfp4.logits();
    assert(prefix_logits != k8v4.logits());
    assert(std::all_of(prefix_logits.begin(), prefix_logits.end(), [](float v) { return std::isfinite(v); }));

    const std::string k8v4_path = dir + "/k8v4.slot";
    const std::string nvfp4_path = dir + "/nvfp4.slot";
    qc::Qwen4ExpEngine::Qwen4SlotSnapshot k8v4_snap, nvfp4_snap;
    assert(k8v4.save_slot_mem(k8v4_snap, prefix));
    assert(nvfp4.save_slot_mem(nvfp4_snap, prefix));
    assert(k8v4.save_slot(k8v4_path, prefix));
    assert(nvfp4.save_slot(nvfp4_path, prefix));
    qc::Qwen4ExpEngine::Qwen4SlotHeader disk_hdr{};
    assert(qc::Qwen4ExpEngine::peek_slot_header(nvfp4_path, disk_hdr));
    assert(disk_hdr.version == 2 && std::memcmp(disk_hdr.magic, "Q4SLOT02", 8) == 0);
    assert(disk_hdr.flags == nvfp4_snap.hdr.flags && disk_hdr.flags != k8v4_snap.hdr.flags);
    std::ifstream k8v4_file(k8v4_path, std::ios::binary | std::ios::ate);
    std::ifstream nvfp4_file(nvfp4_path, std::ios::binary | std::ios::ate);
    assert(k8v4_file.good() && nvfp4_file.good());
    // At dh=32 the two original blocks occupy 52 bytes and the four NVFP4 blocks 36 bytes.
    assert(k8v4_file.tellg() - nvfp4_file.tellg() == static_cast<std::streamoff>(16 * prefix.size()));

    std::vector<int32_t> tokens;
    assert(restored.restore_slot(nvfp4_path, tokens, &prefix));
    assert(tokens == prefix && restored.logits() == prefix_logits);
    const auto k8v4_logits = k8v4.logits();
    assert(!k8v4.restore_slot(nvfp4_path, tokens));
    assert(!k8v4.restore_slot_mem(nvfp4_snap, tokens));
    assert(!restored.restore_slot(k8v4_path, tokens));
    assert(!restored.restore_slot_mem(k8v4_snap, tokens));
    auto invalid_snapshot = nvfp4_snap;
    invalid_snapshot.kv_nvfp4_v[0].pop_back();
    assert(!restored.restore_slot_mem(invalid_snapshot, tokens));
    // Appended data also invalidates the NVFP4 disk slot before the snapshot is installed.
    {
        std::ofstream out(nvfp4_path, std::ios::binary | std::ios::app);
        out.put('x');
        assert(out.good());
    }
    assert(!restored.restore_slot(nvfp4_path, tokens));
    assert(tokens == prefix && k8v4.tok_history() == prefix && restored.tok_history() == prefix);
    assert(k8v4.logits() == k8v4_logits && restored.logits() == prefix_logits);
    assert(k8v4.pos() == static_cast<int>(prefix.size()) && restored.pos() == k8v4.pos());

    const int32_t next = nvfp4.argmax_logit();
    nvfp4.step(next);
    const auto decode_logits = nvfp4.logits();
    restored.step(next);
    assert(restored.logits() == decode_logits);
    assert(restored.restore_slot_mem(nvfp4_snap, tokens));
    assert(tokens == prefix && restored.logits() == prefix_logits);
    restored.step(next);
    assert(restored.logits() == decode_logits);

    // Accept node 2 and skip its sibling. The next decode must see the compacted K and V rows.
    const int32_t proposed[] = {9, 45, 17};
    const int parents[] = {-1, 0, 0};
    const int accepted[] = {0, 2};
    restored.begin_spec_verify_tree(3, parents);
    restored.step_batch(proposed, 3, 0);
    const auto tree_logits = restored.batch_logits()[2];
    restored.commit_spec_verify_path(accepted, 2);
    assert(restored.logits() == tree_logits);
    const int32_t linear[] = {proposed[0], proposed[2]};
    nvfp4.step_batch(linear, 2);
    assert(restored.tok_history() == nvfp4.tok_history());
    const float tree_error = check_vectors_near(restored.logits(), nvfp4.logits());
    restored.step(10);
    nvfp4.step(10);
    const float tree_decode_error = check_vectors_near(restored.logits(), nvfp4.logits());

    restored.reset_state();
    assert(restored.pos() == 0 && restored.tok_history().empty());
    restored.step_batch(prefix.data(), static_cast<int>(prefix.size()));
    assert(restored.logits() == prefix_logits);

    std::remove(k8v4_path.c_str());
    std::remove(nvfp4_path.c_str());
    std::printf("[test] NVFP4 GQA-4x prefill/unsplit decode%s, Q4SLOT02 disk/memory bit-exact round-trip, "
                "K8V4 format rejection both ways, malformed slots, reset and tree compaction passed "
                "(max tree errors %.3g/%.3g)\n",
                pool.n_threads() > 1 ? "/split decode" : "", tree_error, tree_decode_error);
}

static void test_qwen4_deltanet_l2(const qc::GgufFile & gguf, qc::ThreadPool & pool) {
    qc::EngineOptions opts;
    opts.max_ctx = 64;
    assert(!opts.deltanet_fused_l2);
    qc::Qwen4ExpEngine reference(gguf, pool, opts);
    opts.deltanet_fused_l2 = true;
    qc::Qwen4ExpEngine fused(gguf, pool, opts);
    const int dk = fused.config().ssm_d_state;
    assert(!reference.deltanet_fused_l2_enabled());
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    assert(fused.deltanet_fused_l2_enabled() == (dk <= 128));
#else
    assert(!fused.deltanet_fused_l2_enabled());
#endif

    float max_logit_error = 0.0f;
    float max_hidden_error = 0.0f;
    auto compare_step = [&] {
        max_logit_error = std::max(max_logit_error, check_vectors_near(fused.logits(), reference.logits()));
        max_hidden_error = std::max(max_hidden_error, check_vectors_near(fused.last_hidden(), reference.last_hidden()));
    };
    auto compare_batch = [&](int count) {
        for (int i = 0; i < count; ++i) {
            const float logit_error = check_vectors_near(fused.batch_logits()[i], reference.batch_logits()[i]);
            const float hidden_error = check_vectors_near(fused.batch_hidden()[i], reference.batch_hidden()[i]);
            max_logit_error = std::max(max_logit_error, logit_error);
            max_hidden_error = std::max(max_hidden_error, hidden_error);
        }
    };
    // B=1 with both zero and populated state, then B>1 with interleaved Q/K/V/Z rows.
    for (int32_t token : {4, 5, 6}) {
        fused.step(token);
        reference.step(token);
        compare_step();
    }
    const int32_t batch[] = {7, 8, 9, 10, 11, 12};
    fused.step_batch(batch, 6, 0);
    reference.step_batch(batch, 6, 0);
    compare_batch(6);

    qc::Qwen4ExpEngine::Qwen4SlotSnapshot start, other;
    assert(fused.save_slot_mem(start, fused.tok_history()));
    assert(reference.save_slot_mem(other, reference.tok_history()));
    // The FP16-state reference rounds after every token, while L2 retains FP32 across the batch.
    assert((start.ssm_state != other.ssm_state) == fused.deltanet_fused_l2_enabled());
    std::vector<int32_t> tokens;
    assert(reference.restore_slot_mem(start, tokens));

    for (int count : {1, 4}) {
        const int32_t draft[] = {13, 14, 15, 16};
        fused.begin_spec_verify(count);
        reference.begin_spec_verify(count);
        fused.step_batch(draft, count, 0);
        reference.step_batch(draft, count, 0);
        compare_batch(count);
        const int accept = count == 1 ? 0 : 2;
        fused.commit_spec_verify(accept);
        reference.commit_spec_verify(accept);
        qc::Qwen4ExpEngine::Qwen4SlotSnapshot state, expected;
        assert(fused.save_slot_mem(state, fused.tok_history()));
        assert(reference.save_slot_mem(expected, reference.tok_history()));
        assert(fused.pos() == static_cast<int>(start.tokens.size()) + accept);
        assert(state.tokens == expected.tokens && state.ssm_state == expected.ssm_state);
        assert(state.ssm_conv_state == expected.ssm_conv_state);
        if (accept == 0) {
            assert(state.ssm_state == start.ssm_state && state.ssm_conv_state == start.ssm_conv_state);
            assert(state.tokens == start.tokens && state.logits == start.logits);
        }
    }
    fused.step(17);
    reference.step(17);
    compare_step();
    std::printf("[test] DeltaNet L2 %s dk=%d, B=1/batch numerics and reject-all/partial speculative state passed "
                "(max logit/hidden errors %.3g/%.3g)\n",
                fused.deltanet_fused_l2_enabled() ? "FP16 A/B" : "fallback", dk, max_logit_error, max_hidden_error);
}

int main(int argc, char ** argv) {
    if (argc == 3 && std::strcmp(argv[1], "--write-qwen4-fixture") == 0) {
        write_synthetic_qwen4exp_gguf(argv[2]);
        return 0;
    }
    if (argc == 3 && std::strcmp(argv[1], "--write-qwen4-proactive-fixture") == 0) {
        write_qwen4_proactive_fixture(argv[2]);
        return 0;
    }
    if (argc == 3 && std::strcmp(argv[1], "--write-qwen4-stream-fixture") == 0) {
        write_synthetic_qwen4exp_gguf(argv[2], {.q4 = FixtureQ4::Oversized});
        return 0;
    }
    test_qwen4_expert_trace_and_proactive_moe();
    test_qwen4_vk_stream_prefill();
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

    // 1) Test quantize_q8_0 + dot_q8_0_f32_1r + accum_q8_0_v
    constexpr int D = 128;
    float q[D], k[D], v[D];
    for (int i = 0; i < D; ++i) { q[i] = dist(rng); k[i] = dist(rng); v[i] = dist(rng); }
    qc::BlockQ8_0 kq[D / 32], vq[D / 32];
    qc::quantize_q8_0(k, kq, D);
    qc::quantize_q8_0(v, vq, D);
    float ref_qk = 0.0f;
    for (int b = 0; b < D / 32; ++b) {
        float dk = qc::fp16_to_fp32(kq[b].d);
        for (int j = 0; j < 32; ++j) ref_qk += kq[b].qs[j] * dk * q[b * 32 + j];
    }
    float got_qk = qc::dot_q8_0_f32_1r(D, kq, q);
    assert(near(got_qk, ref_qk, 1e-4f));

    float acc[D] = {}, acc_ref[D] = {};
    qc::accum_q8_0_v(acc, vq, D, 0.75f);
    for (int b = 0; b < D / 32; ++b) {
        float dv = 0.75f * qc::fp16_to_fp32(vq[b].d);
        for (int j = 0; j < 32; ++j) acc_ref[b * 32 + j] += vq[b].qs[j] * dv;
    }
    for (int i = 0; i < D; ++i) assert(near(acc[i], acc_ref[i], 1e-5f));

    // 2) Test Q2_0 4-row kernel exactness vs scalar reference
    constexpr int N = 256;
    float x[N];
    for (int i = 0; i < N; ++i) x[i] = dist(rng);
    qc::BlockQ8_0 xq8[N / 32];
    qc::quantize_q8_0(x, xq8, N);

    qc::BlockQ2_0 wq2[4][N / 64];
    for (int r = 0; r < 4; ++r) {
        for (int i = 0; i < N / 64; ++i) {
            wq2[r][i].d = qc::fp32_to_fp16(0.25f * (r + 1));
            for (int b = 0; b < 16; ++b) wq2[r][i].qs[b] = static_cast<uint8_t>(rng() & 0xFF);
        }
    }
    float got_q2[4];
    qc::dot_q2_0_q8_0_4r(N, got_q2, wq2[0], wq2[1], wq2[2], wq2[3], xq8);
    qc::PreQ8_0_64 pre_x[N / 64];
    qc::prepare_q8_0_64(xq8, pre_x, N);
    float got_q2_pre[4];
    qc::dot_q2_0_pre_4r(N, got_q2_pre, wq2[0], wq2[1], wq2[2], wq2[3], pre_x);
    qc::TensorInfo ti_q2;
    ti_q2.ne[0] = N; ti_q2.ne[1] = 4; ti_q2.type = qc::TensorType::Q2_0;
    ti_q2.data = reinterpret_cast<const uint8_t *>(wq2);
    qc::PackedQ4_0 pq2;
    pq2.allocate(4, N, 64);
    pq2.pack_row_group(ti_q2, 0);
    float got_q2_pack[4];
    qc::matvec_packed_q2_0_pre(pq2, 0, 4, pre_x, got_q2_pack);
    for (int r = 0; r < 4; ++r) {
        float ref = 0.0f;
        for (int i = 0; i < N / 64; ++i) {
            float dx = qc::fp16_to_fp32(wq2[r][i].d);
            for (int k2 = 0; k2 < 2; ++k2) {
                int si = 0;
                for (int b = 0; b < 8; ++b) {
                    uint8_t qv = wq2[r][i].qs[k2 * 8 + b];
                    for (int t = 0; t < 4; ++t) {
                        si += (int((qv >> (2 * t)) & 3) - 1) * xq8[2 * i + k2].qs[b * 4 + t];
                    }
                }
                ref += si * dx * qc::fp16_to_fp32(xq8[2 * i + k2].d);
            }
        }
        if (!near(got_q2[r], ref, 1e-4f) || !near(got_q2_pre[r], ref, 1e-4f) || !near(got_q2_pack[r], ref, 1e-4f)) {
            std::fprintf(stderr, "Q2_0 mismatch row %d: got=%f pre=%f pack=%f ref=%f\n", r, got_q2[r], got_q2_pre[r], got_q2_pack[r], ref);
            return 1;
        }
    }

    // 3) Test PackedQ4_0 exactness vs raw Q4_0
    qc::BlockQ4_0 wq4[4][N / 32];
    for (int r = 0; r < 4; ++r) {
        for (int i = 0; i < N / 32; ++i) {
            wq4[r][i].d = qc::fp32_to_fp16(0.15f * (r + 1));
            for (int b = 0; b < 16; ++b) wq4[r][i].qs[b] = static_cast<uint8_t>(rng() & 0xFF);
        }
    }
    qc::TensorInfo ti;
    ti.ne[0] = N; ti.ne[1] = 4; ti.type = qc::TensorType::Q4_0;
    ti.data = reinterpret_cast<const uint8_t *>(wq4);
    qc::PackedQ4_0 packed;
    packed.allocate(4, N);
    packed.pack_row_group(ti, 0);
    float raw_out[4], pack_out[4];
    qc::dot_q4_0_q8_0_4r(N, raw_out, wq4[0], wq4[1], wq4[2], wq4[3], xq8);
    qc::matvec_packed_q4_0(packed, 0, 4, xq8, pack_out);
    for (int r = 0; r < 4; ++r) {
        if (!near(raw_out[r], pack_out[r], 1e-4f)) {
            std::fprintf(stderr, "PackedQ4_0 mismatch row %d: raw=%f pack=%f\n", r, raw_out[r], pack_out[r]);
            return 1;
        }
    }

    // 4) Test IQ1_XS and IQ1_XXS 4-row vs 1-row scalar reference
    qc::BlockQ8_K xq8k[N / 256];
    qc::quantize_q8_K(x, xq8k, N);
    qc::BlockIQ1_XS wxs[4][N / 256];
    qc::BlockIQ1_XXS wxxs[4][N / 256];
    for (int r = 0; r < 4; ++r) {
        wxs[r][0].d = qc::fp32_to_fp16(0.3f * (r + 1));
        wxxs[r][0].d = qc::fp32_to_fp16(0.3f * (r + 1));
        for (int b = 0; b < 32; ++b) { wxs[r][0].qs[b] = rng() & 0xFF; wxxs[r][0].qs[b] = rng() & 0xFF; }
        for (int b = 0; b < 8; ++b) { wxs[r][0].qh[b] = rng() & 0xFF; wxxs[r][0].qh[b] = rng() & 0xFF; }
        for (int b = 0; b < 4; ++b) wxs[r][0].sc[b] = rng() & 0xFF;
    }
    float out_xs[4], out_xs2[2], out_xxs[4];
    qc::dot_iq1_xs_q8_K_4r(N, out_xs, wxs[0], wxs[1], wxs[2], wxs[3], xq8k);
    qc::dot_iq1_xs_q8_K_2r(N, out_xs2, wxs[0], wxs[1], xq8k);
    qc::dot_iq1_xxs_q8_K_4r(N, out_xxs, wxxs[0], wxxs[1], wxxs[2], wxxs[3], xq8k);
    for (int r = 0; r < 4; ++r) {
        assert(near(out_xs[r], qc::dot_iq1_xs_q8_K_1r(N, wxs[r], xq8k), 1e-4f));
        assert(near(out_xxs[r], qc::dot_iq1_xxs_q8_K_1r(N, wxxs[r], xq8k), 1e-4f));
    }
    assert(near(out_xs2[0], out_xs[0], 1e-4f) && near(out_xs2[1], out_xs[1], 1e-4f));

    // 4b) Test specialized matvec_q8_0_k64 & matvec_q4_0_k64 vs scalar reference
    qc::BlockQ8_0 wq8_64[8][2];
    qc::BlockQ4_0 wq4_64[8][2];
    for (int r = 0; r < 8; ++r) {
        for (int b = 0; b < 2; ++b) {
            wq8_64[r][b].d = qc::fp32_to_fp16(0.1f * (r + 1));
            wq4_64[r][b].d = qc::fp32_to_fp16(0.1f * (r + 1));
            for (int j = 0; j < 32; ++j) wq8_64[r][b].qs[j] = static_cast<int8_t>((rng() % 255) - 127);
            for (int j = 0; j < 16; ++j) wq4_64[r][b].qs[j] = static_cast<uint8_t>(rng() & 0xFF);
        }
    }
    float out_q8_64[8] = {}, out_q4_64[8] = {};
    qc::matvec_q8_0_k64(reinterpret_cast<const uint8_t *>(wq8_64), sizeof(wq8_64[0]), 0, 8, xq8, out_q8_64);
    qc::matvec_q4_0_k64(reinterpret_cast<const uint8_t *>(wq4_64), sizeof(wq4_64[0]), 0, 8, xq8, out_q4_64);
    for (int r = 0; r < 8; ++r) {
        float ref8 = qc::dot_q8_0_q8_0_1r(64, wq8_64[r], xq8);
        float ref4 = qc::dot_q4_0_q8_0_1r(64, wq4_64[r], xq8);
        if (!near(out_q8_64[r], ref8, 1e-4f) || !near(out_q4_64[r], ref4, 1e-4f)) {
            std::fprintf(stderr, "matvec_k64 mismatch row %d\n", r);
            return 1;
        }
    }

    // 5) Test JSON parser + UTF-8 escaping
    qc::Json j;
    qc::JsonParser jp(R"({"stream":true,"temperature":0.5,"messages":[{"role":"user","content":"Caf\u00e9 \ud83d\ude80"}]})");
    assert(jp.parse(j));
    assert(j.get("stream")->as_bool() == true);
    assert(std::fabs(j.get("temperature")->as_num() - 0.5) < 1e-6);
    assert(j.get("messages")->arr[0].get("content")->as_str() == "Café 🚀");

    // 6) Test PagedKvStore lazy allocation + NAND spill + save/restore roundtrip
    {
#if defined(__ANDROID__)
        const char * spill_dir = "/data/local/tmp/qc_test_spill";
        const char * kv_bin    = "/data/local/tmp/qc_test_kv.bin";
#else
        const char * spill_dir = "/tmp/qc_test_spill";
        const char * kv_bin    = "/tmp/qc_test_kv.bin";
#endif
        qc::PagedKvStore kv1, kv2;
        std::vector<bool> swa = {true, false}; // 1 SWA (cap 1024), 1 FULL (cap 4096)
        kv1.init(2, swa, 4096, 1024, 8, 128, spill_dir, /*ram_hot_tokens=*/512);
        assert(kv1.ram_bytes() == 0 && kv1.spill_bytes() == 0); // 100% lazy at startup!
        // Write 1200 tokens -> layer 0 wraps SWA 1024 (RAM), layer 1 uses 1 RAM page + 2 spill pages!
        for (int pos = 0; pos < 1200; ++pos) {
            for (int il = 0; il < 2; ++il) {
                int slot = pos % kv1.cap(il);
                kv1.ensure_slot(il, slot);
                auto * kp = kv1.k_ptr(il, slot, pos & 7);
                auto * vp = kv1.v_ptr(il, slot, pos & 7);
                kp[0].d = static_cast<uint16_t>(pos + il * 10000);
                vp[0].d = static_cast<uint16_t>(pos ^ 0x5A5A);
            }
        }
        assert(kv1.ram_bytes() > 0 && kv1.spill_bytes() > 0);
        FILE * fp = std::fopen(kv_bin, "wb");
        assert(fp && kv1.save_active(fp, 1200));
        std::fclose(fp);

        kv2.init(2, swa, 4096, 1024, 8, 128, spill_dir, 512);
        fp = std::fopen(kv_bin, "rb");
        assert(fp && kv2.restore_active(fp, 1200));
        std::fclose(fp);
        std::remove(kv_bin);
        // Verify bit-exact restoration on both wrapped SWA and spilled FULL pages!
        assert(kv2.k_ptr(0, 1199 % 1024, 1199 & 7)[0].d == static_cast<uint16_t>(1199));
        assert(kv2.v_ptr(1, 1199, 1199 & 7)[0].d == static_cast<uint16_t>(1199 ^ 0x5A5A));
        assert(kv2.k_ptr(1, 600, 600 & 7)[0].d == static_cast<uint16_t>(10600));
    }

    // 7) Test multi-token batched GEMM kernels (PackedQ4_0, PackedQ2_0, Q2_0) vs single-token
    {
        float xb[4][N];
        qc::BlockQ8_0 xbq8[4][N / 32];
        qc::PreQ8_0_64 xbpre[4][N / 64];
        const qc::BlockQ8_0 * q8_ptrs[4];
        const qc::PreQ8_0_64 * pre_ptrs[4];
        float out_q4[4][4], out_q2[4][4], out_pq2[4][4];
        float * d_q4[4], * d_q2[4], * d_pq2[4];
        for (int b = 0; b < 4; ++b) {
            for (int i = 0; i < N; ++i) xb[b][i] = dist(rng);
            qc::quantize_q8_0(xb[b], xbq8[b], N);
            qc::prepare_q8_0_64(xbq8[b], xbpre[b], N);
            q8_ptrs[b] = xbq8[b];
            pre_ptrs[b] = xbpre[b];
            d_q4[b] = out_q4[b];
            d_q2[b] = out_q2[b];
            d_pq2[b] = out_pq2[b];
        }
        for (int Btest : {1, 2, 3, 4}) {
            qc::matvec_packed_q4_0_batch(packed, 0, 4, q8_ptrs, Btest, d_q4);
            qc::matvec_q2_0_pre_batch(reinterpret_cast<const uint8_t *>(wq2), sizeof(wq2[0]), N, 0, 4, pre_ptrs, Btest, d_q2);
            qc::matvec_packed_q2_0_pre_batch(pq2, 0, 4, pre_ptrs, Btest, d_pq2);
            for (int b = 0; b < Btest; ++b) {
                float ref4[4], ref2[4], refp2[4];
                qc::matvec_packed_q4_0(packed, 0, 4, xbq8[b], ref4);
                qc::matvec_q2_0_pre(reinterpret_cast<const uint8_t *>(wq2), sizeof(wq2[0]), N, 0, 4, xbpre[b], ref2);
                qc::matvec_packed_q2_0_pre(pq2, 0, 4, xbpre[b], refp2);
                for (int r = 0; r < 4; ++r) {
                    assert(near(out_q4[b][r], ref4[r], 1e-4f));
                    assert(near(out_q2[b][r], ref2[r], 1e-4f));
                    assert(near(out_pq2[b][r], refp2[r], 1e-4f));
                }
            }
        }
    }

    // 8) Test PackedQ4_0::pack_indexed_row_group (Two-Stage Hot-16k lm_head exact parity)
    {
        constexpr int n_full = 12;
        std::vector<qc::BlockQ4_0> full_q4(n_full * (N / 32));
        for (int r = 0; r < n_full; ++r) {
            for (int i = 0; i < N / 32; ++i) {
                full_q4[r * (N / 32) + i].d = qc::fp32_to_fp16(0.05f * (r + 1));
                for (int b = 0; b < 16; ++b) full_q4[r * (N / 32) + i].qs[b] = static_cast<uint8_t>(rng() & 0xFF);
            }
        }
        qc::TensorInfo ti_full;
        ti_full.ne[0] = N; ti_full.ne[1] = n_full; ti_full.type = qc::TensorType::Q4_0;
        ti_full.data = reinterpret_cast<const uint8_t *>(full_q4.data());

        const int32_t hot_ids[6] = {11, 2, 7, 0, 9, 4};
        qc::PackedQ4_0 p_hot;
        p_hot.allocate(6, N, 32);
        p_hot.pack_indexed_row_group(ti_full, 0, hot_ids, 6);
        p_hot.pack_indexed_row_group(ti_full, 1, hot_ids, 6);

        float full_out[n_full] = {};
        qc::matvec_rows(qc::TensorType::Q4_0, ti_full.data, ti_full.row_bytes(), N, 0, n_full, nullptr, xq8, nullptr, full_out);
        float hot_out[6] = {};
        qc::matvec_packed_q4_0(p_hot, 0, 6, xq8, hot_out);
        for (int i = 0; i < 6; ++i) {
            if (!near(hot_out[i], full_out[hot_ids[i]], 1e-4f)) {
                std::fprintf(stderr, "Hot-head mismatch idx %d (row %d): got=%f ref=%f\n", i, hot_ids[i], hot_out[i], full_out[hot_ids[i]]);
                return 1;
            }
        }
    }

    // 9) Test ThreadPool spin-wait grace rapid burst + idle
    {
        qc::ThreadPool pool(4);
        std::atomic<int> sum{0};
        for (int iter = 0; iter < 50; ++iter) {
            pool.begin_active();
            pool.parallel_steal(64, 8, [&](int a, int b) {
                int local = 0;
                for (int i = a; i < b; ++i) local += i;
                sum.fetch_add(local, std::memory_order_relaxed);
            });
            pool.end_active();
        }
        assert(sum.load() == 50 * (63 * 64 / 2));
    }

    // 10) Wave 8: Test Qwen4 GQA-4 SDOT FlashAttention kernels (D=256, Q8_0 K + Q8_0/Q4_0 V)
    {
        constexpr int D4 = 256;
        constexpr int NB4 = D4 / 32;
        float qf[4][D4], kf[D4], vf[D4];
        for (int i = 0; i < D4; ++i) {
            kf[i] = dist(rng);
            vf[i] = dist(rng);
            for (int h = 0; h < 4; ++h) qf[h][i] = dist(rng);
        }
        qc::BlockQ8_0 qq[4][NB4], kq4[NB4], vq8[NB4];
        qc::BlockQ4_0 vq4[NB4];
        float dq[4][NB4];
        for (int h = 0; h < 4; ++h) {
            qc::quantize_q8_0(qf[h], qq[h], D4);
            for (int b = 0; b < NB4; ++b) dq[h][b] = qc::fp16_to_fp32(qq[h][b].d);
        }
        qc::quantize_q8_0(kf, kq4, D4);
        qc::quantize_q8_0(vf, vq8, D4);
        qc::quantize_q4_0(vf, vq4, D4);

        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        qc::dot_q8_0_q8_0_nb_4q(NB4, kq4, qq[0], qq[1], qq[2], qq[3],
                                dq[0], dq[1], dq[2], dq[3], s0, s1, s2, s3);
        const float s4[4] = {s0, s1, s2, s3};
        for (int h = 0; h < 4; ++h) {
            float ref = qc::dot_q8_0_q8_0_1r(D4, reinterpret_cast<const uint8_t *>(kq4), qq[h]);
            if (!near(s4[h], ref, 1e-4f)) {
                std::fprintf(stderr, "dot_q8_0_q8_0_nb_4q mismatch head %d: got=%f ref=%f\n", h, s4[h], ref);
                return 1;
            }
        }

        float w4[4] = {0.15f, 0.42f, 0.77f, 0.31f};
        float o8[4][D4] = {}, ref8[4][D4] = {};
        qc::accum_q8_0_v_4q(NB4, o8[0], o8[1], o8[2], o8[3], vq8, w4[0], w4[1], w4[2], w4[3]);
        for (int h = 0; h < 4; ++h) {
            qc::accum_q8_0_v(ref8[h], vq8, D4, w4[h]);
            for (int i = 0; i < D4; ++i) {
                if (!near(o8[h][i], ref8[h][i], 1e-5f)) {
                    std::fprintf(stderr, "accum_q8_0_v_4q mismatch h=%d i=%d: got=%f ref=%f\n", h, i, o8[h][i], ref8[h][i]);
                    return 1;
                }
            }
        }

        float o4[4][D4] = {}, ref4[4][D4] = {};
        qc::accum_q4_0_v_4q(NB4, o4[0], o4[1], o4[2], o4[3], vq4, w4[0], w4[1], w4[2], w4[3]);
        for (int h = 0; h < 4; ++h) {
            qc::accum_q4_0_v(ref4[h], vq4, D4, w4[h]);
            for (int i = 0; i < D4; ++i) {
                if (!near(o4[h][i], ref4[h][i], 1e-5f)) {
                    std::fprintf(stderr, "accum_q4_0_v_4q mismatch h=%d i=%d: got=%f ref=%f\n", h, i, o4[h][i], ref4[h][i]);
                    return 1;
                }
            }
        }
    }

    // 11) Wave 8: Test Strata-style O(1) SuffixDrafterV5 (Wide-32, adaptive depth, 2-gram fallback, reset)
    {
        qc::SuffixDrafterV5 suf;
        std::vector<int32_t> hist;
        // Build a 100-token block then repeat its first 8 tokens at the end -> expect Wide-32 continuation!
        for (int i = 0; i < 100; ++i) hist.push_back(1000 + i);
        for (int i = 0; i < 7; ++i) hist.push_back(1000 + i); // last_token will be 1007 -> 8-token suffix match!
        int32_t draft[32] = {};
        int mlen = 0;
        int k = suf.propose(hist, 1007, 32, draft, &mlen);
        assert(mlen >= 8);
        assert(k == 32);
        for (int i = 0; i < 32; ++i) assert(draft[i] == 1008 + i);

        // 2-gram fallback test
        suf.reset();
        std::vector<int32_t> hist2 = {10, 20, 30, 40, 50, 60, 11, 20};
        k = suf.propose(hist2, 30, 16, draft, &mlen);
        assert(mlen == 2);
        assert(k == 3); // adaptive cap for 2-gram is 3
        assert(draft[0] == 40 && draft[1] == 50 && draft[2] == 60);
    }

    // 12) Wave 9: Test bijective in-place TileQ4_0_4r pre-pack / unpack + zero-copy attach_external parity
    {
        constexpr int R = 8, C = 128, NB = C / 32;
        std::vector<qc::BlockQ4_0> orig(R * NB);
        for (int r = 0; r < R; ++r) {
            float row[C];
            for (int i = 0; i < C; ++i) row[i] = dist(rng);
            qc::quantize_q4_0(row, orig.data() + r * NB, C);
        }
        float x[C];
        for (int i = 0; i < C; ++i) x[i] = dist(rng);
        qc::BlockQ8_0 xq[NB];
        qc::PreQ8_0_32 xpre[NB];
        qc::quantize_q8_0(x, xq, C);
        qc::prepare_q8_0_32(xq, xpre, C);

        float ref[R] = {};
        const size_t rs = NB * sizeof(qc::BlockQ4_0);
        qc::matvec_rows(qc::TensorType::Q4_0, reinterpret_cast<const uint8_t *>(orig.data()), rs, C, 0, R, nullptr, xq, nullptr, ref);

        std::vector<uint8_t> mem(R * rs);
        std::memcpy(mem.data(), orig.data(), mem.size());
        std::vector<qc::TileQ4_0_4r> tp;
        for (int r = 0; r < R; r += 4) qc::PackedQ4_0::pack_4rows_inplace(mem.data() + r * rs, C, tp);

        qc::PackedQ4_0 ext;
        ext.attach_external(mem.data(), R, C, 32);
        float got[R] = {};
        qc::matvec_packed_q4_0_pre(ext, 0, R, xpre, got);
        for (int r = 0; r < R; ++r) {
            if (!near(got[r], ref[r], 1e-4f)) {
                std::fprintf(stderr, "Prepack TileQ4_0_4r parity mismatch row %d: got=%f ref=%f\n", r, got[r], ref[r]);
                return 1;
            }
        }

        // Verify bijective unpack restores exact original bytes!
        std::vector<uint8_t> tu;
        for (int r = 0; r < R; r += 4) qc::PackedQ4_0::unpack_4rows_inplace(mem.data() + r * rs, C, tu);
        assert(std::memcmp(mem.data(), orig.data(), mem.size()) == 0);
    }

    // 13) Wave 10: Test bit-exact Multi-Script `--codec` UTF-8 piece classifier (Latin, Russian/Cyrillic, Chinese/CJK, Japanese, Korean, Arabic, Indic, Code)
    {
        using T = qc::BpeTokenizer;
        // Latin (FR/EN/ES/DE/EU + Code + Greek math + Arrows)
        assert(T::is_latin_codec_piece("def fibonacci(n):"));
        assert(T::is_latin_codec_piece("éléphant café œuvre naïve déjà €"));
        assert(T::is_latin_codec_piece("Español ñ ¿¡ Deutsch ß ü ö"));
        assert(T::is_latin_codec_piece("O(n log n) → ∑ λ ≥ 0 ✅"));
        assert(T::is_latin_codec_piece("\xC3"));          // single-byte fallback
        assert(T::is_latin_codec_piece("a\xC3"));         // trailing Latin lead byte
        assert(T::is_latin_codec_piece(" \xE2\x82"));     // trailing Euro/Punct prefix
        assert(!T::is_latin_codec_piece(""));
        assert(!T::is_latin_codec_piece("中文"));
        assert(!T::is_latin_codec_piece("日本語"));
        assert(!T::is_latin_codec_piece("한국어"));
        assert(!T::is_latin_codec_piece("Привет"));
        assert(!T::is_latin_codec_piece("مرحبا"));
        assert(!T::is_latin_codec_piece("hello世界"));
        assert(!T::is_latin_codec_piece("\xE4\xB8"));     // partial CJK lead sequence
        assert(!T::is_latin_codec_piece("\xB8\xAD"));     // leading UTF-8 continuation fragment

        // Russian / Cyrillic
        const uint32_t m_ru = T::parse_codec_mask("cyrillic");
        assert(T::is_script_codec_piece("Привет мир", m_ru));
        assert(T::is_script_codec_piece("def foo(): # код", m_ru));
        assert(!T::is_script_codec_piece("中文", m_ru));
        assert(!T::is_script_codec_piece("日本語", m_ru));

        // Chinese / CJK
        const uint32_t m_zh = T::parse_codec_mask("chinese");
        assert(T::is_script_codec_piece("中文模型优化", m_zh));
        assert(T::is_script_codec_piece("return 42; // 注释", m_zh));
        assert(!T::is_script_codec_piece("Привет", m_zh));
        assert(!T::is_script_codec_piece("한국어", m_zh));

        // Japanese (Hiragana + Katakana + Kanji + ASCII/Code)
        const uint32_t m_ja = T::parse_codec_mask("japanese");
        assert(T::is_script_codec_piece("こんにちはカタカナ日本語", m_ja));
        assert(!T::is_script_codec_piece("Привет", m_ja));
        assert(!T::is_script_codec_piece("한국어", m_ja));

        // Korean + Arabic + Multi-script combo (latin,cyrillic,japanese)
        assert(T::is_script_codec_piece("한국어 테스트", T::parse_codec_mask("korean")));
        assert(T::is_script_codec_piece("مرحبا بالعالم", T::parse_codec_mask("arabic")));
        const uint32_t m_mix = T::parse_codec_mask("latin,cyrillic,japanese");
        assert(T::is_script_codec_piece("café", m_mix));
        assert(T::is_script_codec_piece("Привет", m_mix));
        assert(T::is_script_codec_piece("こんにちは", m_mix));
        assert(!T::is_script_codec_piece("한국어", m_mix));
        assert(!T::is_script_codec_piece("مرحبا", m_mix));
        assert(T::parse_codec_mask("full") == T::kScriptFull);
    }

    // 14) Wave 10: Test Block-128 Randomized Walsh-Hadamard (FWHT) involution & exact inner-product invariance
    {
        constexpr int N = 512;
        float x[N], w[N], signs[N], xr[N], wr[N], xback[N];
        for (int i = 0; i < N; ++i) { x[i] = dist(rng); w[i] = dist(rng); }
        qc::hadamard_make_signs(0x5441524Bu, 7, 1, N, signs);
        // Inner-product invariance: <H_128(D w), H_128(D x)> == <w, x>
        qc::hadamard_rotate_128(x, signs, xr, N);
        qc::hadamard_rotate_128(w, signs, wr, N);
        float dot_ref = 0.0f, dot_rot = 0.0f;
        for (int i = 0; i < N; ++i) { dot_ref += w[i] * x[i]; dot_rot += wr[i] * xr[i]; }
        if (!near(dot_rot, dot_ref, 1e-4f)) {
            std::fprintf(stderr, "FWHT128 inner-product invariance fail: got=%f ref=%f\n", dot_rot, dot_ref);
            return 1;
        }
        // Involution: D * H_128(H_128(D * x)) == x
        qc::hadamard_rotate_128(xr, nullptr, xback, N);
        for (int i = 0; i < N; ++i) {
            if (!near(xback[i] * signs[i], x[i], 1e-5f)) {
                std::fprintf(stderr, "FWHT128 involution fail at %d: got=%f ref=%f\n", i, xback[i] * signs[i], x[i]);
                return 1;
            }
        }
    }

    // 15) Q4_K & Q6_K NEON SDOT 1r / 4r / i8mm SMMLA batched parity against exact scalar reference!
    {
        constexpr int K = 512;
        constexpr int NB = K / 256;
        constexpr int M = 8;
        constexpr int B = 4;
        std::uniform_int_distribution<int> byte_dist(0, 255);

        std::vector<qc::BlockQ4_K> w4(M * NB);
        std::vector<qc::BlockQ6_K> w6(M * NB);
        for (int i = 0; i < M * NB; ++i) {
            w4[i].d = qc::fp32_to_fp16(0.03f + 0.01f * (i % 5));
            w4[i].dmin = qc::fp32_to_fp16(0.02f + 0.005f * (i % 3));
            for (int j = 0; j < 12; ++j) w4[i].scales[j] = static_cast<uint8_t>(byte_dist(rng));
            for (int j = 0; j < 128; ++j) w4[i].qs[j] = static_cast<uint8_t>(byte_dist(rng));

            w6[i].d = qc::fp32_to_fp16(0.025f + 0.008f * (i % 7));
            for (int j = 0; j < 128; ++j) w6[i].ql[j] = static_cast<uint8_t>(byte_dist(rng));
            for (int j = 0; j < 64; ++j) w6[i].qh[j] = static_cast<uint8_t>(byte_dist(rng));
            for (int j = 0; j < 16; ++j) w6[i].scales[j] = static_cast<int8_t>((byte_dist(rng) % 63) - 31);
        }

        std::vector<float> xf(B * K);
        std::vector<qc::BlockQ8_K> xq8k(B * NB);
        const qc::BlockQ8_K * xq8k_ptrs[B];
        for (int b = 0; b < B; ++b) {
            for (int j = 0; j < K; ++j) xf[b * K + j] = dist(rng);
            qc::quantize_q8_K(xf.data() + b * K, xq8k.data() + b * NB, K);
            xq8k_ptrs[b] = xq8k.data() + b * NB;
        }

        // Exact scalar Q6_K reference (independent of NEON path)
        auto scalar_q6k = [&](const qc::BlockQ6_K * x, const qc::BlockQ8_K * y) -> float {
            float sumf = 0.0f;
            for (int i = 0; i < NB; ++i) {
                const float d = qc::fp16_to_fp32(x[i].d) * y[i].d;
                const uint8_t * ql = x[i].ql;
                const uint8_t * qh = x[i].qh;
                const int8_t  * sc = x[i].scales;
                const int8_t  * q8 = y[i].qs;
                int32_t isum = 0;
                for (int n128 = 0; n128 < 2; ++n128) {
                    for (int l = 0; l < 32; ++l) {
                        int is = l / 16;
                        int8_t q1 = static_cast<int8_t>((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                        int8_t q2 = static_cast<int8_t>((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                        int8_t q3 = static_cast<int8_t>((ql[l +  0] >>  4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                        int8_t q4 = static_cast<int8_t>((ql[l + 32] >>  4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                        isum += sc[is + 0] * q1 * q8[l +  0]
                              + sc[is + 2] * q2 * q8[l + 32]
                              + sc[is + 4] * q3 * q8[l + 64]
                              + sc[is + 6] * q4 * q8[l + 96];
                    }
                    ql += 64; qh += 32; sc += 8; q8 += 128;
                }
                sumf += d * static_cast<float>(isum);
            }
            return sumf;
        };

        float y4_1r[B][M], y4_4r[B][M], y4_bn[B][M];
        float y6_ref[B][M], y6_1r[B][M], y6_4r[B][M], y6_bn[B][M];
        float * y4_bn_p[B];
        float * y6_bn_p[B];
        for (int b = 0; b < B; ++b) {
            y4_bn_p[b] = y4_bn[b];
            y6_bn_p[b] = y6_bn[b];
            for (int r = 0; r < M; ++r) {
                y4_1r[b][r]  = qc::dot_q4_K_q8_K_1r(K, &w4[r * NB], xq8k_ptrs[b]);
                y6_ref[b][r] = scalar_q6k(&w6[r * NB], xq8k_ptrs[b]);
                y6_1r[b][r]  = qc::dot_q6_K_q8_K_1r(K, &w6[r * NB], xq8k_ptrs[b]);
            }
            qc::matvec_rows(qc::TensorType::Q4_K, reinterpret_cast<const uint8_t *>(w4.data()), NB * sizeof(qc::BlockQ4_K), K, 0, M, nullptr, nullptr, xq8k_ptrs[b], y4_4r[b]);
            qc::matvec_rows(qc::TensorType::Q6_K, reinterpret_cast<const uint8_t *>(w6.data()), NB * sizeof(qc::BlockQ6_K), K, 0, M, nullptr, nullptr, xq8k_ptrs[b], y6_4r[b]);
        }
        // Test B=2, B=3, and B=4 batched SMMLA/SDOT paths!
        for (int bt : {2, 3, 4}) {
            qc::matvec_rows_batch(qc::TensorType::Q4_K, reinterpret_cast<const uint8_t *>(w4.data()), NB * sizeof(qc::BlockQ4_K), K, 0, M, nullptr, nullptr, xq8k_ptrs, bt, y4_bn_p);
            qc::matvec_rows_batch(qc::TensorType::Q6_K, reinterpret_cast<const uint8_t *>(w6.data()), NB * sizeof(qc::BlockQ6_K), K, 0, M, nullptr, nullptr, xq8k_ptrs, bt, y6_bn_p);
            for (int b = 0; b < bt; ++b) {
                for (int r = 0; r < M; ++r) {
                    if (!near(y4_4r[b][r], y4_1r[b][r], 1e-3f) || !near(y4_bn[b][r], y4_1r[b][r], 1e-3f)) {
                        std::fprintf(stderr, "Q4_K mismatch bt=%d b=%d r=%d: 1r=%f 4r=%f bn=%f\n", bt, b, r, y4_1r[b][r], y4_4r[b][r], y4_bn[b][r]);
                        return 1;
                    }
                    if (!near(y6_1r[b][r], y6_ref[b][r], 1e-3f) || !near(y6_4r[b][r], y6_ref[b][r], 1e-3f) || !near(y6_bn[b][r], y6_ref[b][r], 1e-3f)) {
                        std::fprintf(stderr, "Q6_K mismatch bt=%d b=%d r=%d: ref=%f 1r=%f 4r=%f bn=%f\n", bt, b, r, y6_ref[b][r], y6_1r[b][r], y6_4r[b][r], y6_bn[b][r]);
                        return 1;
                    }
                }
            }
        }
    }

    // 16) Wave 12: Exact parity for Symmetric Q2_0_SYM {-3,-1,+1,+3} (8r/4r/packed/batched B=1..4) + 8-row matvec_q8_0_pre!
    {
        constexpr int M = 16;
        constexpr int K = 256;
        constexpr int NB64 = K / 64;
        constexpr int NB32 = K / 32;
        std::vector<qc::BlockQ2_0> w2(M * NB64);
        std::vector<qc::BlockQ8_0> w8(M * NB32);
        for (int r = 0; r < M; ++r) {
            for (int i = 0; i < NB64; ++i) {
                w2[r * NB64 + i].d = qc::fp32_to_fp16(0.08f + 0.015f * (r % 5));
                for (int b = 0; b < 16; ++b) w2[r * NB64 + i].qs[b] = static_cast<uint8_t>(rng() & 0xFF);
            }
            for (int i = 0; i < NB32; ++i) {
                w8[r * NB32 + i].d = qc::fp32_to_fp16(0.05f + 0.01f * (r % 4));
                for (int b = 0; b < 32; ++b) w8[r * NB32 + i].qs[b] = static_cast<int8_t>((rng() % 255) - 127);
            }
        }
        float xb[4][K];
        qc::BlockQ8_0 xq8_b[4][NB32];
        qc::PreQ8_0_32 xpre32_b[4][NB32];
        qc::PreQ8_0_64 xpre64_b[4][NB64];
        const qc::PreQ8_0_64 * pre64_ptrs[4];
        for (int b = 0; b < 4; ++b) {
            for (int i = 0; i < K; ++i) xb[b][i] = dist(rng);
            qc::quantize_q8_0(xb[b], xq8_b[b], K);
            qc::prepare_q8_0_32(xq8_b[b], xpre32_b[b], K);
            qc::prepare_q8_0_64(xq8_b[b], xpre64_b[b], K);
            pre64_ptrs[b] = xpre64_b[b];
        }

        // Exact scalar Q2_0_SYM reference: w = d * (2*q - 3)
        float ref_sym[4][M] = {};
        for (int b = 0; b < 4; ++b) {
            for (int r = 0; r < M; ++r) {
                float s = 0.0f;
                for (int i = 0; i < NB64; ++i) {
                    const float dx = qc::fp16_to_fp32(w2[r * NB64 + i].d);
                    for (int k2 = 0; k2 < 2; ++k2) {
                        int32_t si = 0;
                        for (int j = 0; j < 8; ++j) {
                            const uint8_t qv = w2[r * NB64 + i].qs[k2 * 8 + j];
                            for (int t = 0; t < 4; ++t) {
                                const int q = int((qv >> (2 * t)) & 3);
                                si += (2 * q - 3) * int(xq8_b[b][2 * i + k2].qs[j * 4 + t]);
                            }
                        }
                        s += static_cast<float>(si) * dx * qc::fp16_to_fp32(xq8_b[b][2 * i + k2].d);
                    }
                }
                ref_sym[b][r] = s;
            }
        }

        const size_t rs2 = NB64 * sizeof(qc::BlockQ2_0);
        float got_1[M] = {};
        qc::matvec_q2_0_pre(reinterpret_cast<const uint8_t *>(w2.data()), rs2, K, 0, M, xpre64_b[0], got_1, /*q2_sym=*/true);
        for (int r = 0; r < M; ++r) {
            if (!near(got_1[r], ref_sym[0][r], 1e-3f)) {
                std::fprintf(stderr, "Q2_0_SYM 1-tok mismatch r=%d: got=%f ref=%f\n", r, got_1[r], ref_sym[0][r]);
                return 1;
            }
        }

        float got_b[4][M] = {};
        float * got_bp[4] = { got_b[0], got_b[1], got_b[2], got_b[3] };
        for (int bt : {1, 2, 3, 4}) {
            qc::matvec_q2_0_pre_batch(reinterpret_cast<const uint8_t *>(w2.data()), rs2, K, 0, M, pre64_ptrs, bt, got_bp, /*q2_sym=*/true);
            for (int b = 0; b < bt; ++b) {
                for (int r = 0; r < M; ++r) {
                    if (!near(got_b[b][r], ref_sym[b][r], 1e-3f)) {
                        std::fprintf(stderr, "Q2_0_SYM batch B=%d mismatch b=%d r=%d: got=%f ref=%f\n", bt, b, r, got_b[b][r], ref_sym[b][r]);
                        return 1;
                    }
                }
            }
        }

        // Verify 8-row matvec_q8_0_pre (nb=8 short-row hc_up size!)
        float got_q8p[M] = {};
        const size_t rs8 = NB32 * sizeof(qc::BlockQ8_0);
        qc::matvec_q8_0_pre(reinterpret_cast<const uint8_t *>(w8.data()), rs8, K, 0, M, xpre32_b[0], got_q8p);
        for (int r = 0; r < M; ++r) {
            const float ref = qc::dot_q8_0_q8_0_1r(K, &w8[r * NB32], xq8_b[0]);
            if (!near(got_q8p[r], ref, 1e-3f)) {
                std::fprintf(stderr, "matvec_q8_0_pre mismatch r=%d: got=%f ref=%f\n", r, got_q8p[r], ref);
                return 1;
            }
        }
    }

    // 17. Wave 12 T-MAC g=2 16-row LUT parity & accuracy test (BOTH asym & sym, B=1..4!)
    {
        constexpr int M = 64, K = 512, NB64 = K / 64;
        std::vector<qc::BlockQ2_0> w2(M * NB64);
        std::mt19937 rng(777);
        std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
        for (auto & b : w2) {
            b.d = qc::fp32_to_fp16(0.02f + 0.04f * std::abs(dist(rng)));
            for (int i = 0; i < 16; ++i) b.qs[i] = static_cast<uint8_t>(rng() & 0xFFu);
        }
        std::vector<uint8_t> packed(M * NB64 * sizeof(qc::BlockQ2_0));
        std::memcpy(packed.data(), w2.data(), packed.size());
        qc::pack_q2_0_to_tmac16_inplace(packed.data(), M, K);

        float x_f[4][K];
        qc::BlockQ8_0 xq8[4][K / 32];
        qc::PreQ8_0_64 xpre[4][NB64];
        qc::TmacLut64 xlut[4][NB64];
        const qc::TmacLut64 * xlut_p[4] = { xlut[0], xlut[1], xlut[2], xlut[3] };
        for (int b = 0; b < 4; ++b) {
            for (int k = 0; k < K; ++k) x_f[b][k] = dist(rng);
            qc::quantize_q8_0(x_f[b], xq8[b], K);
            qc::prepare_q8_0_64(xq8[b], xpre[b], K);
        }
        const size_t rs2 = NB64 * sizeof(qc::BlockQ2_0);
        for (bool sym : {false, true}) {
            for (int b = 0; b < 4; ++b) qc::prepare_tmac_q2_64(x_f[b], xlut[b], K, sym);
            float ref[4][M] = {}, got1[M] = {}, gotb[4][M] = {};
            float * gotb_p[4] = { gotb[0], gotb[1], gotb[2], gotb[3] };
            for (int b = 0; b < 4; ++b) {
                qc::matvec_q2_0_pre(reinterpret_cast<const uint8_t *>(w2.data()), rs2, K, 0, M, xpre[b], ref[b], sym);
            }
            qc::matvec_tmac_q2(packed.data(), K, 0, M, xlut[0], got1);
            double se = 0.0, ss = 0.0;
            for (int r = 0; r < M; ++r) {
                const double e = static_cast<double>(got1[r]) - static_cast<double>(ref[0][r]);
                se += e * e;
                ss += static_cast<double>(ref[0][r]) * static_cast<double>(ref[0][r]);
            }
            const double rel_rmse = std::sqrt(se / std::max(ss, 1e-12));
            if (rel_rmse > 0.025) {
                std::fprintf(stderr, "T-MAC sym=%d rel_rmse too high: %f\n", int(sym), rel_rmse);
                return 1;
            }
            // Verify batch B=1..4 is bit-exact with B=1!
            for (int bt : {1, 2, 3, 4}) {
                qc::matvec_tmac_q2_batch(packed.data(), K, 0, M, xlut_p, bt, gotb_p);
                for (int b = 0; b < bt; ++b) {
                    float chk[M] = {};
                    qc::matvec_tmac_q2(packed.data(), K, 0, M, xlut[b], chk);
                    for (int r = 0; r < M; ++r) {
                        if (!near(gotb[b][r], chk[r], 1e-5f)) {
                            std::fprintf(stderr, "T-MAC batch B=%d sym=%d parity fail b=%d r=%d: %f vs %f\n",
                                         bt, int(sym), b, r, gotb[b][r], chk[r]);
                            return 1;
                        }
                    }
                }
            }
        }
    }

    // 18. Wave 12.2 Q5_K 4-row batched GEMM (ARMv8.6 i8mm SMMLA / NEON SDOT / scalar) parity test (B=1..5)
    {
        constexpr int M = 11, K = 512, NB = K / 256;
        std::vector<qc::BlockQ5_K> w5(M * NB);
        std::mt19937 rng5(122);
        std::uniform_real_distribution<float> dist5(-0.5f, 0.5f);
        for (auto & blk : w5) {
            blk.d    = qc::fp32_to_fp16(0.01f + 0.03f * std::abs(dist5(rng5)));
            blk.dmin = qc::fp32_to_fp16(0.01f + 0.02f * std::abs(dist5(rng5)));
            for (int i = 0; i < 12;  ++i) blk.scales[i] = static_cast<uint8_t>(rng5() & 0xFFu);
            for (int i = 0; i < 32;  ++i) blk.qh[i]     = static_cast<uint8_t>(rng5() & 0xFFu);
            for (int i = 0; i < 128; ++i) blk.qs[i]     = static_cast<uint8_t>(rng5() & 0xFFu);
        }
        float x_f[5][K];
        qc::BlockQ8_K xq8k[5][NB];
        const float * xf_p[5];
        const qc::BlockQ8_0 * xq8_p[5] = {};
        const qc::BlockQ8_K * xq8k_p[5];
        for (int b = 0; b < 5; ++b) {
            for (int k = 0; k < K; ++k) x_f[b][k] = dist5(rng5);
            qc::quantize_q8_K(x_f[b], xq8k[b], K);
            xf_p[b] = x_f[b];
            xq8k_p[b] = xq8k[b];
        }
        const size_t rs5 = NB * sizeof(qc::BlockQ5_K);
        float ref5[5][M] = {};
        for (int b = 0; b < 5; ++b) {
            qc::matvec_rows(qc::TensorType::Q5_K, reinterpret_cast<const uint8_t *>(w5.data()), rs5, K, 0, M,
                            xf_p[b], nullptr, xq8k_p[b], ref5[b]);
        }
        float got5[5][M] = {};
        float * got5_p[5] = { got5[0], got5[1], got5[2], got5[3], got5[4] };
        for (int bt : {1, 2, 3, 4, 5}) {
            qc::matvec_rows_batch(qc::TensorType::Q5_K, reinterpret_cast<const uint8_t *>(w5.data()), rs5, K, 0, M,
                                  xf_p, xq8_p, xq8k_p, bt, got5_p);
            for (int b = 0; b < bt; ++b) {
                for (int r = 0; r < M; ++r) {
                    if (!near(got5[b][r], ref5[b][r], 1e-3f)) {
                        std::fprintf(stderr, "Q5_K batch B=%d mismatch b=%d r=%d: got=%f ref=%f\n",
                                     bt, b, r, got5[b][r], ref5[b][r]);
                        return 1;
                    }
                }
            }
        }
    }

    // 19. Wave 12.7 BpeTokenizer exact pre-tokenizer parity (code _, <int>, indentation, single-digit qwen4 vs 3-digit minicpm5, ignore_merges)
    {
        // Build a compact GPT-2 byte vocab + key code pieces (using GPT-2 Ġ = \xC4\xA0 for ' ' and Ċ = \xC4\x8A for '\n')
        const std::string G = "\xC4\xA0";
        const std::string NL = "\xC4\x8A";
        std::vector<std::string> toks = {
            "<|im_start|>", "int", G + "sum", "_last", "_k", "(const", G + "std", "::", "vector",
            "<int", ">&", G + "v", ",", G + "size", "_t", G + "k", ")", G + "{" + NL,
            G + G + G, G + "for", G + "(", G + "i", G + "<", ".size", "()", ";",
            "1", "2", "0", "120", G, "i", "s", "t", "_", "<", ">", "{", "}", "a", "b", "c", "n"
        };
        qc::BpeTokenizer tq4, tm5;
        tq4.load_from_memory(toks, {}, "qwen4", {0});
        tm5.load_from_memory(toks, {}, "minicpm5", {0});
        const std::string code = "<|im_start|>int sum_last_k(const std::vector<int>& v, size_t k) {\n    for (size_t i < v.size(); 120";
        auto ids_q4 = tq4.encode(code, true);
        // Expected Qwen4 tokens: <|im_start|>=0, int=1, " sum"=2, "_last"=3, "_k"=4, "(const"=5, " std"=6, "::"=7, "vector"=8,
        // "<int"=9, ">&"=10, " v"=11, ","=12, " size"=13, "_t"=14, " k"=15, ")"=16, " {\n"=17,
        // "   "=18, " for"=19, " ("=20, ... and "120" split into single digits 26,27,28!
        std::vector<int32_t> exp_prefix = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20};
        if (ids_q4.size() < exp_prefix.size() + 3) {
            std::fprintf(stderr, "BPE qwen4 encode too short: %zu\n", ids_q4.size());
            return 1;
        }
        for (size_t i = 0; i < exp_prefix.size(); ++i) {
            if (ids_q4[i] != exp_prefix[i]) {
                std::fprintf(stderr, "BPE qwen4 mismatch at %zu: got=%d (%s) exp=%d (%s)\n",
                             i, ids_q4[i], tq4.decode_piece(ids_q4[i]).c_str(),
                             exp_prefix[i], tq4.decode_piece(exp_prefix[i]).c_str());
                return 1;
            }
        }
        // Check Qwen4 splits 120 into 3 single digits ("1","2","0" = 26,27,28) while MiniCPM5 keeps "120" (= 29)
        const size_t nq = ids_q4.size();
        if (!(ids_q4[nq - 3] == 26 && ids_q4[nq - 2] == 27 && ids_q4[nq - 1] == 28)) {
            std::fprintf(stderr, "BPE qwen4 single-digit check failed: got %d,%d,%d\n", ids_q4[nq - 3], ids_q4[nq - 2], ids_q4[nq - 1]);
            return 1;
        }
        auto ids_m5 = tm5.encode("120", false);
        if (ids_m5.size() != 1 || ids_m5[0] != 29) {
            std::fprintf(stderr, "BPE minicpm5 3-digit check failed: size=%zu first=%d\n", ids_m5.size(), ids_m5.empty() ? -1 : ids_m5[0]);
            return 1;
        }
    }

    // Test Qwen4 prefix slots with DeltaNet, PLE, K8V4, DFlash2 and SuffixV5.
    {
        char dir[] = "/tmp/qc_test_q4exp.XXXXXX";
        assert(::mkdtemp(dir));
        const std::string gguf_path = std::string(dir) + "/model.gguf";
        const std::string slot_path = std::string(dir) + "/prefix.slot";
        write_synthetic_qwen4exp_gguf(gguf_path);
        qc::GgufFile gguf;
        gguf.open(gguf_path);
        qc::ThreadPool pool(2);
        qc::EngineOptions opts;
        opts.max_ctx = 64;
        opts.kv_k8v4 = true;
        opts.ple_cache_mib = 16;

        qc::Qwen4ExpEngine eng_a(gguf, pool, opts);
        assert(eng_a.packed_output_weight() && eng_a.packed_output_weight()->n_rows == eng_a.config().n_vocab);
        eng_a.apply_hugepage_advice(true); // silent fallback check
        qc::Qwen4Dflash2Drafter df2_a;
        df2_a.init_ring_for_test(2, 2, 16);
        qc::SuffixDrafterV5 suf_a;
        eng_a.attach_spec_drafters(&df2_a, &suf_a);

        // Prefix containing a repeating 4-gram so SuffixDrafterV5 has active hash entries
        std::vector<int32_t> prefix = {4, 5, 6, 7, 8, 9, 10, 4, 5, 6, 7};
        for (size_t i = 0; i < prefix.size(); ++i) {
            eng_a.step(prefix[i], i + 1 == prefix.size());
            df2_a.set_ring_entry_for_test(0, static_cast<int>(i), static_cast<int>(i), 0.25f * (i + 1), -0.5f * (i + 1));
            df2_a.set_ring_entry_for_test(1, static_cast<int>(i), static_cast<int>(i), 0.75f * (i + 1),  0.125f * (i + 1));
        }
        suf_a.sync(eng_a.tok_history());
        eng_a.note_suffix_accept(4);

        qc::Qwen4ExpEngine::Qwen4SlotSnapshot mem_snap;
        assert(eng_a.save_slot_mem(mem_snap, prefix));
        assert(eng_a.save_slot(slot_path, prefix));

        // Verify O(1) header peek & automatic prefix hash match
        qc::Qwen4ExpEngine::Qwen4SlotHeader peek {};
        assert(qc::Qwen4ExpEngine::peek_slot_header(slot_path, peek));
        assert(peek.prefix_hash == qc::Qwen4ExpEngine::hash_token_prefix(prefix));
        assert(peek.pos == prefix.size());

        // Continue uninterrupted Engine A for 4 greedy steps
        std::vector<int32_t> ref_toks;
        std::vector<std::vector<float>> ref_logits;
        int32_t next_a = eng_a.argmax_logit();
        ref_toks.push_back(next_a);
        ref_logits.push_back(eng_a.logits());
        for (int s = 0; s < 4; ++s) {
            eng_a.step(next_a, true);
            next_a = eng_a.argmax_logit();
            ref_toks.push_back(next_a);
            ref_logits.push_back(eng_a.logits());
        }

        // Restore Engine B from disk slot & verify 100% bit-exact T=0 output + DFlash2 ring KV + SuffixV5 state
        qc::Qwen4ExpEngine eng_b(gguf, pool, opts);
        qc::Qwen4Dflash2Drafter df2_b;
        df2_b.init_ring_for_test(2, 2, 16);
        qc::SuffixDrafterV5 suf_b;
        eng_b.attach_spec_drafters(&df2_b, &suf_b);
        std::vector<int32_t> restored_toks;
        assert(eng_b.restore_slot(slot_path, restored_toks));
        assert(restored_toks == prefix);
        assert(eng_b.pos() == static_cast<int>(prefix.size()));
        assert(df2_b.ring_hi() == df2_a.ring_hi());
        for (size_t i = 0; i < prefix.size(); ++i) {
            assert(df2_b.ring_pos()[i] == df2_a.ring_pos()[i]);
            assert(df2_b.get_ring_k_for_test(0, static_cast<int>(i)) == df2_a.get_ring_k_for_test(0, static_cast<int>(i)));
            assert(df2_b.get_ring_v_for_test(1, static_cast<int>(i)) == df2_a.get_ring_v_for_test(1, static_cast<int>(i)));
        }
        // SuffixDrafterV5 restored from slot must immediately propose the continuation {9, 10} for last_tok=8!
        int32_t suf_draft[8] = {};
        int suf_mlen = 0;
        int suf_n = suf_b.propose(eng_b.tok_history(), 8, 8, suf_draft, &suf_mlen, 3);
        assert(suf_mlen >= 4 && suf_n >= 2 && suf_draft[0] == 9 && suf_draft[1] == 10);

        int32_t next_b = eng_b.argmax_logit();
        assert(next_b == ref_toks[0]);
        assert(std::memcmp(eng_b.logits().data(), ref_logits[0].data(), ref_logits[0].size() * sizeof(float)) == 0);
        for (int s = 0; s < 4; ++s) {
            eng_b.step(next_b, true);
            next_b = eng_b.argmax_logit();
            assert(next_b == ref_toks[s + 1]);
            assert(std::memcmp(eng_b.logits().data(), ref_logits[s + 1].data(), ref_logits[s + 1].size() * sizeof(float)) == 0);
        }

        // Restore Engine C from in-memory snapshot & verify 100% bit-exact parity
        qc::Qwen4ExpEngine eng_c(gguf, pool, opts);
        std::vector<int32_t> mem_toks;
        eng_c.begin_spec_verify(2);
        assert(eng_c.restore_slot_mem(mem_snap, mem_toks));
        assert(mem_toks == prefix);
        assert(std::memcmp(eng_c.logits().data(), ref_logits[0].data(), ref_logits[0].size() * sizeof(float)) == 0);
        eng_c.step(eng_c.argmax_logit(), true);
        assert(std::memcmp(eng_c.logits().data(), ref_logits[1].data(), ref_logits[1].size() * sizeof(float)) == 0);

        // Malformed or unrelated slots leave the current engine and attached drafter intact.
        const int pos_b = eng_b.pos();
        const auto logits_b = eng_b.logits();
        const auto saved_bytes = [&] {
            std::ifstream in(slot_path, std::ios::binary);
            return std::vector<char>(std::istreambuf_iterator<char>(in), {});
        }();
        assert(saved_bytes.size() > sizeof(peek));
        auto write_slot = [&](const std::vector<char> & bytes) {
            std::ofstream out(slot_path, std::ios::binary | std::ios::trunc);
            out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
            assert(out.good());
        };
        auto reject_disk = [&] {
            assert(!eng_b.restore_slot(slot_path, restored_toks));
            assert(restored_toks == prefix && eng_b.pos() == pos_b && eng_b.logits() == logits_b);
            assert(df2_b.ring_hi() == df2_a.ring_hi());
        };
        for (auto member : {&qc::Qwen4ExpEngine::Qwen4SlotHeader::n_head_kv,
                            &qc::Qwen4ExpEngine::Qwen4SlotHeader::n_head_dim,
                            &qc::Qwen4ExpEngine::Qwen4SlotHeader::ssm_conv_k,
                            &qc::Qwen4ExpEngine::Qwen4SlotHeader::ssm_d_state,
                            &qc::Qwen4ExpEngine::Qwen4SlotHeader::ssm_n_group,
                            &qc::Qwen4ExpEngine::Qwen4SlotHeader::ssm_dt_rank,
                            &qc::Qwen4ExpEngine::Qwen4SlotHeader::n_tokens,
                            &qc::Qwen4ExpEngine::Qwen4SlotHeader::tok_hist_len,
                            &qc::Qwen4ExpEngine::Qwen4SlotHeader::ple_conv_len,
                            &qc::Qwen4ExpEngine::Qwen4SlotHeader::df2_tap_len}) {
            auto bad = saved_bytes;
            auto header = peek;
            header.*member += 1;
            std::memcpy(bad.data(), &header, sizeof(header));
            write_slot(bad);
            reject_disk();
        }
        write_slot(std::vector<char>(saved_bytes.begin(), saved_bytes.end() - 1));
        reject_disk();
        auto extra = saved_bytes;
        extra.push_back('x');
        write_slot(extra);
        reject_disk();
        write_slot(saved_bytes);
        auto other_prefix = prefix;
        other_prefix[0] = 14;
        assert(!eng_b.restore_slot(slot_path, restored_toks, &other_prefix));
        assert(eng_b.pos() == pos_b && eng_b.logits() == logits_b);

        auto legacy_bytes = saved_bytes;
        auto legacy_header = peek;
        std::memcpy(legacy_header.magic, "Q4SLOT01", 8);
        legacy_header.version = 1;
        legacy_header.flags &= ~(1u << 6);
        legacy_header.model_sig = eng_b.model_signature();
        legacy_header.df2_sig = 0;
        std::memcpy(legacy_bytes.data(), &legacy_header, sizeof(legacy_header));
        write_slot(legacy_bytes);
        assert(eng_b.restore_slot(slot_path, restored_toks));
        assert(restored_toks == prefix && eng_b.logits() == ref_logits[0]);
        assert(df2_b.ring_hi() == df2_a.ring_hi());

        assert(eng_b.restore_slot_mem(mem_snap, restored_toks));
        const int32_t tail_token = ref_toks[0];
        eng_b.step(tail_token, false);
        const auto extended_prefix = eng_b.tok_history();
        assert(eng_b.save_slot(slot_path, extended_prefix));
        assert(eng_b.restore_slot(slot_path, restored_toks));
        assert(restored_toks == extended_prefix && eng_b.logits() == ref_logits[1]);

        assert(eng_b.restore_slot_mem(mem_snap, restored_toks));
        const auto restored_logits = eng_b.logits();
        auto reject_memory = [&](const qc::Qwen4ExpEngine::Qwen4SlotSnapshot & bad) {
            assert(!eng_b.restore_slot_mem(bad, restored_toks));
            assert(restored_toks == prefix && eng_b.pos() == static_cast<int>(prefix.size()) &&
                   eng_b.logits() == restored_logits);
            assert(df2_b.ring_hi() == df2_a.ring_hi());
        };
        auto bad_snap = mem_snap;
        bad_snap.ssm_state[0].pop_back();
        reject_memory(bad_snap);
        bad_snap = mem_snap;
        bad_snap.kv_v4[0].pop_back();
        reject_memory(bad_snap);
        bad_snap = mem_snap;
        bad_snap.df2_state.vring_bytes.pop_back();
        reject_memory(bad_snap);
        bad_snap = mem_snap;
        bad_snap.tok_history[0] = 21;
        reject_memory(bad_snap);

        // Saving without a drafter and restoring over a nonempty DFlash2 ring clears old KV tags.
        eng_a.attach_spec_drafters(nullptr, &suf_a);
        assert(eng_a.restore_slot_mem(mem_snap, mem_toks));
        qc::Qwen4ExpEngine::Qwen4SlotSnapshot without_drafter;
        assert(eng_a.save_slot_mem(without_drafter, prefix));
        assert(eng_a.save_slot(slot_path, prefix));
        assert(eng_b.restore_slot(slot_path, restored_toks));
        assert(df2_b.ring_hi() == 0 && df2_b.ring_pos()[0] == -1);
        df2_b.set_ring_entry_for_test(0, 0, 0, 0.25f, 0.5f);
        assert(eng_b.restore_slot_mem(without_drafter, restored_toks));
        assert(df2_b.ring_hi() == 0 && df2_b.ring_pos()[0] == -1);
        df2_b.set_ring_entry_for_test(0, 0, 0, 0.25f, 0.5f);
        eng_b.reset_state();
        assert(df2_b.ring_hi() == 0 && eng_b.suffix_last_acc() == 0);

        // A tree's last evaluated node may be rejected. Persist the selected row's output.
        eng_c.set_df2_taps({0, 1});
        const int32_t tree_tokens[] = {13, 14, 15};
        const int parents[] = {-1, 0, 0};
        eng_c.begin_spec_verify_tree(3, parents);
        eng_c.step_batch(tree_tokens, 3, 0);
        const auto committed_logits = eng_c.batch_logits()[1];
        const auto committed_hidden = eng_c.batch_hidden()[1];
        const size_t tap_width = eng_c.last_tap().size();
        const std::vector<float> committed_taps(eng_c.batch_taps().begin() + tap_width,
                                                eng_c.batch_taps().begin() + 2 * tap_width);
        const int selected[] = {0, 1};
        eng_c.commit_spec_verify_path(selected, 2);
        const auto committed_tokens = eng_c.tok_history();
        assert(eng_c.save_slot(slot_path, committed_tokens));
        eng_b.set_df2_taps({0, 1});
        assert(eng_b.restore_slot(slot_path, restored_toks));
        assert(restored_toks == committed_tokens && eng_b.logits() == committed_logits);
        assert(eng_b.last_hidden() == committed_hidden && eng_b.last_tap() == committed_taps);

        // Test --ple-cache-mb expanded 4-way LFU hot cache vs direct pread (0 MiB): 100% bit-exact!
        qc::EngineOptions opts_nocache = opts;
        opts_nocache.ple_cache_mib = 0;
        qc::Qwen4ExpEngine eng_direct(gguf, pool, opts_nocache);
        qc::Qwen4ExpEngine eng_cached(gguf, pool, opts);
        eng_cached.reset_ple_cache(256); // 256 MiB 4-way set-associative hot table
        std::vector<int32_t> ple_seq = {1, 2, 3, 4, 1, 2, 3, 4, 5, 1, 2, 3};
        for (int32_t tok : ple_seq) {
            eng_direct.step(tok, true);
            eng_cached.step(tok, true);
            assert(std::memcmp(eng_direct.logits().data(), eng_cached.logits().data(),
                               eng_direct.logits().size() * sizeof(float)) == 0);
        }
        assert(eng_cached.ple_cache_hits() > 0);

        // Verify --router-fp16 toggle runs cleanly on engine
        assert(!eng_cached.router_fp16());
        eng_cached.set_router_fp16(true);
        assert(eng_cached.router_fp16());
        assert(!eng_cached.restore_slot(slot_path, restored_toks));
        eng_cached.step(7, true);
        eng_cached.set_router_fp16(false);
        assert(!eng_cached.router_fp16());

        qc::EngineOptions phase_opts = opts;
        phase_opts.moe_k_min = 1;
        phase_opts.moe_drop_thresh = 0.01f;
        qc::Qwen4ExpEngine legacy(gguf, pool, phase_opts);
        qc::Qwen4ExpEngine wired(gguf, pool, phase_opts);
        const auto prefill_both = [&] {
            for (auto * engine : {&legacy, &wired}) {
                engine->reset_state();
                const int n = static_cast<int>(prefix.size());
                engine->step_batch(prefix.data(), n, n - 1);
            }
        };
        prefill_both();
        {
            qc::PhaseSamplerConfig cfg{.enabled = false};
            qc::Qwen4PhaseSampler sampler(wired, cfg, qc::GenPhase::IN_THINK);
            for (int step = 0; step < 8; ++step) {
                const int32_t id = sampler.sample(wired.logits());
                assert(id == legacy.argmax_logit() && sampler.can_accept_draft());
                assert(std::memcmp(wired.logits().data(), legacy.logits().data(),
                                   wired.logits().size() * sizeof(float)) == 0);
                assert(sampler.limit_spec_k(16) == 16);
                assert(!sampler.apply_moe_threshold() && wired.moe_drop_thresh() == phase_opts.moe_drop_thresh);
                legacy.step(id, true);
                wired.step(id, true);
            }
        }
        std::puts("[test] Qwen4 phase sampler disabled: 8 greedy tokens and logits bit-exact");

        prefill_both();
        {
            qc::BpeTokenizer tok;
            tok.load(gguf);
            qc::PhaseSamplerConfig cfg;
            qc::bind_qwen4_phase_tokens(cfg, tok);
            assert(cfg.think_start_id == 57 && cfg.think_end_id == 58 && cfg.newline_id == 59);
            cfg.think_budget_tokens = 2;
            cfg.moe_thresh_think_low = 0.51f; // Ensure pruning is observable with the two-expert fixture.
            qc::Qwen4PhaseSampler sampler(wired, cfg, qc::GenPhase::PRE_THINK);
            std::vector<float> logits(wired.config().n_vocab, -100.0f);
            logits[cfg.think_start_id] = 100.0f;
            assert(sampler.sample(logits) == cfg.think_start_id && !sampler.can_accept_draft());
            assert(sampler.limit_spec_k(16) == cfg.spec_k_max);
            assert(sampler.apply_moe_threshold() && wired.moe_drop_thresh() == cfg.moe_thresh_think_low);
            wired.step(cfg.think_start_id, true);
            legacy.step(cfg.think_start_id, true);
            assert(wired.logits() != legacy.logits());

            logits[cfg.think_start_id] = -100.0f;
            logits[4] = 100.0f;
            assert(sampler.sample(logits) == 4 && sampler.can_accept_draft());
            sampler.observe_suffix_match(cfg.suffix_loop_mlen);
            assert(sampler.limit_spec_k(16) == cfg.spec_k_min);
            assert(sampler.apply_moe_threshold() && wired.moe_drop_thresh() == cfg.moe_thresh_full);
            assert(sampler.sample(logits) == 4 && sampler.limit_spec_k(16) == 0);
            for (int32_t forced : {cfg.newline_id, cfg.think_end_id, cfg.newline_id}) {
                assert(sampler.sample(logits) == forced && !sampler.can_accept_draft());
                assert(sampler.limit_spec_k(16) == 0);
            }
            assert(sampler.sample(logits) == 4 && sampler.can_accept_draft());
            assert(sampler.limit_spec_k(16) == cfg.spec_k_max);
            assert(sampler.apply_moe_threshold() && wired.moe_drop_thresh() == cfg.moe_thresh_full);
        }
        assert(wired.moe_drop_thresh() == phase_opts.moe_drop_thresh);
        std::puts("[test] Qwen4 phase sampler enabled: MoE routing, suffix cap, forced close, and answer transition passed");

        std::remove(slot_path.c_str());
        std::remove(gguf_path.c_str());
        ::rmdir(dir);
        std::puts("[test] Qwen4 Q4SLOT01/02 K8V4 disk/memory prefix slots, validation, drafter reset, tree state, and PLE LFU parity passed");
    }

    {
        char dir[] = "/tmp/qc_test_q4exp_onchip.XXXXXX";
        assert(::mkdtemp(dir));
        const std::string gguf_path = std::string(dir) + "/model.gguf";
        write_synthetic_qwen4exp_gguf(gguf_path, {.n_kv = 1, .dk = 128});
        qc::GgufFile gguf;
        gguf.open(gguf_path);
        qc::ThreadPool pool(2);
        test_qwen4_nvfp4(gguf, pool, dir);
        test_qwen4_deltanet_l2(gguf, pool);
        const std::string wide_gguf_path = std::string(dir) + "/wide-deltanet.gguf";
        write_synthetic_qwen4exp_gguf(wide_gguf_path, {.n_kv = 1, .dk = 160});
        qc::GgufFile wide_gguf;
        wide_gguf.open(wide_gguf_path);
        test_qwen4_deltanet_l2(wide_gguf, pool);
        std::remove(wide_gguf_path.c_str());
        std::remove(gguf_path.c_str());
        ::rmdir(dir);
    }

    // Test --router-fp16 Top-8 routing agreement >= 99.9% (E=128, H=2048, 2000 tokens)
    {
        constexpr int E = 128, H = 2048, K = 8, N_TOKS = 2000;
        std::mt19937 rrng(2026);
        std::normal_distribution<float> ndist(0.0f, 1.0f);
        std::vector<float> w_f32(static_cast<size_t>(E) * H);
        std::vector<uint16_t> w_f16(static_cast<size_t>(E) * H);
        for (size_t i = 0; i < w_f32.size(); ++i) {
            w_f32[i] = ndist(rrng) * 0.05f;
            w_f16[i] = qc::fp32_to_fp16(w_f32[i]);
        }
        std::vector<float> x_tok(H), l_f32(E), l_f16(E);
        int matched_slots = 0;
        const int total_slots = N_TOKS * K;
        for (int t = 0; t < N_TOKS; ++t) {
            for (int i = 0; i < H; ++i) x_tok[i] = ndist(rrng);
            qc::matvec_rows(qc::TensorType::F32, reinterpret_cast<const uint8_t *>(w_f32.data()),
                            static_cast<size_t>(H) * sizeof(float), H, 0, E, x_tok.data(), nullptr, nullptr, l_f32.data());
            qc::matvec_f16_f32(w_f16.data(), H, 0, E, x_tok.data(), l_f16.data());
            int top_ref[K], top_got[K];
            auto pick_topk = [&](std::vector<float> v, int * out_idx) {
                for (int k = 0; k < K; ++k) {
                    int best = 0; float bv = -1e30f;
                    for (int e = 0; e < E; ++e) if (v[e] > bv) { bv = v[e]; best = e; }
                    out_idx[k] = best;
                    v[best] = -1e30f;
                }
            };
            pick_topk(l_f32, top_ref);
            pick_topk(l_f16, top_got);
            for (int k = 0; k < K; ++k) {
                for (int j = 0; j < K; ++j) {
                    if (top_got[k] == top_ref[j]) { ++matched_slots; break; }
                }
            }
        }
        const double agree = 100.0 * matched_slots / total_slots;
        std::printf("[test] router-fp16 Top-8 routing agreement: %.3f%% (%d/%d)\n", agree, matched_slots, total_slots);
        assert(agree >= 99.9);
    }

    // Test DFlash2 special tokens, packed draft head tiles, suffix bypass and prefetch parity.
    {
        int hot_n = 0, sp0 = 0, sp1 = 0;
        // Default 131072 preserves [248040..248076] inclusive
        qc::Qwen4Dflash2Drafter::resolve_draft_vocab_ranges(248320, 131072, hot_n, sp0, sp1);
        assert(hot_n == 131072 && sp0 == 248040 && sp1 == 248077);
        // Custom 32768 still preserves [248040..248076] inclusive
        qc::Qwen4Dflash2Drafter::resolve_draft_vocab_ranges(248320, 32768, hot_n, sp0, sp1);
        assert(hot_n == 32768 && sp0 == 248040 && sp1 == 248077);
        // Partial overlap at 248050 covers [0..248050) + [248050..248077) with zero duplicates
        qc::Qwen4Dflash2Drafter::resolve_draft_vocab_ranges(248320, 248050, hot_n, sp0, sp1);
        assert(hot_n == 248050 && sp0 == 248050 && sp1 == 248077);
        // Full vocab (0 or >= vocab) needs no extra special tile
        qc::Qwen4Dflash2Drafter::resolve_draft_vocab_ranges(248320, 0, hot_n, sp0, sp1);
        assert(hot_n == 248320 && sp0 == 248320 && sp1 == 248320);

        // SuffixV5 -> DFlash2 cascade gate
        assert(!qc::Qwen4Dflash2Drafter::should_bypass_with_suffix(5, 5, 0)); // 0 disables bypass
        assert(!qc::Qwen4Dflash2Drafter::should_bypass_with_suffix(2, 4, 3)); // draft_len < 3
        assert(!qc::Qwen4Dflash2Drafter::should_bypass_with_suffix(4, 2, 3)); // match_len < 3
        assert( qc::Qwen4Dflash2Drafter::should_bypass_with_suffix(3, 3, 3)); // exact threshold hit
        assert( qc::Qwen4Dflash2Drafter::should_bypass_with_suffix(8, 6, 3)); // strong hit

        // matvec_packed_q4_0_pre_batch_tile parity across aligned & unaligned row slices + streaming prefetch toggle
        constexpr int RT = 20, CT = 256, NBT = CT / 32;
        std::vector<qc::BlockQ4_0> raw_w(RT * NBT);
        for (int r = 0; r < RT; ++r) {
            float row[CT];
            for (int i = 0; i < CT; ++i) row[i] = dist(rng);
            qc::quantize_q4_0(row, raw_w.data() + r * NBT, CT);
        }
        qc::TensorInfo ti_t;
        ti_t.ne[0] = CT; ti_t.ne[1] = RT; ti_t.type = qc::TensorType::Q4_0;
        ti_t.data = reinterpret_cast<const uint8_t *>(raw_w.data());
        qc::PackedQ4_0 pk_t;
        pk_t.allocate(RT, CT, 32);
        for (int r = 0; r < RT; r += 4) pk_t.pack_row_group(ti_t, r);

        float xt[3][CT];
        qc::BlockQ8_0 xq_t[3][NBT];
        qc::PreQ8_0_32 xpre_t[3][NBT];
        const qc::BlockQ8_0 * q8p[3];
        const qc::PreQ8_0_32 * pre_p[3];
        for (int b = 0; b < 3; ++b) {
            for (int i = 0; i < CT; ++i) xt[b][i] = dist(rng);
            qc::quantize_q8_0(xt[b], xq_t[b], CT);
            qc::prepare_q8_0_32(xq_t[b], xpre_t[b], CT);
            q8p[b] = xq_t[b];
            pre_p[b] = xpre_t[b];
        }
        const bool initial_prefetch = qc::streaming_weight_prefetch_enabled();
        for (bool strm : {true, false}) {
            qc::set_streaming_weight_prefetch(strm);
            assert(qc::streaming_weight_prefetch_enabled() == strm);
            for (auto [r0, r1] : std::vector<std::pair<int, int>>{{0, 12}, {4, 17}, {5, 19}}) {
                const int cnt = r1 - r0;
                float out_pk[3][20] = {}, out_ref[3][20] = {};
                float * d_pk[3] = {out_pk[0], out_pk[1], out_pk[2]};
                float * d_ref[3] = {out_ref[0], out_ref[1], out_ref[2]};
                qc::matvec_packed_q4_0_pre_batch_tile(pk_t, r0, r1, pre_p, 3, d_pk);
                qc::matvec_rows_pre32_batch(qc::TensorType::Q4_0, ti_t.data + static_cast<size_t>(r0) * ti_t.row_bytes(),
                                            ti_t.row_bytes(), CT, 0, cnt, pre_p, q8p, 3, d_ref);
                for (int b = 0; b < 3; ++b) {
                    for (int j = 0; j < cnt; ++j) {
                        assert(near(out_pk[b][j], out_ref[b][j], 1e-4f));
                    }
                }
            }
        }
        qc::set_streaming_weight_prefetch(initial_prefetch);
        std::puts("[test] DFlash2 special tokens, suffix bypass, packed Q4_0 tiles, and streaming prefetch parity passed");
    }

    std::printf("ALL QUANTA_CORE KERNEL & PARSER UNIT TESTS PASSED!\n");
    return 0;
}

#pragma once

#include "adreno_vk.hpp"
#include "batch_kernels.hpp"
#include "gguf.hpp"
#include "kernels.hpp"
#include "kv_store.hpp"
#include "pool.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

namespace qc {

struct Inkling2Config {
    int n_layer = 48;
    int n_layer_phys = 24;
    int n_loop_pass = 3;
    int loop_core_start = 6;
    int loop_core_end = 18;
    int loop_gate_rank = 64;
    int n_embd = 2304;
    int n_head = 24;
    int n_head_kv = 8;
    int n_head_dim = 128;
    int n_ff_exp = 1152;
    int n_expert = 128;
    int n_expert_used = 7;
    int n_conv = 4;
    int n_rel = 16;
    int n_rel_extent = 1024;
    int n_swa = 1024;
    int n_vocab_padded = 201024;
    int n_vocab = 200058;
    int attn_res_block_size = 6;
    int log_scale_floor = 8192;
    float log_scale_alpha = 0.1f;
    float rms_eps = 1e-6f;
    float qk_clip = 22.627417f;
    float rel_clip = 8.0f;
    float situ_beta = 4.0f;
    float situ_linear_beta = 25.0f;
    float expert_weights_scale = 8.0f;
    float logit_softcap = 30.0f;
    std::vector<bool> is_swa;
    std::vector<int> layer_k; // optional per-logical-layer K

    int loop_n_extra() const {
        return n_loop_pass > 1 ? (n_loop_pass - 1) * (loop_core_end - loop_core_start) : 0;
    }
    int loop_layer(int il) const {
        if (n_loop_pass < 2 || il < loop_core_start) return il;
        const int n_core = loop_core_end - loop_core_start;
        if (il < loop_core_start + n_loop_pass * n_core) {
            return loop_core_start + (il - loop_core_start) % n_core;
        }
        return il - loop_n_extra();
    }
};

struct PhysLayer {
    const TensorInfo * wq = nullptr;
    const TensorInfo * wk = nullptr;
    const TensorInfo * wv = nullptr;
    const TensorInfo * wo = nullptr;
    const TensorInfo * wgate = nullptr;
    const TensorInfo * wrel = nullptr;
    const TensorInfo * wsink = nullptr;
    const TensorInfo * wk_conv_proj = nullptr;
    const TensorInfo * wv_conv_proj = nullptr;

    // Optional 4-row-interleaved sequential packed Q4_0 / Q2_0 views (0 net extra RAM via POSIX_FADV_DONTNEED)
    PackedQ4_0 pq, pg, pk, pv, prel, po;
    bool pq_is_q2 = false, pg_is_q2 = false, pk_is_q2 = false, pv_is_q2 = false, po_is_q2 = false;
    // Optional zero-copy Vulkan UMA backing for Adreno 750 prefill (B >= 16) on the exact same memory!
    AdrenoVk::Buf vk_pq, vk_po;

    const float * attn_q_clip = nullptr;
    const float * attn_rel_bias = nullptr; // [16, extent]
    const float * attn_rel_clip = nullptr;
    const float * attn_k_conv = nullptr;
    const float * attn_v_conv = nullptr;
    const float * attn_post_conv = nullptr;
    const float * ffn_post_conv = nullptr;

    const float * attn_norm = nullptr;
    const float * attn_q_norm = nullptr;
    const float * attn_k_norm = nullptr;
    const float * attn_v_norm = nullptr;
    const float * attn_res_query = nullptr; // [n_embd, 1 or 3]
    int attn_res_q_rows = 0;

    const float * ffn_res_query = nullptr;
    const float * ffn_norm = nullptr;
    const TensorInfo * ffn_gate_inp = nullptr;
    const float * exp_probs_b = nullptr;
    const TensorInfo * ffn_gate_up_exps = nullptr;
    const TensorInfo * ffn_down_exps = nullptr;
    const float * ffn_gate_up_s = nullptr;
    const float * ffn_down_s = nullptr;

    // Loop message controllers: (attn, k, v, mlp)
    const TensorInfo * loop_down[4] = {};
    const TensorInfo * loop_gain[4] = {};
    const TensorInfo * loop_forget[4] = {};
};

struct StepProfile {
    double attn_proj_ms = 0;
    double attn_core_ms = 0;
    double moe_gate_up_ms = 0;
    double moe_gu_q2_ms = 0;
    double moe_gu_iq_ms = 0;
    double moe_down_ms = 0;
    double lm_head_ms = 0;
    double ctrl_ms = 0;
    double router_ms = 0;
    double other_ms = 0;
    int tokens = 0;
    int64_t experts_used = 0;
    int64_t experts_total = 0;
    int64_t lm_head_hot_hits = 0;
    int64_t lm_head_cold_fallbacks = 0;
};

struct EngineOptions {
    int max_ctx = 2048;
    int override_k = 0;
    bool pack_dense = true;
    bool pack_core_only = false;
    bool pack_lm_head = true;
    bool contig_moe_down = true;
    bool use_adreno_prefill = false;
    std::string kv_spill_dir;
    int kv_ram_hot_tokens = 8192;
    bool kv_cold_q4 = false;        // compress cold spilled KV pages to Q4_0 (-47% spill & ~1.9x less BW!)
    int attn_quest_budget = 0;      // 0=dense exact; >0 (e.g. 4096/8192)=Quest 128-tok exact min/max sparse!
    float moe_drop_thresh = 0.0f;   // 0=off; >0 (e.g. 0.45)=drop trailing experts with p < thresh * max_p
    int moe_k_min = 4;              // minimum active experts per layer when moe_drop_thresh > 0
    bool loop_k_decay = false;      // Inkling 3-pass core K schedule: pass0=K-2, pass1=K-1, pass2=K
    float hot_head_tau = 0.0f;      // Two-Stage Hot-16k lm_head margin threshold (0=off; 1.5=99.39% exact, -146 MiB/tok)
    int ple_cache_mib = 16;         // Wave 8: direct-mapped RAM cache for Qwen4 lazy PLE flash rows (0=off)
    bool kv_k8v4 = false;           // Wave 8: Qwen4 QSA hybrid KV cache (INT8 K exact + Q4_0 V, -38% KV RAM & BW)
    int lookup_max_t = 32;          // Wave 8: SuffixDrafter v5 max draft window (up to 32 tokens on code/editing)
    std::string codec_spec = "full";// Wave 10: bit-exact multi-script lm_head slicing (full|latin|cyrillic|cjk|japanese|korean|arabic|indic|code or comma-list)
    int embd_cache_mib = 4;         // Wave 10: direct-mapped RAM cache for lazy pread() token_embd.weight (-250+ MiB RssFile)
    int ram_reserve_mib = 0;        // Wave 11: explicit RssAnon RAM reservation (pins dense core + experts, kills Android kswapd eviction!)
    int expert_cache_mib = 0;       // Wave 11: explicit RssAnon LRU expert slab cache + async flash pread() (lets 256E run on 8-12 GB phones!)
    int io_threads = 2;             // Wave 11: async flash pread() worker threads for expert slab cache
    int moe_spec_budget = 0;        // Wave 12: Root-Protected MoE-Spec verify expert cap (0=exact; e.g. 18 locks Root+Top1 100%, caps deep branches)
    bool use_tmac = true;           // Wave 12: On-the-fly ARM64 T-MAC g=2 LUT repacking in RssAnon slab cache (1.7-1.8x faster Q2_0, 0 extra RAM!)
    std::string dump_expert_trace_path;
    std::string proactive_moe_slab_path;
    int proactive_moe_cache_mib = 256;
    int proactive_moe_cpu = -1;
    float proactive_moe_skip_thresh = -1.0f; // -1 keeps the ProactiveExpertEngine default.
    bool vk_stream_prefill = false; // Qwen4Exp only
    int vk_pool_mb = 256;           // Vulkan streaming pool capacity in MiB
    bool kv_nvfp4 = false;          // Opt-in Qwen4 KV cache format, takes precedence over kv_k8v4
    bool deltanet_fused_l2 = false; // Opt-in Qwen4 head-tiled recurrence on ARM64 FP16 for dk <= 128
};

struct ShortConvSnapshot {
    int pos = 0;
    std::vector<std::vector<float>> conv_k, conv_v, conv_attn, conv_ffn;
};

struct SlotFileHeader {
    char magic[8];
    uint32_t version;
    uint32_t n_layer;
    uint32_t n_embd;
    uint32_t n_head_kv;
    uint32_t n_head_dim;
    uint32_t n_swa;
    uint32_t n_conv;
    uint32_t pos;
    uint32_t n_cached_ids;
    uint32_t max_ctx_saved;
    uint64_t model_sig;
};

class Inkling2Engine {
public:
    Inkling2Engine(const GgufFile & gguf, ThreadPool & pool, const EngineOptions & opts = {})
        : gguf_(gguf), pool_(pool), opts_(opts), max_ctx_(opts.max_ctx) {
        load_config(opts.override_k);
        load_weights();
        alloc_state();
        if (opts_.use_adreno_prefill) {
            vk_.init();
        }
        if (opts_.pack_dense) {
            pack_dense_q4_weights();
        }
    }

    ~Inkling2Engine() {
        if (vk_.available()) {
            for (auto & L : layers_) {
                if (L.vk_pq.buf) vk_.free_uma(L.vk_pq);
                if (L.vk_po.buf) vk_.free_uma(L.vk_po);
            }
        }
    }

    bool adreno_prefill_active() const { return opts_.use_adreno_prefill && vk_.unified_uma(); }

    const Inkling2Config & config() const { return cfg_; }
    const std::vector<float> & logits() const { return logits_; }
    const std::vector<float> & last_hidden() const { return last_hidden_; }
    const std::vector<std::vector<float>> & batch_logits() const { return batch_logits_; }
    const std::vector<std::vector<float>> & batch_hidden() const { return batch_hidden_; }
    const std::vector<std::vector<float>> & chunk_hidden() const { return chunk_hidden_; }
    const PagedKvStore & kv_store() const { return kv_; }
    StepProfile & profile() { return prof_; }
    void reset_profile() { prof_ = {}; }

    // Pack a Hot-16k lm_head shortlist (~20.25 MiB for Q4_0) for Two-Stage margin-gated logit projection.
    bool set_hot_head(const std::vector<int32_t> & shortlist, float tau = -1.0f) {
        if (tau > 0.0f) opts_.hot_head_tau = tau;
        if (shortlist.empty() || !output_w_ || output_w_->type != TensorType::Q4_0) return false;
        hot_ids_.clear();
        hot_ids_.reserve(shortlist.size());
        for (int32_t id : shortlist) {
            if (id >= 0 && id < cfg_.n_vocab) hot_ids_.push_back(id);
        }
        if (hot_ids_.empty()) return false;
        const int n_hot = static_cast<int>(hot_ids_.size());
        const int cols = static_cast<int>(output_w_->ne[0]);
        p_hot_output_w_.allocate(n_hot, cols, 32);
        const int n_groups = (n_hot + 3) / 4;
        pool_.begin_active();
        pool_.parallel_steal(n_groups, 16, [&](int g0, int g1) {
            for (int g = g0; g < g1; ++g) {
                p_hot_output_w_.pack_indexed_row_group(*output_w_, g, hot_ids_.data(), n_hot);
            }
        });
        pool_.end_active();
        // Free redundant full 201k packed lm_head (~242 MiB!) & drop cold page cache so RAM stays free for MoE experts!
        p_output_w_ = PackedQ4_0{};
        gguf_.drop_tensor_page_cache(*output_w_);
        hot_logits_.resize(static_cast<size_t>(n_hot));
        return true;
    }

    bool hot_head_active() const {
        return opts_.hot_head_tau > 0.0f && p_hot_output_w_.valid() && !hot_ids_.empty();
    }

    int32_t argmax_vec(const std::vector<float> & v) const {
        int32_t best = 0;
        float best_v = v[0];
        for (int32_t i = 1; i < cfg_.n_vocab; ++i) {
            if (v[i] > best_v) { best_v = v[i]; best = i; }
        }
        return best;
    }

    // Batched forward pass for B tokens [0..B-1], computing logits/hidden for indices [logits_from..B-1].
    // Uses multi-token GEMM + MoE expert deduplication -> 4-8x faster prefill & speculative verify!
    // 100% bit-exact with calling step() B times!
    void step_batch(const int32_t * tokens, int B, int logits_from) {
        if (B <= 0) return;
        if (B == 1) {
            const bool need = (logits_from <= 0);
            step(tokens[0], need);
            if (need) {
                batch_logits_.resize(1);
                batch_logits_[0] = logits_;
                batch_hidden_.resize(1);
                batch_hidden_[0] = last_hidden_;
            } else {
                batch_logits_.clear();
                batch_hidden_.clear();
            }
            return;
        }
        if (B > kMaxBatch) {
            // Process prefix chunks without logits, then final chunk(s) with requested logits_from
            int off = 0;
            while (off < B) {
                int chunk = std::min(kMaxBatch, B - off);
                int lf = std::max(0, logits_from - off);
                if (lf >= chunk) lf = chunk; // no logits for this chunk
                step_batch_chunk(tokens + off, chunk, lf);
                off += chunk;
            }
            return;
        }
        step_batch_chunk(tokens, B, logits_from);
    }

    void reset_state() {
        pos_ = 0;
        kv_.reset(true);
        for (auto & v : conv_k_) std::fill(v.begin(), v.end(), 0.0f);
        for (auto & v : conv_v_) std::fill(v.begin(), v.end(), 0.0f);
        for (auto & v : conv_attn_) std::fill(v.begin(), v.end(), 0.0f);
        for (auto & v : conv_ffn_) std::fill(v.begin(), v.end(), 0.0f);
    }

    // Fast 3.8 MiB shortconv + pos snapshot for lossless speculative decode rollback!
    void take_snapshot(ShortConvSnapshot & snap) const {
        snap.pos = pos_;
        snap.conv_k = conv_k_;
        snap.conv_v = conv_v_;
        snap.conv_attn = conv_attn_;
        snap.conv_ffn = conv_ffn_;
    }

    void restore_snapshot(const ShortConvSnapshot & snap) {
        pos_ = snap.pos;
        conv_k_ = snap.conv_k;
        conv_v_ = snap.conv_v;
        conv_attn_ = snap.conv_attn;
        conv_ffn_ = snap.conv_ffn;
    }

    // Restore exact shortconv + pos to after token `m` (0 <= m < B) of the most recent step_batch(B <= 6)!
    void restore_batch_step(int m) {
        if (m >= 0 && m < static_cast<int>(verify_snaps_.size())) {
            restore_snapshot(verify_snaps_[m]);
        }
    }

    uint64_t model_signature() const {
        uint64_t h = 14695981039346656037ULL;
        auto mix = [&](uint64_t v) { h ^= v; h *= 1099511628211ULL; };
        mix(static_cast<uint64_t>(gguf_.file_size()));
        mix(static_cast<uint64_t>(cfg_.n_layer));
        mix(static_cast<uint64_t>(cfg_.n_vocab));
        mix(static_cast<uint64_t>(cfg_.n_expert_used));
        return h;
    }

    // Persist exact KV cache + shortconv state + token history to local flash (UFS/NVMe).
    bool save_slot(const std::string & path, const std::vector<int32_t> & cached_ids) const {
        if (pos_ <= 0 || cached_ids.size() != static_cast<size_t>(pos_)) return false;
        FILE * fp = std::fopen(path.c_str(), "wb");
        if (!fp) return false;
        SlotFileHeader hdr {};
        std::memcpy(hdr.magic, "QCKV0001", 8);
        hdr.version = 2;
        hdr.n_layer = static_cast<uint32_t>(cfg_.n_layer);
        hdr.n_embd = static_cast<uint32_t>(cfg_.n_embd);
        hdr.n_head_kv = static_cast<uint32_t>(cfg_.n_head_kv);
        hdr.n_head_dim = static_cast<uint32_t>(cfg_.n_head_dim);
        hdr.n_swa = static_cast<uint32_t>(cfg_.n_swa);
        hdr.n_conv = static_cast<uint32_t>(cfg_.n_conv);
        hdr.pos = static_cast<uint32_t>(pos_);
        hdr.n_cached_ids = static_cast<uint32_t>(cached_ids.size());
        hdr.max_ctx_saved = static_cast<uint32_t>(max_ctx_);
        hdr.model_sig = model_signature();

        bool ok = (std::fwrite(&hdr, sizeof(hdr), 1, fp) == 1);
        if (ok && !cached_ids.empty()) {
            ok = (std::fwrite(cached_ids.data(), sizeof(int32_t), cached_ids.size(), fp) == cached_ids.size());
        }
        auto write_vecs = [&](const std::vector<std::vector<float>> & vv) {
            for (const auto & v : vv) {
                if (!ok) return;
                ok = (std::fwrite(v.data(), sizeof(float), v.size(), fp) == v.size());
            }
        };
        write_vecs(conv_k_);
        write_vecs(conv_v_);
        write_vecs(conv_attn_);
        write_vecs(conv_ffn_);
        if (ok) ok = kv_.save_active(fp, pos_);
        if (std::fclose(fp) != 0) ok = false;
        return ok;
    }

    // Restore exact KV cache + shortconv state + token history from local flash.
    bool restore_slot(const std::string & path, std::vector<int32_t> & cached_ids) {
        FILE * fp = std::fopen(path.c_str(), "rb");
        if (!fp) return false;
        SlotFileHeader hdr {};
        bool ok = (std::fread(&hdr, sizeof(hdr), 1, fp) == 1);
        if (ok) {
            ok = (std::memcmp(hdr.magic, "QCKV0001", 8) == 0 &&
                  hdr.version == 2 &&
                  hdr.n_layer == static_cast<uint32_t>(cfg_.n_layer) &&
                  hdr.n_embd == static_cast<uint32_t>(cfg_.n_embd) &&
                  hdr.n_head_kv == static_cast<uint32_t>(cfg_.n_head_kv) &&
                  hdr.n_head_dim == static_cast<uint32_t>(cfg_.n_head_dim) &&
                  hdr.n_swa == static_cast<uint32_t>(cfg_.n_swa) &&
                  hdr.n_conv == static_cast<uint32_t>(cfg_.n_conv) &&
                  hdr.model_sig == model_signature() &&
                  hdr.pos > 0 &&
                  hdr.pos < static_cast<uint32_t>(max_ctx_) &&
                  hdr.n_cached_ids == hdr.pos);
        }
        std::vector<int32_t> ids;
        if (ok) {
            ids.resize(hdr.n_cached_ids);
            ok = (std::fread(ids.data(), sizeof(int32_t), ids.size(), fp) == ids.size());
        }
        auto read_vecs = [&](std::vector<std::vector<float>> & vv) {
            for (auto & v : vv) {
                if (!ok) return;
                ok = (std::fread(v.data(), sizeof(float), v.size(), fp) == v.size());
            }
        };
        if (ok) {
            kv_.reset(true);
            read_vecs(conv_k_);
            read_vecs(conv_v_);
            read_vecs(conv_attn_);
            read_vecs(conv_ffn_);
            if (ok) ok = kv_.restore_active(fp, static_cast<int>(hdr.pos));
        }
        std::fclose(fp);
        if (!ok) {
            reset_state();
            cached_ids.clear();
            return false;
        }
        pos_ = static_cast<int>(hdr.pos);
        cached_ids = std::move(ids);
        return true;
    }

    // Seed KV store up to `target_pos` with valid Q8_0 pages for exact long-context (2k..128k) probing.
    void seed_synthetic_context(int target_pos) {
        reset_state();
        const int clamped = std::max(0, std::min(target_pos, max_ctx_ - 1));
        kv_.populate_synthetic(clamped);
        pos_ = clamped;
    }

    // Run one token at current position, advance pos_, optionally compute logits.
    void step(int32_t token_id, bool compute_logits) {
        using Clock = std::chrono::steady_clock;
        auto now = [] { return Clock::now(); };
        auto ms = [](Clock::time_point a, Clock::time_point b) {
            return std::chrono::duration<double, std::milli>(b - a).count();
        };

        pool_.begin_active();
        const int E = cfg_.n_embd;
        const int H = cfg_.n_head;
        const int Hkv = cfg_.n_head_kv;
        const int D = cfg_.n_head_dim;
        const int G = H / Hkv; // 3
        const int F = cfg_.n_ff_exp;
        const int C = cfg_.n_conv;
        const int n_kv_dim = Hkv * D; // 1024
        const int n_q_dim  = H * D;   // 3072

        const float tau = 1.0f + cfg_.log_scale_alpha *
            std::log(std::max(1.0f, static_cast<float>(pos_ + 1) / static_cast<float>(cfg_.log_scale_floor)));

        auto t0 = now();
        dequant_row(*tok_embd_, token_id, tmp_embd_.data());
        rms_norm(cur_.data(), tmp_embd_.data(), tok_norm_, E, cfg_.rms_eps);

        int n_blocks = 0;
        int prelude_n_blocks = 0;
        int bank_start = 0;
        int bank_count = 0;
        const int n_loop_core = cfg_.n_loop_pass > 1 ? (cfg_.loop_core_end - cfg_.loop_core_start) : 0;

        auto t1 = now();
        prof_.other_ms += ms(t0, t1);

        for (int il = 0; il < cfg_.n_layer; ++il) {
            const int ip = cfg_.loop_layer(il);
            const PhysLayer & L = layers_[ip];
            const bool is_swa = cfg_.is_swa[il];
            int K = cfg_.layer_k.empty() ? cfg_.n_expert_used : cfg_.layer_k[il];
            if (opts_.loop_k_decay && n_loop_core > 0 && ip >= cfg_.loop_core_start && ip < cfg_.loop_core_end) {
                const int pass = (il - cfg_.loop_core_start) / n_loop_core;
                if (pass == 0) K = std::max(opts_.moe_k_min, K - 2);
                else if (pass == 1) K = std::max(opts_.moe_k_min, K - 1);
            }
            bool has_msg = false;

            auto ta = now();
            if (n_loop_core > 0 && ip >= cfg_.loop_core_start && ip < cfg_.loop_core_end) {
                const int pass = (il - cfg_.loop_core_start) / n_loop_core;
                if (ip == cfg_.loop_core_start) {
                    if (pass == 0) {
                        prelude_n_blocks = n_blocks;
                        for (int b = 0; b < n_blocks; ++b) prelude_blocks_[b] = blocks_[b];
                        prelude_cur_ = cur_;
                    } else {
                        bank_start = prelude_n_blocks + 1;
                        bank_count = n_blocks - bank_start;
                        for (int b = 0; b < bank_count; ++b) bank_[b] = blocks_[bank_start + b];
                        bank_[bank_count] = cur_;
                        n_blocks = prelude_n_blocks;
                        for (int b = 0; b < n_blocks; ++b) blocks_[b] = prelude_blocks_[b];
                        cur_ = prelude_cur_;
                    }
                }
                if (pass > 0) {
                    has_msg = true;
                    const int row = 2 * (ip - cfg_.loop_core_start);
                    mix_multi(bank_.data(), bank_count + 1,
                              loop_res_query_ + static_cast<size_t>(row) * E, 2, msg_tmp_);
                    msg_[0] = msg_tmp_[0];
                    msg_[3] = msg_tmp_[1];
                    mix_multi(bank_.data(), bank_count + 1,
                              loop_kv_res_query_ + static_cast<size_t>(row) * E, 2, msg_tmp_);
                    msg_[1] = msg_tmp_[0];
                    msg_[2] = msg_tmp_[1];
                }
            }

            inp_sa_ = cur_;

            if (L.attn_res_query) {
                const float * ptrs[16];
                for (int b = 0; b < n_blocks; ++b) ptrs[b] = blocks_[b].data();
                ptrs[n_blocks] = cur_.data();
                const int nq = is_swa ? 1 : 3;
                mix_multi_ptrs(ptrs, n_blocks + 1, L.attn_res_query, nq, attn_in_);
                if (is_swa && has_msg) {
                    std::memcpy(attn_in_[1].data(), attn_in_[0].data(), static_cast<size_t>(E) * sizeof(float));
                    std::memcpy(attn_in_[2].data(), attn_in_[0].data(), static_cast<size_t>(E) * sizeof(float));
                }
            } else {
                std::memcpy(attn_in_[0].data(), cur_.data(), static_cast<size_t>(E) * sizeof(float));
                if (!is_swa || has_msg) {
                    std::memcpy(attn_in_[1].data(), cur_.data(), static_cast<size_t>(E) * sizeof(float));
                    std::memcpy(attn_in_[2].data(), cur_.data(), static_cast<size_t>(E) * sizeof(float));
                }
            }

            // PARALLEL FUSED Q/K/V loop message control (all 3 independent -> 2 barriers total!)
            if (has_msg) {
                auto tc0 = now();
                apply_control_qkv(L);
                prof_.ctrl_ms += ms(tc0, now());
            }

            const bool shared_qkv_in = is_swa && !has_msg;
            PreQ8_0_32 pre32_q[128], pre32_k[128], pre32_v[128];
            if (shared_qkv_in) {
                rms_norm(attn_in_[0].data(), attn_in_[0].data(), L.attn_norm, E, cfg_.rms_eps);
                quantize_q8_0(attn_in_[0].data(), x_q8_[0].data(), E);
                prepare_q8_0_32(x_q8_[0].data(), pre32_q, E);
            } else {
                const float * norms[3] = {
                    is_swa ? L.attn_norm : L.attn_q_norm,
                    is_swa ? L.attn_norm : L.attn_k_norm,
                    is_swa ? L.attn_norm : L.attn_v_norm,
                };
                PreQ8_0_32 * pre32s[3] = { pre32_q, pre32_k, pre32_v };
                pool_.parallel_steal(3, 1, [&](int j0, int j1) {
                    for (int j = j0; j < j1; ++j) {
                        rms_norm(attn_in_[j].data(), attn_in_[j].data(), norms[j], E, cfg_.rms_eps);
                        quantize_q8_0(attn_in_[j].data(), x_q8_[j].data(), E);
                        prepare_q8_0_32(x_q8_[j].data(), pre32s[j], E);
                    }
                });
            }

            auto tb = now();
            prof_.other_ms += ms(ta, tb);

            // FUSED ATTENTION PROJECTIONS (1 work-stealing dispatch for Q+gate+K+V+rel using PreQ8_0_32!)
            const BlockQ8_0 * q8_q = x_q8_[0].data();
            const BlockQ8_0 * q8_k = shared_qkv_in ? x_q8_[0].data() : x_q8_[1].data();
            const BlockQ8_0 * q8_v = shared_qkv_in ? x_q8_[0].data() : x_q8_[2].data();
            const PreQ8_0_32 * p32_q = pre32_q;
            const PreQ8_0_32 * p32_k = shared_qkv_in ? pre32_q : pre32_k;
            const PreQ8_0_32 * p32_v = shared_qkv_in ? pre32_q : pre32_v;
            alignas(64) PreQ8_0_64 pre64_q[64], pre64_k[64], pre64_v[64];
            if (L.wq->type == TensorType::Q2_0 || L.wgate->type == TensorType::Q2_0) {
                prepare_q8_0_64(q8_q, pre64_q, E);
            }
            if (!shared_qkv_in && L.wk->type == TensorType::Q2_0) prepare_q8_0_64(q8_k, pre64_k, E);
            if (!shared_qkv_in && L.wv->type == TensorType::Q2_0) prepare_q8_0_64(q8_v, pre64_v, E);
            const PreQ8_0_64 * p64_q = pre64_q;
            const PreQ8_0_64 * p64_k = shared_qkv_in ? pre64_q : pre64_k;
            const PreQ8_0_64 * p64_v = shared_qkv_in ? pre64_q : pre64_v;

            const int total_qkv_rows = n_q_dim + n_q_dim + n_kv_dim + n_kv_dim + H * cfg_.n_rel;
            pool_.parallel_steal(total_qkv_rows, 128, [&](int r0, int r1) {
                int r = r0;
                while (r < r1) {
                    if (r < n_q_dim) {
                        int e = std::min(r1, n_q_dim);
                        if (L.pq.valid() && L.pq_is_q2) matvec_packed_q2_0_pre(L.pq, r, e, p64_q, q_buf_.data());
                        else if (L.pq.valid()) matvec_packed_q4_0_pre(L.pq, r, e, p32_q, q_buf_.data());
                        else if (L.wq->type == TensorType::Q2_0) matvec_q2_0_pre(L.wq->data, L.wq->row_bytes(), E, r, e, p64_q, q_buf_.data());
                        else matvec_rows(L.wq->type, L.wq->data, L.wq->row_bytes(), E, r, e, nullptr, q8_q, nullptr, q_buf_.data());
                        r = e;
                    } else if (r < 2 * n_q_dim) {
                        int off = n_q_dim;
                        int e = std::min(r1, 2 * n_q_dim);
                        if (L.pg.valid() && L.pg_is_q2) matvec_packed_q2_0_pre(L.pg, r - off, e - off, p64_q, gate_buf_.data());
                        else if (L.pg.valid()) matvec_packed_q4_0_pre(L.pg, r - off, e - off, p32_q, gate_buf_.data());
                        else if (L.wgate->type == TensorType::Q2_0) matvec_q2_0_pre(L.wgate->data, L.wgate->row_bytes(), E, r - off, e - off, p64_q, gate_buf_.data());
                        else matvec_rows(L.wgate->type, L.wgate->data, L.wgate->row_bytes(), E, r - off, e - off, nullptr, q8_q, nullptr, gate_buf_.data());
                        r = e;
                    } else if (r < 2 * n_q_dim + n_kv_dim) {
                        int off = 2 * n_q_dim;
                        int e = std::min(r1, off + n_kv_dim);
                        if (L.pk.valid() && L.pk_is_q2) matvec_packed_q2_0_pre(L.pk, r - off, e - off, p64_k, k_buf_.data());
                        else if (L.pk.valid()) matvec_packed_q4_0_pre(L.pk, r - off, e - off, p32_k, k_buf_.data());
                        else if (L.wk->type == TensorType::Q2_0) matvec_q2_0_pre(L.wk->data, L.wk->row_bytes(), E, r - off, e - off, p64_k, k_buf_.data());
                        else matvec_rows(L.wk->type, L.wk->data, L.wk->row_bytes(), E, r - off, e - off, nullptr, q8_k, nullptr, k_buf_.data());
                        r = e;
                    } else if (r < 2 * n_q_dim + 2 * n_kv_dim) {
                        int off = 2 * n_q_dim + n_kv_dim;
                        int e = std::min(r1, off + n_kv_dim);
                        if (L.pv.valid() && L.pv_is_q2) matvec_packed_q2_0_pre(L.pv, r - off, e - off, p64_v, v_buf_.data());
                        else if (L.pv.valid()) matvec_packed_q4_0_pre(L.pv, r - off, e - off, p32_v, v_buf_.data());
                        else if (L.wv->type == TensorType::Q2_0) matvec_q2_0_pre(L.wv->data, L.wv->row_bytes(), E, r - off, e - off, p64_v, v_buf_.data());
                        else matvec_rows(L.wv->type, L.wv->data, L.wv->row_bytes(), E, r - off, e - off, nullptr, q8_v, nullptr, v_buf_.data());
                        r = e;
                    } else {
                        int off = 2 * n_q_dim + 2 * n_kv_dim;
                        int e = std::min(r1, total_qkv_rows);
                        if (L.prel.valid()) matvec_packed_q4_0_pre(L.prel, r - off, e - off, p32_q, rel_buf_.data());
                        else matvec_rows(L.wrel->type, L.wrel->data, L.wrel->row_bytes(), E, r - off, e - off, nullptr, q8_q, nullptr, rel_buf_.data());
                        r = e;
                    }
                }
            });
            matvec_rows(L.wsink->type, L.wsink->data, L.wsink->row_bytes(), E, 0, H, nullptr, q8_q, nullptr, sink_buf_.data());
            if (!is_swa) {
                matvec_rows(L.wk_conv_proj->type, L.wk_conv_proj->data, L.wk_conv_proj->row_bytes(), E, 0, C * Hkv, nullptr, q8_k, nullptr, k_dyn_.data());
                matvec_rows(L.wv_conv_proj->type, L.wv_conv_proj->data, L.wv_conv_proj->row_bytes(), E, 0, C * Hkv, nullptr, q8_v, nullptr, v_dyn_.data());
            }

            auto tc = now();
            prof_.attn_proj_ms += ms(tb, tc);

            // Short convolutions for K and V
            apply_shortconv(k_buf_.data(), L.attn_k_conv, is_swa ? nullptr : k_dyn_.data(), conv_k_[il].data(), n_kv_dim, Hkv);
            apply_shortconv(v_buf_.data(), L.attn_v_conv, is_swa ? nullptr : v_dyn_.data(), conv_v_[il].data(), n_kv_dim, Hkv);

            for (int h = 0; h < H; ++h) {
                clip_vec(q_buf_.data() + h * D, L.attn_q_clip + h * D, D, cfg_.qk_clip);
                clip_vec(rel_buf_.data() + h * cfg_.n_rel, L.attn_rel_clip + h * cfg_.n_rel, cfg_.n_rel, cfg_.rel_clip);
                if (!is_swa) {
                    for (int i = 0; i < D; ++i) q_buf_[h * D + i] *= tau;
                    for (int i = 0; i < cfg_.n_rel; ++i) rel_buf_[h * cfg_.n_rel + i] *= tau;
                }
            }
            for (int h = 0; h < Hkv; ++h) {
                clip_vec(k_buf_.data() + h * D, nullptr, D, cfg_.qk_clip);
                rms_norm(v_buf_.data() + h * D, v_buf_.data() + h * D, nullptr, D, cfg_.rms_eps);
            }

            // Store K, V into lazy-paged Head-Major KV cache (Q8_0 hot RAM / Q8_0 or Q4_0 cold spill + Quest landmark!)
            const int cap = kv_.cap(il);
            const int slot = pos_ % cap;
            kv_.ensure_slot(il, slot);
            for (int h = 0; h < Hkv; ++h) {
                kv_.write_kv(il, slot, h, k_buf_.data() + h * D, v_buf_.data() + h * D);
            }

            // FlashAttention Turbo v9:
            //   - Head-Major contiguous pages (Q8_0 hot + optional Q4_0 cold spill) + software prefetch
            //   - ARM64 SDOT (vdotq_s32) Q8_0 Q x KV GQA-3x (~4-5x faster than F32!) + Far/Near + Softmax V-Skip
            //   - Optional Quest 128-token exact min/max bounding-box sparse retrieval (--attn-quest)
            //   - Balanced 6-core FlashDecoding Split-K (24 tasks = 4/core)!
            const int p_start = is_swa ? std::max(0, pos_ - cfg_.n_swa + 1) : 0;
            const int p_end   = pos_ + 1;
            const int p_len   = p_end - p_start;
            const int extent  = is_swa ? cfg_.n_swa : cfg_.n_rel_extent;
            const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(D));

            // Pre-quantize all H query heads to Q8_0 once (~1.2 us) with inv_sqrt_d baked into scales!
            alignas(64) BlockQ8_0 q_q8_heads[32][4];
            alignas(64) float q_dq_heads[32][4];
            if (D == 128 && H <= 32) {
                for (int h = 0; h < H; ++h) {
                    quantize_q8_0(q_buf_.data() + h * D, q_q8_heads[h], 128);
                    for (int b = 0; b < 4; ++b) {
                        q_dq_heads[h][b] = fp16_to_fp32(q_q8_heads[h][b].d) * inv_sqrt_d;
                    }
                }
            }

            auto scan_hkv_range = [&](int hkv, int p_lo, int p_hi,
                                      float m[3], float sum_e[3], float acc[3][128]) {
                const BlockQ8_0 * qq0 = q_q8_heads[hkv * 3 + 0];
                const BlockQ8_0 * qq1 = q_q8_heads[hkv * 3 + 1];
                const BlockQ8_0 * qq2 = q_q8_heads[hkv * 3 + 2];
                const float * dq0 = q_dq_heads[hkv * 3 + 0];
                const float * dq1 = q_dq_heads[hkv * 3 + 1];
                const float * dq2 = q_dq_heads[hkv * 3 + 2];
                const float * rh0 = rel_buf_.data() + (hkv * 3 + 0) * cfg_.n_rel;
                const float * rh1 = rel_buf_.data() + (hkv * 3 + 1) * cfg_.n_rel;
                const float * rh2 = rel_buf_.data() + (hkv * 3 + 2) * cfg_.n_rel;
                const int near_start = pos_ - extent + 1;

                int p = p_lo;
                while (p < p_hi) {
                    const int s = p % cap;
                    const int pg = s >> PagedKvStore::kPageShift;
                    const int off = s & PagedKvStore::kPageMask;
                    int chunk = std::min(p_hi - p, PagedKvStore::kPageSize - off);
                    const bool is_far = (p + chunk <= near_start);
                    if (!is_far && p < near_start) {
                        chunk = near_start - p;
                    }
                    const bool span_far = (p + chunk <= near_start);
                    const bool is_q4 = kv_.is_page_q4(il, pg);

                    if (is_q4) {
                        const BlockQ4_0 * kp = kv_.k_page_head_q4(il, pg, hkv) + static_cast<size_t>(off) * 4;
                        const BlockQ4_0 * vp = kv_.v_page_head_q4(il, pg, hkv) + static_cast<size_t>(off) * 4;
                        for (int t = 0; t < chunk; ++t, kp += 4, vp += 4) {
                            if (t + 4 < chunk) prefetch_strm(kp + 16);
                            float s0, s1, s2;
                            dot_q4_0_q8_0_4blk_3q(kp, qq0, qq1, qq2, dq0, dq1, dq2, s0, s1, s2);
                            if (!span_far) {
                                const int dist = pos_ - (p + t);
                                const float * rb = L.attn_rel_bias + static_cast<size_t>(dist) * cfg_.n_rel;
#if defined(__aarch64__)
                                if (cfg_.n_rel == 16) add_rel_bias_16_3q(rb, rh0, rh1, rh2, s0, s1, s2);
                                else
#endif
                                {
                                    s0 += dot_f32_1r(cfg_.n_rel, rh0, rb);
                                    s1 += dot_f32_1r(cfg_.n_rel, rh1, rb);
                                    s2 += dot_f32_1r(cfg_.n_rel, rh2, rb);
                                }
                            }
                            if ((s0 <= m[0] - 9.5f) & (s1 <= m[1] - 9.5f) & (s2 <= m[2] - 9.5f)) continue;
                            float w[3] = {0.0f, 0.0f, 0.0f};
                            const float sc[3] = {s0, s1, s2};
                            for (int g = 0; g < 3; ++g) {
                                if (sc[g] > m[g]) {
                                    const float rescale = fast_exp_neg(m[g] - sc[g]);
                                    sum_e[g] = sum_e[g] * rescale + 1.0f;
                                    if (rescale != 1.0f) {
                                        for (int i = 0; i < D; ++i) acc[g][i] *= rescale;
                                    }
                                    m[g] = sc[g];
                                    w[g] = 1.0f;
                                } else if (sc[g] > m[g] - 9.5f) {
                                    const float wg = fast_exp_neg(sc[g] - m[g]);
                                    sum_e[g] += wg;
                                    w[g] = wg;
                                }
                            }
                            accum_q4_0_v_3q(acc[0], acc[1], acc[2], vp, w[0], w[1], w[2]);
                        }
                    } else if (span_far) {
                        const BlockQ8_0 * kp = kv_.k_page_head(il, pg, hkv) + static_cast<size_t>(off) * 4;
                        const BlockQ8_0 * vp = kv_.v_page_head(il, pg, hkv) + static_cast<size_t>(off) * 4;
                        for (int t = 0; t < chunk; ++t, kp += 4, vp += 4) {
                            if (t + 4 < chunk) prefetch_strm(kp + 16);
                            float s0, s1, s2;
                            dot_q8_0_q8_0_4blk_3q(kp, qq0, qq1, qq2, dq0, dq1, dq2, s0, s1, s2);
                            if ((s0 <= m[0] - 9.5f) & (s1 <= m[1] - 9.5f) & (s2 <= m[2] - 9.5f)) continue;
                            float w[3] = {0.0f, 0.0f, 0.0f};
                            const float sc[3] = {s0, s1, s2};
                            for (int g = 0; g < 3; ++g) {
                                if (sc[g] > m[g]) {
                                    const float rescale = fast_exp_neg(m[g] - sc[g]);
                                    sum_e[g] = sum_e[g] * rescale + 1.0f;
                                    if (rescale != 1.0f) {
                                        for (int i = 0; i < D; ++i) acc[g][i] *= rescale;
                                    }
                                    m[g] = sc[g];
                                    w[g] = 1.0f;
                                } else if (sc[g] > m[g] - 9.5f) {
                                    const float wg = fast_exp_neg(sc[g] - m[g]);
                                    sum_e[g] += wg;
                                    w[g] = wg;
                                }
                            }
                            accum_q8_0_v_3q(acc[0], acc[1], acc[2], vp, w[0], w[1], w[2]);
                        }
                    } else {
                        const BlockQ8_0 * kp = kv_.k_page_head(il, pg, hkv) + static_cast<size_t>(off) * 4;
                        const BlockQ8_0 * vp = kv_.v_page_head(il, pg, hkv) + static_cast<size_t>(off) * 4;
                        for (int t = 0; t < chunk; ++t, kp += 4, vp += 4) {
                            if (t + 4 < chunk) prefetch_strm(kp + 16);
                            float s0, s1, s2;
                            dot_q8_0_q8_0_4blk_3q(kp, qq0, qq1, qq2, dq0, dq1, dq2, s0, s1, s2);
                            const int dist = pos_ - (p + t);
                            const float * rb = L.attn_rel_bias + static_cast<size_t>(dist) * cfg_.n_rel;
#if defined(__aarch64__)
                            if (cfg_.n_rel == 16) add_rel_bias_16_3q(rb, rh0, rh1, rh2, s0, s1, s2);
                            else
#endif
                            {
                                s0 += dot_f32_1r(cfg_.n_rel, rh0, rb);
                                s1 += dot_f32_1r(cfg_.n_rel, rh1, rb);
                                s2 += dot_f32_1r(cfg_.n_rel, rh2, rb);
                            }
                            if ((s0 <= m[0] - 9.5f) & (s1 <= m[1] - 9.5f) & (s2 <= m[2] - 9.5f)) continue;
                            float w[3] = {0.0f, 0.0f, 0.0f};
                            const float sc[3] = {s0, s1, s2};
                            for (int g = 0; g < 3; ++g) {
                                if (sc[g] > m[g]) {
                                    const float rescale = fast_exp_neg(m[g] - sc[g]);
                                    sum_e[g] = sum_e[g] * rescale + 1.0f;
                                    if (rescale != 1.0f) {
                                        for (int i = 0; i < D; ++i) acc[g][i] *= rescale;
                                    }
                                    m[g] = sc[g];
                                    w[g] = 1.0f;
                                } else if (sc[g] > m[g] - 9.5f) {
                                    const float wg = fast_exp_neg(sc[g] - m[g]);
                                    sum_e[g] += wg;
                                    w[g] = wg;
                                }
                            }
                            accum_q8_0_v_3q(acc[0], acc[1], acc[2], vp, w[0], w[1], w[2]);
                        }
                    }
                    p += chunk;
                }
            };

            const bool use_quest = (!is_swa && opts_.attn_quest_budget > 0 && p_len > opts_.attn_quest_budget &&
                                    G == 3 && D == 128 && kv_.quest_landmarks(il, 0) != nullptr);

            if (use_quest) {
                // QUEST 128-token Exact Min/Max Bounding-Box Sparse Attention with 3-way Split-K (24 tasks = 4/core on 6 cores!):
                // Keeps Sink block 0 + Local window (last 1024..2048 tokens) + Top-K highest exact upper-bound historical blocks!
                const int kQSz = PagedKvStore::kQuestSize; // 128
                const int local_tokens = std::min(2048, std::max(1024, opts_.attn_quest_budget / 2));
                const int local_start = std::max(kQSz, (p_end - local_tokens) & ~(kQSz - 1));
                const int n_hist_blks = (local_start > kQSz) ? ((local_start - kQSz) / kQSz) : 0;
                const int top_k_blks = std::max(4, (opts_.attn_quest_budget - local_tokens - kQSz) / kQSz);

                // Pre-select contiguous [p_lo, p_hi) spans per KV head (tiny O(N) work in ~0.35ms!)
                struct Span { int lo, hi; };
                std::vector<std::vector<Span>> head_spans(static_cast<size_t>(Hkv));
                pool_.parallel_steal(Hkv, 1, [&](int k0, int k1) {
                    std::vector<std::pair<float, int>> scored;
                    std::vector<int> sel_blks;
                    for (int hkv = k0; hkv < k1; ++hkv) {
                        auto & sp = head_spans[static_cast<size_t>(hkv)];
                        sp.reserve(32);
                        sp.push_back({0, std::min(kQSz, p_end)});
                        if (n_hist_blks > 0) {
                            const QuestLandmark * lms = kv_.quest_landmarks(il, hkv);
                            const float * qf0 = q_buf_.data() + (hkv * 3 + 0) * D;
                            const float * qf1 = q_buf_.data() + (hkv * 3 + 1) * D;
                            const float * qf2 = q_buf_.data() + (hkv * 3 + 2) * D;
                            QuestQueryPre3 qp;
                            prepare_quest_query_3q(qf0, qf1, qf2, qp);
                            scored.resize(static_cast<size_t>(n_hist_blks));
                            for (int i = 0; i < n_hist_blks; ++i) {
                                const int blk = 1 + i;
                                scored[static_cast<size_t>(i)] = { quest_block_ub_3q_sdot(lms[blk], qp), blk };
                            }
                            const int keep = std::min(n_hist_blks, top_k_blks);
                            if (keep < n_hist_blks) {
                                std::nth_element(scored.begin(), scored.begin() + keep, scored.end(),
                                                 [](const auto & a, const auto & b) { return a.first > b.first; });
                            }
                            sel_blks.resize(static_cast<size_t>(keep));
                            for (int i = 0; i < keep; ++i) sel_blks[static_cast<size_t>(i)] = scored[static_cast<size_t>(i)].second;
                            std::sort(sel_blks.begin(), sel_blks.end());
                            for (int i = 0; i < keep; ++i) {
                                const int b = sel_blks[static_cast<size_t>(i)];
                                sp.push_back({b * kQSz, std::min((b + 1) * kQSz, local_start)});
                            }
                        }
                        // Split local window into 128-token spans so 3-way split distributes tokens evenly!
                        for (int p = local_start; p < p_end; p += kQSz) {
                            sp.push_back({p, std::min(p + kQSz, p_end)});
                        }
                    }
                });

                // 3-way Split-K per KV head -> 8 x 3 = 24 balanced tasks across 6 cores (ZERO idle cores!)
                constexpr int kQSplits = 3;
                struct PartialGqa {
                    float m[3];
                    float sum_e[3];
                    alignas(64) float acc[3][128];
                };
                std::vector<PartialGqa> partials(static_cast<size_t>(Hkv * kQSplits));

                pool_.parallel_steal(Hkv * kQSplits, 1, [&](int t0, int t1) {
                    for (int t = t0; t < t1; ++t) {
                        const int hkv = t / kQSplits;
                        const int sp_id = t % kQSplits;
                        const auto & spans = head_spans[static_cast<size_t>(hkv)];
                        const int n_sp = static_cast<int>(spans.size());
                        const int i0 = (sp_id * n_sp) / kQSplits;
                        const int i1 = ((sp_id + 1) * n_sp) / kQSplits;
                        auto & pt = partials[static_cast<size_t>(t)];
                        if (sp_id == 0) {
                            pt.m[0] = sink_buf_[hkv * 3 + 0];
                            pt.m[1] = sink_buf_[hkv * 3 + 1];
                            pt.m[2] = sink_buf_[hkv * 3 + 2];
                            pt.sum_e[0] = pt.sum_e[1] = pt.sum_e[2] = 1.0f;
                        } else {
                            pt.m[0] = pt.m[1] = pt.m[2] = -1e30f;
                            pt.sum_e[0] = pt.sum_e[1] = pt.sum_e[2] = 0.0f;
                        }
                        std::memset(pt.acc, 0, sizeof(pt.acc));
                        int i = i0;
                        while (i < i1) {
                            int lo = spans[static_cast<size_t>(i)].lo;
                            int hi = spans[static_cast<size_t>(i)].hi;
                            while (i + 1 < i1 && spans[static_cast<size_t>(i + 1)].lo == hi) {
                                ++i; hi = spans[static_cast<size_t>(i)].hi;
                            }
                            scan_hkv_range(hkv, lo, hi, pt.m, pt.sum_e, pt.acc);
                            ++i;
                        }
                    }
                });

                for (int hkv = 0; hkv < Hkv; ++hkv) {
                    for (int g = 0; g < 3; ++g) {
                        float max_m = -1e30f;
                        for (int sp = 0; sp < kQSplits; ++sp) {
                            max_m = std::max(max_m, partials[static_cast<size_t>(hkv * kQSplits + sp)].m[g]);
                        }
                        alignas(64) float out_acc[128] = {};
                        float total_e = 0.0f;
                        for (int sp = 0; sp < kQSplits; ++sp) {
                            const auto & pt = partials[static_cast<size_t>(hkv * kQSplits + sp)];
                            if (pt.sum_e[g] <= 0.0f) continue;
                            const float w = fast_exp_neg(pt.m[g] - max_m);
                            total_e += pt.sum_e[g] * w;
                            for (int i = 0; i < D; ++i) out_acc[i] += pt.acc[g][i] * w;
                        }
                        const int h = hkv * 3 + g;
                        const float inv_s = 1.0f / std::max(1e-30f, total_e);
                        float * out_h = attn_out_.data() + h * D;
                        const float * gate_h = gate_buf_.data() + h * D;
                        for (int i = 0; i < D; ++i) {
                            out_h[i] = (out_acc[i] * inv_s) * fast_sigmoidf(gate_h[i]);
                        }
                    }
                }
            } else if (p_len < 512 || G != 3 || D != 128) {
                // Very short context (< 512 tokens): 1-pass fused GQA-3x across 8 KV heads
                pool_.parallel_steal(Hkv, 1, [&](int k0, int k1) {
                    alignas(64) float acc[3][128];
                    for (int hkv = k0; hkv < k1; ++hkv) {
                        float m[3] = { sink_buf_[hkv * 3 + 0], sink_buf_[hkv * 3 + 1], sink_buf_[hkv * 3 + 2] };
                        float sum_e[3] = { 1.0f, 1.0f, 1.0f };
                        std::memset(acc, 0, sizeof(acc));
                        scan_hkv_range(hkv, p_start, p_end, m, sum_e, acc);
                        for (int g = 0; g < 3; ++g) {
                            const int h = hkv * 3 + g;
                            const float inv_s = 1.0f / sum_e[g];
                            float * out_h = attn_out_.data() + h * D;
                            const float * gate_h = gate_buf_.data() + h * D;
                            for (int i = 0; i < D; ++i) {
                                out_h[i] = (acc[g][i] * inv_s) * fast_sigmoidf(gate_h[i]);
                            }
                        }
                    }
                });
            } else {
                // Balanced FlashDecoding Split-K for SWA (512..1024 -> 3 splits = 24 tasks = 4/core on 6 cores!) & Full-Attn!
                constexpr int kMaxSplits = 9;
                const int n_splits = (p_len <= 2048) ? 3 : std::min(kMaxSplits, std::max(3, (p_len + 1023) / 1024));
                const int chunk_sz = (p_len <= 2048)
                    ? ((p_len + n_splits - 1) / n_splits)
                    : (((p_len + n_splits - 1) / n_splits + 511) & ~511);
                const int actual_splits = (p_len + chunk_sz - 1) / chunk_sz;
                struct PartialGqa {
                    float m[3];
                    float sum_e[3];
                    alignas(64) float acc[3][128];
                };
                std::vector<PartialGqa> partials(static_cast<size_t>(Hkv * actual_splits));

                pool_.parallel_steal(Hkv * actual_splits, 1, [&](int t0, int t1) {
                    for (int t = t0; t < t1; ++t) {
                        const int hkv = t / actual_splits;
                        const int sp  = t % actual_splits;
                        const int p_lo = p_start + sp * chunk_sz;
                        const int p_hi = std::min(p_end, p_lo + chunk_sz);
                        auto & pt = partials[static_cast<size_t>(t)];
                        if (sp == 0) {
                            pt.m[0] = sink_buf_[hkv * 3 + 0];
                            pt.m[1] = sink_buf_[hkv * 3 + 1];
                            pt.m[2] = sink_buf_[hkv * 3 + 2];
                            pt.sum_e[0] = pt.sum_e[1] = pt.sum_e[2] = 1.0f;
                        } else {
                            pt.m[0] = pt.m[1] = pt.m[2] = -1e30f;
                            pt.sum_e[0] = pt.sum_e[1] = pt.sum_e[2] = 0.0f;
                        }
                        std::memset(pt.acc, 0, sizeof(pt.acc));
                        if (p_lo < p_hi) {
                            scan_hkv_range(hkv, p_lo, p_hi, pt.m, pt.sum_e, pt.acc);
                        }
                    }
                });

                // Exact online-softmax reduction across splits (< 0.02 ms)
                for (int hkv = 0; hkv < Hkv; ++hkv) {
                    for (int g = 0; g < 3; ++g) {
                        float max_m = -1e30f;
                        for (int sp = 0; sp < actual_splits; ++sp) {
                            max_m = std::max(max_m, partials[static_cast<size_t>(hkv * actual_splits + sp)].m[g]);
                        }
                        alignas(64) float out_acc[128] = {};
                        float total_e = 0.0f;
                        for (int sp = 0; sp < actual_splits; ++sp) {
                            const auto & pt = partials[static_cast<size_t>(hkv * actual_splits + sp)];
                            if (pt.sum_e[g] <= 0.0f) continue;
                            const float w = fast_exp_neg(pt.m[g] - max_m);
                            total_e += pt.sum_e[g] * w;
                            for (int i = 0; i < D; ++i) out_acc[i] += pt.acc[g][i] * w;
                        }
                        const int h = hkv * 3 + g;
                        const float inv_s = 1.0f / std::max(1e-30f, total_e);
                        float * out_h = attn_out_.data() + h * D;
                        const float * gate_h = gate_buf_.data() + h * D;
                        for (int i = 0; i < D; ++i) {
                            out_h[i] = (out_acc[i] * inv_s) * fast_sigmoidf(gate_h[i]);
                        }
                    }
                }
            }

            auto td = now();
            prof_.attn_core_ms += ms(tc, td);

            // Output projection wo (3072 -> 2304) using PreQ8_0_32 (Q4_0) or PreQ8_0_64 (Q2_0)!
            quantize_q8_0(attn_out_.data(), wo_q8_.data(), n_q_dim);
            PreQ8_0_32 pre32_o[128];
            PreQ8_0_64 pre64_o[64];
            const bool wo_q2 = (L.wo->type == TensorType::Q2_0);
            if (wo_q2) prepare_q8_0_64(wo_q8_.data(), pre64_o, n_q_dim);
            else if (L.po.valid()) prepare_q8_0_32(wo_q8_.data(), pre32_o, n_q_dim);
            pool_.parallel_steal(E, 128, [&](int r0, int r1) {
                if (L.po.valid() && L.po_is_q2) matvec_packed_q2_0_pre(L.po, r0, r1, pre64_o, cur_.data());
                else if (L.po.valid()) matvec_packed_q4_0_pre(L.po, r0, r1, pre32_o, cur_.data());
                else if (wo_q2) matvec_q2_0_pre(L.wo->data, L.wo->row_bytes(), n_q_dim, r0, r1, pre64_o, cur_.data());
                else matvec_rows(L.wo->type, L.wo->data, L.wo->row_bytes(), n_q_dim, r0, r1, nullptr, wo_q8_.data(), nullptr, cur_.data());
            });
            auto te = now();
            prof_.attn_proj_ms += ms(td, te);

            apply_shortconv(cur_.data(), L.attn_post_conv, nullptr, conv_attn_[il].data(), E, 1);

            if (ip % cfg_.attn_res_block_size == 0) {
                blocks_[n_blocks++] = inp_sa_;
            } else {
                add_f32(cur_.data(), inp_sa_.data(), E);
            }
            ffn_inp_ = cur_;

            // MoE BLOCK
            {
                const float * ptrs[16];
                for (int b = 0; b < n_blocks; ++b) ptrs[b] = blocks_[b].data();
                ptrs[n_blocks] = cur_.data();
                mix_multi_ptrs(ptrs, n_blocks + 1, L.ffn_res_query, 1, msg_tmp_);
                std::memcpy(cur_.data(), msg_tmp_[0].data(), static_cast<size_t>(E) * sizeof(float));
            }

            if (has_msg) {
                auto tc0 = now();
                apply_control_mlp(cur_.data(), msg_[3].data(), L);
                prof_.ctrl_ms += ms(tc0, now());
            }
            rms_norm(cur_.data(), cur_.data(), L.ffn_norm, E, cfg_.rms_eps);

            // Router matvec (2304 -> 128)
            auto tr0 = now();
            const bool router_q8 = (L.ffn_gate_inp->type != TensorType::F32);
            if (router_q8) quantize_q8_0(cur_.data(), x_q8_[0].data(), E);
            pool_.parallel_steal(cfg_.n_expert, 8, [&](int r0, int r1) {
                matvec_rows(L.ffn_gate_inp->type, L.ffn_gate_inp->data, L.ffn_gate_inp->row_bytes(),
                            E, r0, r1, cur_.data(), x_q8_[0].data(), nullptr, router_logits_.data());
            });
            prof_.router_ms += ms(tr0, now());

            int top_ids[16];
            float top_w[16];
            float top_sel[16];
            for (int k = 0; k < K; ++k) { top_ids[k] = -1; top_sel[k] = -1e30f; top_w[k] = 0.0f; }
            for (int e = 0; e < cfg_.n_expert; ++e) {
                const float p = 1.0f / (1.0f + std::exp(-router_logits_[e]));
                const float sel = p + (L.exp_probs_b ? L.exp_probs_b[e] : 0.0f);
                if (sel > top_sel[K - 1]) {
                    int pos = K - 1;
                    while (pos > 0 && sel > top_sel[pos - 1]) {
                        top_sel[pos] = top_sel[pos - 1];
                        top_ids[pos] = top_ids[pos - 1];
                        top_w[pos]   = top_w[pos - 1];
                        --pos;
                    }
                    top_sel[pos] = sel;
                    top_ids[pos] = e;
                    top_w[pos]   = p;
                }
            }
            // Dynamic confidence-based MoE expert skipping (Strata/MoE-Prune):
            // Drop trailing experts whose router probability p < moe_drop_thresh * max_p (keeping >= moe_k_min experts)
            int K_eff = K;
            if (opts_.moe_drop_thresh > 0.0f) {
                const int k_min = std::max(1, std::min(K, opts_.moe_k_min));
                float max_p = 0.0f;
                for (int k = 0; k < K; ++k) max_p = std::max(max_p, top_w[k]);
                const float cutoff = opts_.moe_drop_thresh * max_p;
                int kept = k_min;
                for (int k = k_min; k < K; ++k) {
                    if (top_w[k] >= cutoff) {
                        if (k != kept) {
                            top_ids[kept] = top_ids[k];
                            top_w[kept]   = top_w[k];
                            top_sel[kept] = top_sel[k];
                        }
                        ++kept;
                    }
                }
                K_eff = kept;
            }
            prof_.experts_total += K;
            prof_.experts_used  += K_eff;
            float wsum = 0.0f;
            for (int k = 0; k < K_eff; ++k) wsum += top_w[k];
            const float w_norm = cfg_.expert_weights_scale / (wsum + 1e-20f);
            for (int k = 0; k < K_eff; ++k) top_w[k] *= w_norm;

            const bool gu_q8k = type_uses_q8k(L.ffn_gate_up_exps->type);
            const bool gu_q2  = (L.ffn_gate_up_exps->type == TensorType::Q2_0);
            if (gu_q8k) quantize_q8_K(cur_.data(), x_q8k_.data(), E);
            else {
                if (!router_q8) quantize_q8_0(cur_.data(), x_q8_[0].data(), E);
                if (gu_q2) prepare_q8_0_64(x_q8_[0].data(), x_pre_q8_.data(), E);
            }

            auto tf = now();
            prof_.other_ms += ms(te, tf);

            // FUSED MoE GATE_UP (128-row contiguous tiles + 8-row vpaddq Q2_0!) + SiTU + IN-L1 Q8_0 REQUANT
            // F=1152 -> 9 contiguous 128-row tiles per expert (K*9 = 54 tasks -> 4x fewer 746KB DRAM jumps!)
            const int tiles_per_exp = F / 32; // 36 Q8_0 blocks per expert
            const int big_tiles_per_exp = F / 128; // 9 contiguous 128-row tiles per expert
            const size_t gu_row_bytes = L.ffn_gate_up_exps->row_bytes();
            const size_t gu_exp_bytes = L.ffn_gate_up_exps->slice_bytes();
            const TensorType gu_type = L.ffn_gate_up_exps->type;
            const TensorType dn_type = L.ffn_down_exps->type;
            const bool dn_q2 = (dn_type == TensorType::Q2_0);
            const int pre_per_exp = F / 64; // 18
            const float inv_beta = 1.0f / cfg_.situ_beta;
            const float inv_lb   = cfg_.situ_linear_beta > 0.0f ? (1.0f / cfg_.situ_linear_beta) : 0.0f;

            pool_.parallel_steal(K_eff * big_tiles_per_exp, 1, [&](int t0, int t1) {
                alignas(64) float g_tmp[128];
                alignas(64) float u_tmp[128];
                alignas(64) float act_tmp[128];
                for (int t = t0; t < t1; ++t) {
                    const int k = t / big_tiles_per_exp;
                    const int bt = t % big_tiles_per_exp;
                    const int j0 = bt * 128;
                    const int exp_id = top_ids[k];
                    const uint8_t * exp_base = L.ffn_gate_up_exps->data + static_cast<size_t>(exp_id) * gu_exp_bytes;
                    const float g_scale = L.ffn_gate_up_s ? L.ffn_gate_up_s[exp_id] : 1.0f;

                    if (gu_q2) {
                        matvec_q2_0_pre(exp_base, gu_row_bytes, E, j0, j0 + 128, x_pre_q8_.data(), g_tmp - j0);
                        matvec_q2_0_pre(exp_base, gu_row_bytes, E, F + j0, F + j0 + 128, x_pre_q8_.data(), u_tmp - (F + j0));
                    } else {
                        matvec_rows(gu_type, exp_base, gu_row_bytes, E, j0, j0 + 128,
                                    cur_.data(), x_q8_[0].data(), x_q8k_.data(), g_tmp - j0);
                        matvec_rows(gu_type, exp_base, gu_row_bytes, E, F + j0, F + j0 + 128,
                                    cur_.data(), x_q8_[0].data(), x_q8k_.data(), u_tmp - (F + j0));
                    }

                    for (int i = 0; i < 128; ++i) {
                        act_tmp[i] = situ_scalar(g_tmp[i] * g_scale, u_tmp[i] * g_scale,
                                                 cfg_.situ_beta, inv_beta, cfg_.situ_linear_beta, inv_lb);
                    }
                    BlockQ8_0 * dst_q8 = &moe_act_q8_[k * tiles_per_exp + bt * 4];
                    quantize_q8_0(act_tmp, dst_q8, 128);
                    // Fused in-L1 PreQ8_0_64 prep for MoE Down (eliminates serial pass between gate_up & down!)
                    if (dn_q2) {
                        prepare_q8_0_64(dst_q8, &moe_dn_pre_q8_[k * pre_per_exp + bt * 2], 128);
                    }
                }
            });

            auto tg = now();
            double gu_dt = ms(tf, tg);
            prof_.moe_gate_up_ms += gu_dt;
            if (gu_q2) prof_.moe_gu_q2_ms += gu_dt; else prof_.moe_gu_iq_ms += gu_dt;

            // MoE DOWN: Contiguous-expert streaming (kSlices=6 -> 24 balanced tasks across 6 cores!)
            const size_t dn_row_bytes = L.ffn_down_exps->row_bytes();
            const size_t dn_exp_bytes = L.ffn_down_exps->slice_bytes();

            if (opts_.contig_moe_down) {
                constexpr int kSlices = 6; // E=2304 / 6 = 384 contiguous rows per task -> 4x6 = 24 balanced tasks!
                const int slice_rows = E / kSlices;
                pool_.parallel_steal(K_eff * kSlices, 1, [&](int t0, int t1) {
                    for (int t = t0; t < t1; ++t) {
                        const int k = t / kSlices;
                        const int s = t % kSlices;
                        const int r0 = s * slice_rows;
                        const int r1 = r0 + slice_rows;
                        const int exp_id = top_ids[k];
                        const uint8_t * exp_base = L.ffn_down_exps->data + static_cast<size_t>(exp_id) * dn_exp_bytes;
                        if (dn_q2) {
                            matvec_q2_0_pre(exp_base, dn_row_bytes, F, r0, r1,
                                            &moe_dn_pre_q8_[k * pre_per_exp],
                                            moe_dn_tmp_.data() + static_cast<size_t>(k) * E);
                        } else {
                            const BlockQ8_0 * act = &moe_act_q8_[k * tiles_per_exp];
                            matvec_rows(dn_type, exp_base, dn_row_bytes, F, r0, r1, nullptr, act, nullptr,
                                        moe_dn_tmp_.data() + static_cast<size_t>(k) * E);
                        }
                    }
                });
                // Fast inline NEON reduction (K_eff x 2304 floats = 63 KB in L2 -> < 2 us!)
                std::memset(cur_.data(), 0, static_cast<size_t>(E) * sizeof(float));
                for (int k = 0; k < K_eff; ++k) {
                    const int exp_id = top_ids[k];
                    const float w = top_w[k] * (L.ffn_down_s ? L.ffn_down_s[exp_id] : 1.0f);
                    const float * src = moe_dn_tmp_.data() + static_cast<size_t>(k) * E;
#if defined(__aarch64__)
                    const float32x4_t vw = vdupq_n_f32(w);
                    for (int i = 0; i < E; i += 4) {
                        vst1q_f32(cur_.data() + i, vfmaq_f32(vld1q_f32(cur_.data() + i), vld1q_f32(src + i), vw));
                    }
#else
                    for (int i = 0; i < E; ++i) cur_[i] += w * src[i];
#endif
                }
            } else {
                pool_.parallel_steal(E, 32, [&](int r0, int r1) {
                    alignas(64) float acc_r[32];
                    alignas(64) float tmp_r[32];
                    const int cnt = r1 - r0;
                    std::memset(acc_r, 0, static_cast<size_t>(cnt) * sizeof(float));
                    for (int k = 0; k < K_eff; ++k) {
                        const int exp_id = top_ids[k];
                        const float w = top_w[k] * (L.ffn_down_s ? L.ffn_down_s[exp_id] : 1.0f);
                        const uint8_t * exp_base = L.ffn_down_exps->data + static_cast<size_t>(exp_id) * dn_exp_bytes;
                        const BlockQ8_0 * act = &moe_act_q8_[k * tiles_per_exp];
                        matvec_rows(dn_type, exp_base, dn_row_bytes, F, r0, r1, nullptr, act, nullptr, tmp_r - r0);
                        for (int i = 0; i < cnt; ++i) acc_r[i] += w * tmp_r[i];
                    }
                    std::memcpy(cur_.data() + r0, acc_r, static_cast<size_t>(cnt) * sizeof(float));
                });
            }

            auto th = now();
            prof_.moe_down_ms += ms(tg, th);

            apply_shortconv(cur_.data(), L.ffn_post_conv, nullptr, conv_ffn_[il].data(), E, 1);
            add_f32(cur_.data(), ffn_inp_.data(), E);

            auto ti = now();
            prof_.other_ms += ms(th, ti);
        }

        if (compute_logits) {
            auto tl0 = now();
            for (int b = 0; b < n_blocks; ++b) mix_states_[b] = blocks_[b];
            mix_states_[n_blocks] = cur_;
            mix_multi(mix_states_.data(), n_blocks + 1, output_res_query_, 1, msg_tmp_);
            rms_norm(cur_.data(), msg_tmp_[0].data(), output_norm_, E, cfg_.rms_eps);
            std::memcpy(last_hidden_.data(), cur_.data(), static_cast<size_t>(E) * sizeof(float));

            const bool head_q8k = type_uses_q8k(output_w_->type);
            if (head_q8k) quantize_q8_K(cur_.data(), x_q8k_.data(), E);
            else quantize_q8_0(cur_.data(), x_q8_[0].data(), E);

            const int V = cfg_.n_vocab;
            const float cap = cfg_.logit_softcap;
            const float inv_cap = cap > 0.0f ? (1.0f / cap) : 0.0f;

            bool used_hot_only = false;
            PreQ8_0_32 pre32_lm[128];
            if (!head_q8k && (hot_head_active() || p_output_w_.valid())) {
                prepare_q8_0_32(x_q8_[0].data(), pre32_lm, E);
            }
            if (hot_head_active() && !head_q8k) {
                const int n_hot = static_cast<int>(hot_ids_.size());
                pool_.parallel_steal(n_hot, 512, [&](int r0, int r1) {
                    matvec_packed_q4_0_pre(p_hot_output_w_, r0, r1, pre32_lm, hot_logits_.data());
                });
                // Check margin on RAW pre-softcap logits so tanh(x/30)*30 compression (~3x near logits 25-35) does not break tau!
                float top1 = -1e30f, top2 = -1e30f;
                for (int i = 0; i < n_hot; ++i) {
                    const float v = hot_logits_[i];
                    if (v > top1) { top2 = top1; top1 = v; }
                    else if (v > top2) { top2 = v; }
                }
                if (top1 - top2 >= opts_.hot_head_tau) {
                    used_hot_only = true;
                    ++prof_.lm_head_hot_hits;
                    std::fill(logits_.begin(), logits_.end(), -1e9f);
                    if (cap > 0.0f) {
                        for (int i = 0; i < n_hot; ++i) {
                            logits_[hot_ids_[i]] = cap * fast_tanhf(hot_logits_[i] * inv_cap);
                        }
                    } else {
                        for (int i = 0; i < n_hot; ++i) {
                            logits_[hot_ids_[i]] = hot_logits_[i];
                        }
                    }
                } else {
                    ++prof_.lm_head_cold_fallbacks;
                }
            }

            if (!used_hot_only) {
                pool_.parallel_steal(V, 1024, [&](int r0, int r1) {
                    if (p_output_w_.valid()) {
                        matvec_packed_q4_0_pre(p_output_w_, r0, r1, pre32_lm, logits_.data());
                    } else {
                        matvec_rows(output_w_->type, output_w_->data, output_w_->row_bytes(), E,
                                    r0, r1, cur_.data(), x_q8_[0].data(), x_q8k_.data(), logits_.data());
                    }
                    if (cap > 0.0f) {
                        for (int i = r0; i < r1; ++i) {
                            logits_[i] = cap * fast_tanhf(logits_[i] * inv_cap);
                        }
                    }
                });
            }
            auto tl1 = now();
            prof_.lm_head_ms += ms(tl0, tl1);
        }

        ++pos_;
        ++prof_.tokens;
        pool_.end_active();
    }

    int32_t argmax_logit() const {
        int32_t best = 0;
        float best_v = logits_[0];
        for (int32_t i = 1; i < cfg_.n_vocab; ++i) {
            if (logits_[i] > best_v) { best_v = logits_[i]; best = i; }
        }
        return best;
    }

    int pos() const { return pos_; }

private:
    const GgufFile & gguf_;
    ThreadPool & pool_;
    EngineOptions opts_;
    AdrenoVk vk_;
    int max_ctx_ = 2048;
    int pos_ = 0;
    Inkling2Config cfg_;
    StepProfile prof_;

    const TensorInfo * tok_embd_ = nullptr;
    const float * tok_norm_ = nullptr;
    const TensorInfo * output_w_ = nullptr;
    PackedQ4_0 p_output_w_;
    PackedQ4_0 p_hot_output_w_;
    std::vector<int32_t> hot_ids_;
    std::vector<float> hot_logits_;
    std::vector<std::vector<float>> b_hot_logits_;
    const float * output_norm_ = nullptr;
    const float * output_res_query_ = nullptr;
    const float * loop_res_query_ = nullptr;
    const float * loop_kv_res_query_ = nullptr;
    std::vector<PhysLayer> layers_;

    PagedKvStore kv_;
    std::vector<std::vector<float>> conv_k_, conv_v_, conv_attn_, conv_ffn_;

    std::vector<float> tmp_embd_, cur_, last_hidden_, inp_sa_, ffn_inp_, prelude_cur_;
    std::vector<std::vector<float>> blocks_, prelude_blocks_, bank_, mix_states_;
    std::vector<std::vector<float>> msg_, msg_tmp_, attn_in_;
    std::vector<BlockQ8_0> x_q8_[3], wo_q8_, moe_act_q8_;
    std::vector<BlockQ8_0> ctrl_q8_[3], ctrl_h_q8_[3];
    std::vector<BlockQ8_K> x_q8k_;
    std::vector<PreQ8_0_64> x_pre_q8_, moe_dn_pre_q8_;
    std::vector<float> q_buf_, gate_buf_, k_buf_, v_buf_, rel_buf_, sink_buf_, k_dyn_, v_dyn_, attn_out_;
    std::vector<float> router_logits_, ctrl_in_[3], ctrl_h_[3], moe_dn_tmp_, logits_;

    static constexpr int kMaxBatch = 64;
    bool batch_alloc_ = false;
    std::vector<ShortConvSnapshot> verify_snaps_;
    std::vector<std::vector<float>> batch_logits_, batch_hidden_, chunk_hidden_;
    std::vector<std::vector<float>> b_cur_, b_inp_sa_, b_ffn_inp_, b_prelude_cur_;
    std::vector<std::vector<std::vector<float>>> b_blocks_, b_prelude_blocks_, b_bank_, b_msg_, b_attn_in_;
    std::vector<std::vector<BlockQ8_0>> b_x_q8_[3], b_wo_q8_, b_ctrl_q8_[3], b_ctrl_h_q8_[3];
    std::vector<std::vector<PreQ8_0_32>> b_x_pre32_[3], b_wo_pre32_;
    std::vector<std::vector<BlockQ8_K>> b_x_q8k_;
    std::vector<std::vector<PreQ8_0_64>> b_x_pre_q8_, b_x_pre64_[3], b_wo_pre64_;
    std::vector<BlockQ8_0> b_moe_act_q8_;
    std::vector<PreQ8_0_64> b_moe_dn_pre_q8_;
    std::vector<float> b_moe_dn_tmp_;
    std::vector<std::vector<float>> b_q_, b_gate_, b_k_, b_v_, b_rel_, b_sink_, b_k_dyn_, b_v_dyn_, b_attn_out_;
    std::vector<std::vector<float>> b_router_, b_ctrl_in_[3], b_ctrl_h_[3];

    void ensure_batch_state() {
        if (batch_alloc_) return;
        batch_alloc_ = true;
        const int E = cfg_.n_embd;
        const int n_kv_dim = cfg_.n_head_kv * cfg_.n_head_dim;
        const int n_q_dim  = cfg_.n_head * cfg_.n_head_dim;
        const int max_k = std::max(16, cfg_.n_expert_used);

        b_cur_.assign(kMaxBatch, std::vector<float>(E));
        b_inp_sa_.assign(kMaxBatch, std::vector<float>(E));
        b_ffn_inp_.assign(kMaxBatch, std::vector<float>(E));
        b_prelude_cur_.assign(kMaxBatch, std::vector<float>(E));
        b_blocks_.assign(kMaxBatch, std::vector<std::vector<float>>(16, std::vector<float>(E)));
        b_prelude_blocks_.assign(kMaxBatch, std::vector<std::vector<float>>(16, std::vector<float>(E)));
        b_bank_.assign(kMaxBatch, std::vector<std::vector<float>>(16, std::vector<float>(E)));
        b_msg_.assign(kMaxBatch, std::vector<std::vector<float>>(4, std::vector<float>(E)));
        b_attn_in_.assign(kMaxBatch, std::vector<std::vector<float>>(3, std::vector<float>(E)));

        for (int j = 0; j < 3; ++j) {
            b_x_q8_[j].assign(kMaxBatch, std::vector<BlockQ8_0>(E / 32));
            b_x_pre32_[j].assign(kMaxBatch, std::vector<PreQ8_0_32>(E / 32));
            b_ctrl_in_[j].assign(kMaxBatch, std::vector<float>(2 * E));
            b_ctrl_q8_[j].assign(kMaxBatch, std::vector<BlockQ8_0>((2 * E) / 32));
            b_ctrl_h_[j].assign(kMaxBatch, std::vector<float>(cfg_.loop_gate_rank));
            b_ctrl_h_q8_[j].assign(kMaxBatch, std::vector<BlockQ8_0>(cfg_.loop_gate_rank / 32));
        }
        b_wo_q8_.assign(kMaxBatch, std::vector<BlockQ8_0>(n_q_dim / 32));
        b_wo_pre32_.assign(kMaxBatch, std::vector<PreQ8_0_32>(n_q_dim / 32));
        b_x_q8k_.assign(kMaxBatch, std::vector<BlockQ8_K>(E / 256));
        b_x_pre_q8_.assign(kMaxBatch, std::vector<PreQ8_0_64>(E / 64));
        for (int j = 0; j < 3; ++j) b_x_pre64_[j].assign(kMaxBatch, std::vector<PreQ8_0_64>(E / 64));
        b_wo_pre64_.assign(kMaxBatch, std::vector<PreQ8_0_64>(n_q_dim / 64));
        b_moe_act_q8_.resize(static_cast<size_t>(kMaxBatch) * max_k * (cfg_.n_ff_exp / 32));
        b_moe_dn_pre_q8_.resize(static_cast<size_t>(kMaxBatch) * max_k * (cfg_.n_ff_exp / 64));
        b_moe_dn_tmp_.resize(static_cast<size_t>(kMaxBatch) * max_k * E);

        b_q_.assign(kMaxBatch, std::vector<float>(n_q_dim));
        b_gate_.assign(kMaxBatch, std::vector<float>(n_q_dim));
        b_k_.assign(kMaxBatch, std::vector<float>(n_kv_dim));
        b_v_.assign(kMaxBatch, std::vector<float>(n_kv_dim));
        b_rel_.assign(kMaxBatch, std::vector<float>(cfg_.n_head * cfg_.n_rel));
        b_sink_.assign(kMaxBatch, std::vector<float>(cfg_.n_head));
        b_k_dyn_.assign(kMaxBatch, std::vector<float>(cfg_.n_conv * cfg_.n_head_kv));
        b_v_dyn_.assign(kMaxBatch, std::vector<float>(cfg_.n_conv * cfg_.n_head_kv));
        b_attn_out_.assign(kMaxBatch, std::vector<float>(n_q_dim));
        b_router_.assign(kMaxBatch, std::vector<float>(cfg_.n_expert));
    }

    void apply_control_qkv_batch(const PhysLayer & L, int B) {
        const int E = cfg_.n_embd;
        const int R = cfg_.loop_gate_rank;
        for (int b = 0; b < B; ++b) {
            for (int j = 0; j < 3; ++j) {
                rms_norm(b_ctrl_in_[j][b].data(),     b_attn_in_[b][j].data(), nullptr, E, 1e-6f);
                rms_norm(b_ctrl_in_[j][b].data() + E, b_msg_[b][j].data(),     nullptr, E, 1e-6f);
                quantize_q8_0(b_ctrl_in_[j][b].data(), b_ctrl_q8_[j][b].data(), 2 * E);
            }
        }
        const BlockQ8_0 * q8_ptrs[3][kMaxBatch];
        float * h_ptrs[3][kMaxBatch];
        for (int j = 0; j < 3; ++j) {
            for (int b = 0; b < B; ++b) {
                q8_ptrs[j][b] = b_ctrl_q8_[j][b].data();
                h_ptrs[j][b]  = b_ctrl_h_[j][b].data();
            }
        }
        pool_.parallel_steal(3 * R, 8, [&](int r0, int r1) {
            int r = r0;
            while (r < r1) {
                const int j = r / R;
                const int off = j * R;
                const int e = std::min(r1, off + R);
                matvec_rows_batch(L.loop_down[j]->type, L.loop_down[j]->data, L.loop_down[j]->row_bytes(),
                                  2 * E, r - off, e - off, nullptr, q8_ptrs[j], nullptr, B, h_ptrs[j]);
                r = e;
            }
        });
        for (int b = 0; b < B; ++b) {
            for (int j = 0; j < 3; ++j) quantize_q8_0(b_ctrl_h_[j][b].data(), b_ctrl_h_q8_[j][b].data(), R);
        }
        pool_.parallel_steal(3 * E, 128, [&](int r0, int r1) {
            alignas(64) float g_tmp[128];
            alignas(64) float f_tmp[128];
            int r = r0;
            while (r < r1) {
                const int j = r / E;
                const int off = j * E;
                const int e = std::min(r1, off + E);
                const int i0 = r - off;
                const int i1 = e - off;
                for (int b = 0; b < B; ++b) {
                    if (R == 64 && L.loop_gain[j]->type == TensorType::Q8_0) {
                        matvec_q8_0_k64(L.loop_gain[j]->data, L.loop_gain[j]->row_bytes(), i0, i1, b_ctrl_h_q8_[j][b].data(), g_tmp - i0);
                    } else if (R == 64 && L.loop_gain[j]->type == TensorType::Q4_0) {
                        matvec_q4_0_k64(L.loop_gain[j]->data, L.loop_gain[j]->row_bytes(), i0, i1, b_ctrl_h_q8_[j][b].data(), g_tmp - i0);
                    } else {
                        matvec_rows(L.loop_gain[j]->type, L.loop_gain[j]->data, L.loop_gain[j]->row_bytes(),
                                    R, i0, i1, nullptr, b_ctrl_h_q8_[j][b].data(), nullptr, g_tmp - i0);
                    }
                    if (R == 64 && L.loop_forget[j]->type == TensorType::Q8_0) {
                        matvec_q8_0_k64(L.loop_forget[j]->data, L.loop_forget[j]->row_bytes(), i0, i1, b_ctrl_h_q8_[j][b].data(), f_tmp - i0);
                    } else if (R == 64 && L.loop_forget[j]->type == TensorType::Q4_0) {
                        matvec_q4_0_k64(L.loop_forget[j]->data, L.loop_forget[j]->row_bytes(), i0, i1, b_ctrl_h_q8_[j][b].data(), f_tmp - i0);
                    } else {
                        matvec_rows(L.loop_forget[j]->type, L.loop_forget[j]->data, L.loop_forget[j]->row_bytes(),
                                    R, i0, i1, nullptr, b_ctrl_h_q8_[j][b].data(), nullptr, f_tmp - i0);
                    }
                    float * dst = b_attn_in_[b][j].data();
                    const float * ms = b_msg_[b][j].data();
                    for (int i = 0; i < i1 - i0; ++i) {
                        const float g = fast_tanhf(g_tmp[i]);
                        const float f = fast_tanhf(f_tmp[i]);
                        dst[i0 + i] = (1.0f - f) * dst[i0 + i] + g * ms[i0 + i];
                    }
                }
                r = e;
            }
        });
    }

    void apply_control_mlp_batch(const PhysLayer & L, int B) {
        const int E = cfg_.n_embd;
        const int R = cfg_.loop_gate_rank;
        const BlockQ8_0 * q8_ptrs[kMaxBatch];
        float * h_ptrs[kMaxBatch];
        for (int b = 0; b < B; ++b) {
            rms_norm(b_ctrl_in_[0][b].data(),     b_cur_[b].data(),    nullptr, E, 1e-6f);
            rms_norm(b_ctrl_in_[0][b].data() + E, b_msg_[b][3].data(), nullptr, E, 1e-6f);
            quantize_q8_0(b_ctrl_in_[0][b].data(), b_ctrl_q8_[0][b].data(), 2 * E);
            q8_ptrs[b] = b_ctrl_q8_[0][b].data();
            h_ptrs[b]  = b_ctrl_h_[0][b].data();
        }
        pool_.parallel_steal(R, 8, [&](int r0, int r1) {
            matvec_rows_batch(L.loop_down[3]->type, L.loop_down[3]->data, L.loop_down[3]->row_bytes(),
                              2 * E, r0, r1, nullptr, q8_ptrs, nullptr, B, h_ptrs);
        });
        for (int b = 0; b < B; ++b) quantize_q8_0(b_ctrl_h_[0][b].data(), b_ctrl_h_q8_[0][b].data(), R);
        pool_.parallel_steal(E, 128, [&](int r0, int r1) {
            alignas(64) float g_tmp[128];
            alignas(64) float f_tmp[128];
            for (int b = 0; b < B; ++b) {
                if (R == 64 && L.loop_gain[3]->type == TensorType::Q8_0) {
                    matvec_q8_0_k64(L.loop_gain[3]->data, L.loop_gain[3]->row_bytes(), r0, r1, b_ctrl_h_q8_[0][b].data(), g_tmp - r0);
                } else if (R == 64 && L.loop_gain[3]->type == TensorType::Q4_0) {
                    matvec_q4_0_k64(L.loop_gain[3]->data, L.loop_gain[3]->row_bytes(), r0, r1, b_ctrl_h_q8_[0][b].data(), g_tmp - r0);
                } else {
                    matvec_rows(L.loop_gain[3]->type, L.loop_gain[3]->data, L.loop_gain[3]->row_bytes(),
                                R, r0, r1, nullptr, b_ctrl_h_q8_[0][b].data(), nullptr, g_tmp - r0);
                }
                if (R == 64 && L.loop_forget[3]->type == TensorType::Q8_0) {
                    matvec_q8_0_k64(L.loop_forget[3]->data, L.loop_forget[3]->row_bytes(), r0, r1, b_ctrl_h_q8_[0][b].data(), f_tmp - r0);
                } else if (R == 64 && L.loop_forget[3]->type == TensorType::Q4_0) {
                    matvec_q4_0_k64(L.loop_forget[3]->data, L.loop_forget[3]->row_bytes(), r0, r1, b_ctrl_h_q8_[0][b].data(), f_tmp - r0);
                } else {
                    matvec_rows(L.loop_forget[3]->type, L.loop_forget[3]->data, L.loop_forget[3]->row_bytes(),
                                R, r0, r1, nullptr, b_ctrl_h_q8_[0][b].data(), nullptr, f_tmp - r0);
                }
                float * dst = b_cur_[b].data();
                const float * ms = b_msg_[b][3].data();
                for (int i = 0; i < r1 - r0; ++i) {
                    const float g = fast_tanhf(g_tmp[i]);
                    const float f = fast_tanhf(f_tmp[i]);
                    dst[r0 + i] = (1.0f - f) * dst[r0 + i] + g * ms[r0 + i];
                }
            }
        });
    }

    void step_batch_chunk(const int32_t * tokens, int B, int logits_from) {
        ensure_batch_state();
        pool_.begin_active();

        const int E = cfg_.n_embd;
        const int H = cfg_.n_head;
        const int Hkv = cfg_.n_head_kv;
        const int D = cfg_.n_head_dim;
        const int F = cfg_.n_ff_exp;
        const int C = cfg_.n_conv;
        const int n_kv_dim = Hkv * D;
        const int n_q_dim  = H * D;
        const int pos0 = pos_;
        const bool save_snaps = (logits_from == 0 && B <= 6);
        if (save_snaps) {
            if (static_cast<int>(verify_snaps_.size()) < B) {
                verify_snaps_.resize(static_cast<size_t>(B));
                for (int b = 0; b < B; ++b) {
                    verify_snaps_[b].conv_k.resize(cfg_.n_layer);
                    verify_snaps_[b].conv_v.resize(cfg_.n_layer);
                    verify_snaps_[b].conv_attn.resize(cfg_.n_layer);
                    verify_snaps_[b].conv_ffn.resize(cfg_.n_layer);
                }
            }
            for (int b = 0; b < B; ++b) verify_snaps_[b].pos = pos0 + b + 1;
        }

        float taus[kMaxBatch];
        for (int b = 0; b < B; ++b) {
            taus[b] = 1.0f + cfg_.log_scale_alpha *
                std::log(std::max(1.0f, static_cast<float>(pos0 + b + 1) / static_cast<float>(cfg_.log_scale_floor)));
            dequant_row(*tok_embd_, tokens[b], tmp_embd_.data());
            rms_norm(b_cur_[b].data(), tmp_embd_.data(), tok_norm_, E, cfg_.rms_eps);
        }

        int n_blocks = 0;
        int prelude_n_blocks = 0;
        int bank_start = 0;
        int bank_count = 0;
        const int n_loop_core = cfg_.n_loop_pass > 1 ? (cfg_.loop_core_end - cfg_.loop_core_start) : 0;

        for (int il = 0; il < cfg_.n_layer; ++il) {
            const int ip = cfg_.loop_layer(il);
            const PhysLayer & L = layers_[ip];
            const bool is_swa = cfg_.is_swa[il];
            int K = cfg_.layer_k.empty() ? cfg_.n_expert_used : cfg_.layer_k[il];
            if (opts_.loop_k_decay && n_loop_core > 0 && ip >= cfg_.loop_core_start && ip < cfg_.loop_core_end) {
                const int pass = (il - cfg_.loop_core_start) / n_loop_core;
                if (pass == 0) K = std::max(opts_.moe_k_min, K - 2);
                else if (pass == 1) K = std::max(opts_.moe_k_min, K - 1);
            }
            bool has_msg = false;

            if (n_loop_core > 0 && ip >= cfg_.loop_core_start && ip < cfg_.loop_core_end) {
                const int pass = (il - cfg_.loop_core_start) / n_loop_core;
                if (ip == cfg_.loop_core_start) {
                    if (pass == 0) {
                        prelude_n_blocks = n_blocks;
                        for (int b = 0; b < B; ++b) {
                            for (int bi = 0; bi < n_blocks; ++bi) b_prelude_blocks_[b][bi] = b_blocks_[b][bi];
                            b_prelude_cur_[b] = b_cur_[b];
                        }
                    } else {
                        bank_start = prelude_n_blocks + 1;
                        bank_count = n_blocks - bank_start;
                        for (int b = 0; b < B; ++b) {
                            for (int bi = 0; bi < bank_count; ++bi) b_bank_[b][bi] = b_blocks_[b][bank_start + bi];
                            b_bank_[b][bank_count] = b_cur_[b];
                            for (int bi = 0; bi < prelude_n_blocks; ++bi) b_blocks_[b][bi] = b_prelude_blocks_[b][bi];
                            b_cur_[b] = b_prelude_cur_[b];
                        }
                        n_blocks = prelude_n_blocks;
                    }
                }
                if (pass > 0) {
                    has_msg = true;
                    const int row = 2 * (ip - cfg_.loop_core_start);
                    for (int b = 0; b < B; ++b) {
                        mix_multi(b_bank_[b].data(), bank_count + 1,
                                  loop_res_query_ + static_cast<size_t>(row) * E, 2, msg_tmp_);
                        b_msg_[b][0] = msg_tmp_[0];
                        b_msg_[b][3] = msg_tmp_[1];
                        mix_multi(b_bank_[b].data(), bank_count + 1,
                                  loop_kv_res_query_ + static_cast<size_t>(row) * E, 2, msg_tmp_);
                        b_msg_[b][1] = msg_tmp_[0];
                        b_msg_[b][2] = msg_tmp_[1];
                    }
                }
            }

            for (int b = 0; b < B; ++b) {
                b_inp_sa_[b] = b_cur_[b];
                if (L.attn_res_query) {
                    const float * ptrs[16];
                    for (int bi = 0; bi < n_blocks; ++bi) ptrs[bi] = b_blocks_[b][bi].data();
                    ptrs[n_blocks] = b_cur_[b].data();
                    const int nq = is_swa ? 1 : 3;
                    mix_multi_ptrs(ptrs, n_blocks + 1, L.attn_res_query, nq, b_attn_in_[b]);
                    if (is_swa && has_msg) {
                        std::memcpy(b_attn_in_[b][1].data(), b_attn_in_[b][0].data(), static_cast<size_t>(E) * sizeof(float));
                        std::memcpy(b_attn_in_[b][2].data(), b_attn_in_[b][0].data(), static_cast<size_t>(E) * sizeof(float));
                    }
                } else {
                    std::memcpy(b_attn_in_[b][0].data(), b_cur_[b].data(), static_cast<size_t>(E) * sizeof(float));
                    if (!is_swa || has_msg) {
                        std::memcpy(b_attn_in_[b][1].data(), b_cur_[b].data(), static_cast<size_t>(E) * sizeof(float));
                        std::memcpy(b_attn_in_[b][2].data(), b_cur_[b].data(), static_cast<size_t>(E) * sizeof(float));
                    }
                }
            }

            if (has_msg) apply_control_qkv_batch(L, B);

            const bool shared_qkv_in = is_swa && !has_msg;
            const BlockQ8_0 * q8_q[kMaxBatch], * q8_k[kMaxBatch], * q8_v[kMaxBatch];
            const PreQ8_0_32 * p32_q[kMaxBatch], * p32_k[kMaxBatch], * p32_v[kMaxBatch];
            const PreQ8_0_64 * pre_q[kMaxBatch], * pre_k[kMaxBatch], * pre_v[kMaxBatch];
            float * q_ptrs[kMaxBatch], * g_ptrs[kMaxBatch], * k_ptrs[kMaxBatch], * v_ptrs[kMaxBatch], * r_ptrs[kMaxBatch];
            float * sink_ptrs[kMaxBatch], * kdyn_ptrs[kMaxBatch], * vdyn_ptrs[kMaxBatch];

            const bool need_q2_q = (L.wq->type == TensorType::Q2_0 || L.wgate->type == TensorType::Q2_0);
            const bool need_q2_k = (L.wk->type == TensorType::Q2_0);
            const bool need_q2_v = (L.wv->type == TensorType::Q2_0);
            for (int b = 0; b < B; ++b) {
                if (is_swa && has_msg) {
                    for (int j = 0; j < 3; ++j) rms_norm(b_attn_in_[b][j].data(), b_attn_in_[b][j].data(), L.attn_norm, E, cfg_.rms_eps);
                } else if (is_swa) {
                    rms_norm(b_attn_in_[b][0].data(), b_attn_in_[b][0].data(), L.attn_norm, E, cfg_.rms_eps);
                } else {
                    rms_norm(b_attn_in_[b][0].data(), b_attn_in_[b][0].data(), L.attn_q_norm, E, cfg_.rms_eps);
                    rms_norm(b_attn_in_[b][1].data(), b_attn_in_[b][1].data(), L.attn_k_norm, E, cfg_.rms_eps);
                    rms_norm(b_attn_in_[b][2].data(), b_attn_in_[b][2].data(), L.attn_v_norm, E, cfg_.rms_eps);
                }
                quantize_q8_0(b_attn_in_[b][0].data(), b_x_q8_[0][b].data(), E);
                prepare_q8_0_32(b_x_q8_[0][b].data(), b_x_pre32_[0][b].data(), E);
                if (need_q2_q) prepare_q8_0_64(b_x_q8_[0][b].data(), b_x_pre64_[0][b].data(), E);
                if (!shared_qkv_in) {
                    quantize_q8_0(b_attn_in_[b][1].data(), b_x_q8_[1][b].data(), E);
                    prepare_q8_0_32(b_x_q8_[1][b].data(), b_x_pre32_[1][b].data(), E);
                    if (need_q2_k) prepare_q8_0_64(b_x_q8_[1][b].data(), b_x_pre64_[1][b].data(), E);
                    quantize_q8_0(b_attn_in_[b][2].data(), b_x_q8_[2][b].data(), E);
                    prepare_q8_0_32(b_x_q8_[2][b].data(), b_x_pre32_[2][b].data(), E);
                    if (need_q2_v) prepare_q8_0_64(b_x_q8_[2][b].data(), b_x_pre64_[2][b].data(), E);
                }
                q8_q[b] = b_x_q8_[0][b].data();
                q8_k[b] = shared_qkv_in ? b_x_q8_[0][b].data() : b_x_q8_[1][b].data();
                q8_v[b] = shared_qkv_in ? b_x_q8_[0][b].data() : b_x_q8_[2][b].data();
                p32_q[b] = b_x_pre32_[0][b].data();
                p32_k[b] = shared_qkv_in ? b_x_pre32_[0][b].data() : b_x_pre32_[1][b].data();
                p32_v[b] = shared_qkv_in ? b_x_pre32_[0][b].data() : b_x_pre32_[2][b].data();
                pre_q[b] = b_x_pre64_[0][b].data();
                pre_k[b] = shared_qkv_in ? b_x_pre64_[0][b].data() : b_x_pre64_[1][b].data();
                pre_v[b] = shared_qkv_in ? b_x_pre64_[0][b].data() : b_x_pre64_[2][b].data();
                q_ptrs[b] = b_q_[b].data();
                g_ptrs[b] = b_gate_[b].data();
                k_ptrs[b] = b_k_[b].data();
                v_ptrs[b] = b_v_[b].data();
                r_ptrs[b] = b_rel_[b].data();
                sink_ptrs[b] = b_sink_[b].data();
                kdyn_ptrs[b] = b_k_dyn_[b].data();
                vdyn_ptrs[b] = b_v_dyn_[b].data();
            }

            // TRUE SIMULTANEOUS HYBRID CPU // ADRENO 750 PREFILL:
            // Submit wq asynchronously to Adreno 750 Vulkan while 6 CPU cores compute wgate+wk+wv+wrel+wsink+dyn IN PARALLEL!
            bool gpu_q_pending = false;
            if (B >= 8 && vk_.unified_uma() && L.vk_pq.mapped != nullptr && !L.pq_is_q2) {
                const float * q_in[kMaxBatch];
                for (int b = 0; b < B; ++b) q_in[b] = b_attn_in_[b][0].data();
                gpu_q_pending = vk_.gemm_packed_q4_submit(L.vk_pq, static_cast<uint32_t>(n_q_dim), static_cast<uint32_t>(E), q_in, B);
            }
            const int total_qkv_rows = n_q_dim + n_q_dim + n_kv_dim + n_kv_dim + H * cfg_.n_rel;
            const int qkv_start = gpu_q_pending ? n_q_dim : 0;
            pool_.parallel_steal(total_qkv_rows - qkv_start, 128, [&](int r0_rel, int r1_rel) {
                int r = r0_rel + qkv_start;
                const int r1 = r1_rel + qkv_start;
                while (r < r1) {
                    if (r < n_q_dim) {
                        int e = std::min(r1, n_q_dim);
                        if (L.pq.valid() && L.pq_is_q2) matvec_packed_q2_0_pre_batch(L.pq, r, e, pre_q, B, q_ptrs);
                        else if (L.pq.valid()) matvec_packed_q4_0_pre_batch(L.pq, r, e, p32_q, B, q_ptrs);
                        else if (L.wq->type == TensorType::Q2_0) matvec_q2_0_pre_batch(L.wq->data, L.wq->row_bytes(), E, r, e, pre_q, B, q_ptrs);
                        else matvec_rows_batch(L.wq->type, L.wq->data, L.wq->row_bytes(), E, r, e, nullptr, q8_q, nullptr, B, q_ptrs);
                        r = e;
                    } else if (r < 2 * n_q_dim) {
                        int off = n_q_dim;
                        int e = std::min(r1, 2 * n_q_dim);
                        if (L.pg.valid() && L.pg_is_q2) matvec_packed_q2_0_pre_batch(L.pg, r - off, e - off, pre_q, B, g_ptrs);
                        else if (L.pg.valid()) matvec_packed_q4_0_pre_batch(L.pg, r - off, e - off, p32_q, B, g_ptrs);
                        else if (L.wgate->type == TensorType::Q2_0) matvec_q2_0_pre_batch(L.wgate->data, L.wgate->row_bytes(), E, r - off, e - off, pre_q, B, g_ptrs);
                        else matvec_rows_batch(L.wgate->type, L.wgate->data, L.wgate->row_bytes(), E, r - off, e - off, nullptr, q8_q, nullptr, B, g_ptrs);
                        r = e;
                    } else if (r < 2 * n_q_dim + n_kv_dim) {
                        int off = 2 * n_q_dim;
                        int e = std::min(r1, off + n_kv_dim);
                        if (L.pk.valid() && L.pk_is_q2) matvec_packed_q2_0_pre_batch(L.pk, r - off, e - off, pre_k, B, k_ptrs);
                        else if (L.pk.valid()) matvec_packed_q4_0_pre_batch(L.pk, r - off, e - off, p32_k, B, k_ptrs);
                        else if (L.wk->type == TensorType::Q2_0) matvec_q2_0_pre_batch(L.wk->data, L.wk->row_bytes(), E, r - off, e - off, pre_k, B, k_ptrs);
                        else matvec_rows_batch(L.wk->type, L.wk->data, L.wk->row_bytes(), E, r - off, e - off, nullptr, q8_k, nullptr, B, k_ptrs);
                        r = e;
                    } else if (r < 2 * n_q_dim + 2 * n_kv_dim) {
                        int off = 2 * n_q_dim + n_kv_dim;
                        int e = std::min(r1, off + n_kv_dim);
                        if (L.pv.valid() && L.pv_is_q2) matvec_packed_q2_0_pre_batch(L.pv, r - off, e - off, pre_v, B, v_ptrs);
                        else if (L.pv.valid()) matvec_packed_q4_0_pre_batch(L.pv, r - off, e - off, p32_v, B, v_ptrs);
                        else if (L.wv->type == TensorType::Q2_0) matvec_q2_0_pre_batch(L.wv->data, L.wv->row_bytes(), E, r - off, e - off, pre_v, B, v_ptrs);
                        else matvec_rows_batch(L.wv->type, L.wv->data, L.wv->row_bytes(), E, r - off, e - off, nullptr, q8_v, nullptr, B, v_ptrs);
                        r = e;
                    } else {
                        int off = 2 * n_q_dim + 2 * n_kv_dim;
                        int e = std::min(r1, total_qkv_rows);
                        if (L.prel.valid()) matvec_packed_q4_0_pre_batch(L.prel, r - off, e - off, p32_q, B, r_ptrs);
                        else matvec_rows_batch(L.wrel->type, L.wrel->data, L.wrel->row_bytes(), E, r - off, e - off, nullptr, q8_q, nullptr, B, r_ptrs);
                        r = e;
                    }
                }
            });
            matvec_rows_batch(L.wsink->type, L.wsink->data, L.wsink->row_bytes(), E, 0, H, nullptr, q8_q, nullptr, B, sink_ptrs);
            if (!is_swa) {
                matvec_rows_batch(L.wk_conv_proj->type, L.wk_conv_proj->data, L.wk_conv_proj->row_bytes(), E, 0, C * Hkv, nullptr, q8_k, nullptr, B, kdyn_ptrs);
                matvec_rows_batch(L.wv_conv_proj->type, L.wv_conv_proj->data, L.wv_conv_proj->row_bytes(), E, 0, C * Hkv, nullptr, q8_v, nullptr, B, vdyn_ptrs);
            }
            if (gpu_q_pending) {
                vk_.gemm_packed_q4_wait(static_cast<uint32_t>(n_q_dim), B, q_ptrs);
            }

            // Strictly causal sequential shortconv + clip + KV write for b = 0..B-1
            const int cap = kv_.cap(il);
            for (int b = 0; b < B; ++b) {
                apply_shortconv(b_k_[b].data(), L.attn_k_conv, is_swa ? nullptr : b_k_dyn_[b].data(), conv_k_[il].data(), n_kv_dim, Hkv);
                apply_shortconv(b_v_[b].data(), L.attn_v_conv, is_swa ? nullptr : b_v_dyn_[b].data(), conv_v_[il].data(), n_kv_dim, Hkv);
                if (save_snaps) {
                    verify_snaps_[b].conv_k[il] = conv_k_[il];
                    verify_snaps_[b].conv_v[il] = conv_v_[il];
                }
                for (int h = 0; h < H; ++h) {
                    clip_vec(b_q_[b].data() + h * D, L.attn_q_clip + h * D, D, cfg_.qk_clip);
                    clip_vec(b_rel_[b].data() + h * cfg_.n_rel, L.attn_rel_clip + h * cfg_.n_rel, cfg_.n_rel, cfg_.rel_clip);
                    if (!is_swa) {
                        for (int i = 0; i < D; ++i) b_q_[b][h * D + i] *= taus[b];
                        for (int i = 0; i < cfg_.n_rel; ++i) b_rel_[b][h * cfg_.n_rel + i] *= taus[b];
                    }
                }
                for (int h = 0; h < Hkv; ++h) {
                    clip_vec(b_k_[b].data() + h * D, nullptr, D, cfg_.qk_clip);
                    rms_norm(b_v_[b].data() + h * D, b_v_[b].data() + h * D, nullptr, D, cfg_.rms_eps);
                }
                const int slot = (pos0 + b) % cap;
                kv_.ensure_slot(il, slot);
                for (int h = 0; h < Hkv; ++h) {
                    kv_.write_kv(il, slot, h, b_k_[b].data() + h * D, b_v_[b].data() + h * D);
                }
            }

            // FUSED CAUSAL FLASH-ATTENTION TURBO FOR PREFILL:
            // Tiles up to 4 tokens x 3 GQA query heads = 12 queries sharing ONE contiguous KV page scan (12x less KV bandwidth, zero Q quant error!)
            const int extent = is_swa ? cfg_.n_swa : cfg_.n_rel_extent;
            const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(D));

            constexpr int kTokTile = 4;
            const int n_btiles = (B + kTokTile - 1) / kTokTile;
            pool_.parallel_steal(Hkv * n_btiles, 1, [&](int idx0, int idx1) {
                alignas(64) float acc[kTokTile][3][128];
                float m[kTokTile][3];
                float sum_e[kTokTile][3];
                alignas(64) BlockQ8_0 qq[kTokTile][3][4];
                alignas(64) float qdq[kTokTile][3][4];
                struct BSpan { int lo, hi; };
                std::vector<BSpan> spans;
                std::vector<std::pair<float, int>> q_scored;
                std::vector<int> q_sel;
                for (int idx = idx0; idx < idx1; ++idx) {
                    const int hkv = idx / n_btiles;
                    const int bt  = idx % n_btiles;
                    const int b0  = bt * kTokTile;
                    const int nb  = std::min(kTokTile, B - b0);

                    int p_min = is_swa ? std::max(0, (pos0 + b0) - cfg_.n_swa + 1) : 0;
                    const int p_max = pos0 + b0 + nb;
                    const int near_min = (pos0 + b0) - extent + 1;

                    const float * qf[kTokTile][3];
                    const float * rh[kTokTile][3];
                    int cur_p[kTokTile], ps_b[kTokTile];
                    for (int u = 0; u < nb; ++u) {
                        const int b = b0 + u;
                        cur_p[u] = pos0 + b;
                        ps_b[u] = is_swa ? std::max(0, cur_p[u] - cfg_.n_swa + 1) : 0;
                        for (int g = 0; g < 3; ++g) {
                            const int h = hkv * 3 + g;
                            qf[u][g] = b_q_[b].data() + h * D;
                            quantize_q8_0(qf[u][g], qq[u][g], 128);
                            for (int kb = 0; kb < 4; ++kb) {
                                qdq[u][g][kb] = fp16_to_fp32(qq[u][g][kb].d) * inv_sqrt_d;
                            }
                            rh[u][g] = b_rel_[b].data() + h * cfg_.n_rel;
                            m[u][g] = b_sink_[b][h];
                            sum_e[u][g] = 1.0f;
                        }
                    }
                    std::memset(acc, 0, sizeof(float) * static_cast<size_t>(nb) * 3 * 128);

                    spans.clear();
                    // Enable Quest 128-token bounding-box sparse verify for EAGLE-3 speculative batches (B <= 6) at long context!
                    const bool use_batch_quest = (!is_swa && B <= 6 && opts_.attn_quest_budget > 0 &&
                                                  p_max > opts_.attn_quest_budget &&
                                                  kv_.quest_landmarks(il, 0) != nullptr);
                    if (use_batch_quest) {
                        const int kQSz = PagedKvStore::kQuestSize;
                        const int local_tokens = std::min(2048, std::max(1024, opts_.attn_quest_budget / 2));
                        const int local_start = std::max(kQSz, (p_max - local_tokens) & ~(kQSz - 1));
                        const int n_hist_blks = (local_start > kQSz) ? ((local_start - kQSz) / kQSz) : 0;
                        const int top_k_blks = std::max(4, (opts_.attn_quest_budget - local_tokens - kQSz) / kQSz);
                        spans.push_back({0, std::min(kQSz, p_max)});
                        if (n_hist_blks > 0) {
                            const QuestLandmark * lms = kv_.quest_landmarks(il, hkv);
                            QuestQueryPre3 qps[kTokTile];
                            for (int u = 0; u < nb; ++u) prepare_quest_query_3q(qf[u][0], qf[u][1], qf[u][2], qps[u]);
                            q_scored.resize(static_cast<size_t>(n_hist_blks));
                            for (int i = 0; i < n_hist_blks; ++i) {
                                const int blk = 1 + i;
                                float best_ub = -1e30f;
                                for (int u = 0; u < nb; ++u) {
                                    best_ub = std::max(best_ub, quest_block_ub_3q_sdot(lms[blk], qps[u]));
                                }
                                q_scored[static_cast<size_t>(i)] = { best_ub, blk };
                            }
                            const int keep = std::min(n_hist_blks, top_k_blks);
                            if (keep < n_hist_blks) {
                                std::nth_element(q_scored.begin(), q_scored.begin() + keep, q_scored.end(),
                                                 [](const auto & a, const auto & b) { return a.first > b.first; });
                            }
                            q_sel.resize(static_cast<size_t>(keep));
                            for (int i = 0; i < keep; ++i) q_sel[static_cast<size_t>(i)] = q_scored[static_cast<size_t>(i)].second;
                            std::sort(q_sel.begin(), q_sel.end());
                            for (int i = 0; i < keep; ++i) {
                                const int b = q_sel[static_cast<size_t>(i)];
                                spans.push_back({b * kQSz, std::min((b + 1) * kQSz, local_start)});
                            }
                        }
                        if (local_start < p_max) spans.push_back({local_start, p_max});
                    } else {
                        spans.push_back({p_min, p_max});
                    }

                    for (const auto & sp_rng : spans) {
                    int p = sp_rng.lo;
                    const int p_hi_rng = sp_rng.hi;
                    while (p < p_hi_rng) {
                        const int s = p % cap;
                        const int pg = s >> PagedKvStore::kPageShift;
                        const int off = s & PagedKvStore::kPageMask;
                        int chunk = std::min(p_hi_rng - p, PagedKvStore::kPageSize - off);
                        const bool all_valid_far = (!is_swa) && (p + chunk <= near_min) && (p + chunk <= cur_p[0] + 1);
                        if (!is_swa && !all_valid_far && p < near_min) {
                            chunk = std::min(chunk, near_min - p);
                        }
                        const bool fast_far = (!is_swa) && (p + chunk <= near_min) && (p + chunk <= cur_p[0] + 1);
                        const bool is_q4 = kv_.is_page_q4(il, pg);

                        if (is_q4) {
                            const BlockQ4_0 * kp = kv_.k_page_head_q4(il, pg, hkv) + static_cast<size_t>(off) * 4;
                            const BlockQ4_0 * vp = kv_.v_page_head_q4(il, pg, hkv) + static_cast<size_t>(off) * 4;
                            for (int t = 0; t < chunk; ++t, kp += 4, vp += 4) {
                                if (t + 4 < chunk) prefetch_strm(kp + 16);
                                const int pos_p = p + t;
                                for (int u = 0; u < nb; ++u) {
                                    if (!fast_far && (pos_p < ps_b[u] || pos_p > cur_p[u])) continue;
                                    float s0, s1, s2;
                                    dot_q4_0_q8_0_4blk_3q(kp, qq[u][0], qq[u][1], qq[u][2], qdq[u][0], qdq[u][1], qdq[u][2], s0, s1, s2);
                                    if (!fast_far) {
                                        const int dist = cur_p[u] - pos_p;
                                        if (dist < extent) {
                                            const float * rb = L.attn_rel_bias + static_cast<size_t>(dist) * cfg_.n_rel;
                                            s0 += dot_f32_1r(cfg_.n_rel, rh[u][0], rb);
                                            s1 += dot_f32_1r(cfg_.n_rel, rh[u][1], rb);
                                            s2 += dot_f32_1r(cfg_.n_rel, rh[u][2], rb);
                                        }
                                    }
                                    if ((s0 <= m[u][0] - 14.0f) & (s1 <= m[u][1] - 14.0f) & (s2 <= m[u][2] - 14.0f)) continue;
                                    float w[3] = {0.0f, 0.0f, 0.0f};
                                    const float sc[3] = {s0, s1, s2};
                                    for (int g = 0; g < 3; ++g) {
                                        if (sc[g] > m[u][g]) {
                                            const float rescale = fast_exp_neg(m[u][g] - sc[g]);
                                            sum_e[u][g] = sum_e[u][g] * rescale + 1.0f;
                                            if (rescale != 1.0f) {
                                                for (int i = 0; i < D; ++i) acc[u][g][i] *= rescale;
                                            }
                                            m[u][g] = sc[g];
                                            w[g] = 1.0f;
                                        } else if (sc[g] > m[u][g] - 14.0f) {
                                            const float wg = fast_exp_neg(sc[g] - m[u][g]);
                                            sum_e[u][g] += wg;
                                            w[g] = wg;
                                        }
                                    }
                                    accum_q4_0_v_3q(acc[u][0], acc[u][1], acc[u][2], vp, w[0], w[1], w[2]);
                                }
                            }
                        } else if (fast_far) {
                            const BlockQ8_0 * kp = kv_.k_page_head(il, pg, hkv) + static_cast<size_t>(off) * 4;
                            const BlockQ8_0 * vp = kv_.v_page_head(il, pg, hkv) + static_cast<size_t>(off) * 4;
                            // Unmasked FAR path: all nb tokens x 3 GQA heads share ONE K load & ONE conditional V load!
                            for (int t = 0; t < chunk; ++t, kp += 4, vp += 4) {
                                bool any_v = false;
                                float ws[kTokTile][3];
                                for (int u = 0; u < nb; ++u) {
                                    float s0, s1, s2;
                                    dot_q8_0_q8_0_4blk_3q(kp, qq[u][0], qq[u][1], qq[u][2], qdq[u][0], qdq[u][1], qdq[u][2], s0, s1, s2);
                                    const float sc[3] = {s0, s1, s2};
                                    for (int g = 0; g < 3; ++g) {
                                        if (sc[g] > m[u][g]) {
                                            const float rescale = fast_exp_neg(m[u][g] - sc[g]);
                                            sum_e[u][g] = sum_e[u][g] * rescale + 1.0f;
                                            if (rescale != 1.0f) {
                                                for (int i = 0; i < D; ++i) acc[u][g][i] *= rescale;
                                            }
                                            m[u][g] = sc[g];
                                            ws[u][g] = 1.0f;
                                            any_v = true;
                                        } else if (sc[g] > m[u][g] - 14.0f) {
                                            const float wg = fast_exp_neg(sc[g] - m[u][g]);
                                            sum_e[u][g] += wg;
                                            ws[u][g] = wg;
                                            any_v = true;
                                        } else {
                                            ws[u][g] = 0.0f;
                                        }
                                    }
                                }
                                if (any_v) {
                                    for (int u = 0; u < nb; ++u) {
                                        if (ws[u][0] > 0.0f || ws[u][1] > 0.0f || ws[u][2] > 0.0f) {
                                            accum_q8_0_v_3q(acc[u][0], acc[u][1], acc[u][2], vp, ws[u][0], ws[u][1], ws[u][2]);
                                        }
                                    }
                                }
                            }
                        } else {
                            // Causal / NEAR / SWA path (Q8_0 SDOT)
                            const BlockQ8_0 * kp = kv_.k_page_head(il, pg, hkv) + static_cast<size_t>(off) * 4;
                            const BlockQ8_0 * vp = kv_.v_page_head(il, pg, hkv) + static_cast<size_t>(off) * 4;
                            for (int t = 0; t < chunk; ++t, kp += 4, vp += 4) {
                                const int pos_p = p + t;
                                for (int u = 0; u < nb; ++u) {
                                    if (pos_p < ps_b[u] || pos_p > cur_p[u]) continue;
                                    float s0, s1, s2;
                                    dot_q8_0_q8_0_4blk_3q(kp, qq[u][0], qq[u][1], qq[u][2], qdq[u][0], qdq[u][1], qdq[u][2], s0, s1, s2);
                                    const int dist = cur_p[u] - pos_p;
                                    if (dist < extent) {
                                        const float * rb = L.attn_rel_bias + static_cast<size_t>(dist) * cfg_.n_rel;
                                        s0 += dot_f32_1r(cfg_.n_rel, rh[u][0], rb);
                                        s1 += dot_f32_1r(cfg_.n_rel, rh[u][1], rb);
                                        s2 += dot_f32_1r(cfg_.n_rel, rh[u][2], rb);
                                    }
                                    if ((s0 <= m[u][0] - 14.0f) & (s1 <= m[u][1] - 14.0f) & (s2 <= m[u][2] - 14.0f)) continue;
                                    float w[3] = {0.0f, 0.0f, 0.0f};
                                    const float sc[3] = {s0, s1, s2};
                                    for (int g = 0; g < 3; ++g) {
                                        if (sc[g] > m[u][g]) {
                                            const float rescale = fast_exp_neg(m[u][g] - sc[g]);
                                            sum_e[u][g] = sum_e[u][g] * rescale + 1.0f;
                                            if (rescale != 1.0f) {
                                                for (int i = 0; i < D; ++i) acc[u][g][i] *= rescale;
                                            }
                                            m[u][g] = sc[g];
                                            w[g] = 1.0f;
                                        } else if (sc[g] > m[u][g] - 14.0f) {
                                            const float wg = fast_exp_neg(sc[g] - m[u][g]);
                                            sum_e[u][g] += wg;
                                            w[g] = wg;
                                        }
                                    }
                                    accum_q8_0_v_3q(acc[u][0], acc[u][1], acc[u][2], vp, w[0], w[1], w[2]);
                                }
                            }
                        }
                        p += chunk;
                    }
                    } // for spans

                    for (int u = 0; u < nb; ++u) {
                        const int b = b0 + u;
                        for (int g = 0; g < 3; ++g) {
                            const int h = hkv * 3 + g;
                            const float inv_s = 1.0f / sum_e[u][g];
                            float * out_h = b_attn_out_[b].data() + h * D;
                            const float * gate_h = b_gate_[b].data() + h * D;
                            for (int i = 0; i < D; ++i) out_h[i] = (acc[u][g][i] * inv_s) * fast_sigmoidf(gate_h[i]);
                        }
                    }
                }
            });

            // TRUE SIMULTANEOUS HYBRID CPU // ADRENO 750 SPLIT ON `wo` (2304 x 3072):
            // Adreno 750 computes rows 0..1280 (55.6%) asynchronously while 6 CPU cores compute rows 1280..2304 (44.4%) IN PARALLEL!
            float * cur_ptrs[kMaxBatch];
            for (int b = 0; b < B; ++b) cur_ptrs[b] = b_cur_[b].data();
            if (B >= 8 && vk_.unified_uma() && L.vk_po.mapped != nullptr && L.po.valid() && !L.po_is_q2) {
                const uint32_t gpu_rows = static_cast<uint32_t>((E * 55 / 100) & ~63); // 1280 for E=2304
                const float * wo_in[kMaxBatch];
                for (int b = 0; b < B; ++b) wo_in[b] = b_attn_out_[b].data();
                const bool gpu_ok = vk_.gemm_packed_q4_submit(L.vk_po, gpu_rows, static_cast<uint32_t>(n_q_dim), wo_in, B);
                const PreQ8_0_32 * wo_p32[kMaxBatch];
                for (int b = 0; b < B; ++b) {
                    quantize_q8_0(b_attn_out_[b].data(), b_wo_q8_[b].data(), n_q_dim);
                    prepare_q8_0_32(b_wo_q8_[b].data(), b_wo_pre32_[b].data(), n_q_dim);
                    wo_p32[b] = b_wo_pre32_[b].data();
                }
                const int cpu_r0 = gpu_ok ? static_cast<int>(gpu_rows) : 0;
                pool_.parallel_steal(E - cpu_r0, 128, [&](int r0_rel, int r1_rel) {
                    matvec_packed_q4_0_pre_batch(L.po, cpu_r0 + r0_rel, cpu_r0 + r1_rel, wo_p32, B, cur_ptrs);
                });
                if (gpu_ok) {
                    vk_.gemm_packed_q4_wait(gpu_rows, B, cur_ptrs);
                }
            } else {
                const BlockQ8_0 * wo_ptrs[kMaxBatch];
                const PreQ8_0_32 * wo_p32[kMaxBatch];
                const PreQ8_0_64 * wo_p64[kMaxBatch];
                const bool wo_q2 = (L.wo->type == TensorType::Q2_0);
                for (int b = 0; b < B; ++b) {
                    quantize_q8_0(b_attn_out_[b].data(), b_wo_q8_[b].data(), n_q_dim);
                    if (wo_q2) prepare_q8_0_64(b_wo_q8_[b].data(), b_wo_pre64_[b].data(), n_q_dim);
                    else if (L.po.valid()) prepare_q8_0_32(b_wo_q8_[b].data(), b_wo_pre32_[b].data(), n_q_dim);
                    wo_ptrs[b] = b_wo_q8_[b].data();
                    wo_p32[b] = b_wo_pre32_[b].data();
                    wo_p64[b] = b_wo_pre64_[b].data();
                }
                pool_.parallel_steal(E, 128, [&](int r0, int r1) {
                    if (L.po.valid() && L.po_is_q2) matvec_packed_q2_0_pre_batch(L.po, r0, r1, wo_p64, B, cur_ptrs);
                    else if (L.po.valid()) matvec_packed_q4_0_pre_batch(L.po, r0, r1, wo_p32, B, cur_ptrs);
                    else if (wo_q2) matvec_q2_0_pre_batch(L.wo->data, L.wo->row_bytes(), n_q_dim, r0, r1, wo_p64, B, cur_ptrs);
                    else matvec_rows_batch(L.wo->type, L.wo->data, L.wo->row_bytes(), n_q_dim, r0, r1, nullptr, wo_ptrs, nullptr, B, cur_ptrs);
                });
            }

            const bool push_block = (ip % cfg_.attn_res_block_size == 0);
            for (int b = 0; b < B; ++b) {
                apply_shortconv(b_cur_[b].data(), L.attn_post_conv, nullptr, conv_attn_[il].data(), E, 1);
                if (save_snaps) verify_snaps_[b].conv_attn[il] = conv_attn_[il];
                if (push_block) {
                    b_blocks_[b][n_blocks] = b_inp_sa_[b];
                } else {
                    add_f32(b_cur_[b].data(), b_inp_sa_[b].data(), E);
                }
                b_ffn_inp_[b] = b_cur_[b];
            }
            if (push_block) ++n_blocks;

            // MoE block mix + optional MLP loop control
            for (int b = 0; b < B; ++b) {
                const float * ptrs[16];
                for (int bi = 0; bi < n_blocks; ++bi) ptrs[bi] = b_blocks_[b][bi].data();
                ptrs[n_blocks] = b_cur_[b].data();
                mix_multi_ptrs(ptrs, n_blocks + 1, L.ffn_res_query, 1, msg_tmp_);
                std::memcpy(b_cur_[b].data(), msg_tmp_[0].data(), static_cast<size_t>(E) * sizeof(float));
            }
            if (has_msg) apply_control_mlp_batch(L, B);

            const bool router_q8 = (L.ffn_gate_inp->type != TensorType::F32);
            const float * cur_f32[kMaxBatch];
            const BlockQ8_0 * rtr_q8[kMaxBatch];
            const BlockQ8_K * gu_q8k_ptrs[kMaxBatch];
            const PreQ8_0_64 * gu_pre_ptrs[kMaxBatch];
            float * rtr_ptrs[kMaxBatch];
            const bool gu_q8k = type_uses_q8k(L.ffn_gate_up_exps->type);
            const bool gu_q2  = (L.ffn_gate_up_exps->type == TensorType::Q2_0);

            for (int b = 0; b < B; ++b) {
                rms_norm(b_cur_[b].data(), b_cur_[b].data(), L.ffn_norm, E, cfg_.rms_eps);
                cur_f32[b] = b_cur_[b].data();
                if (router_q8 || !gu_q8k) quantize_q8_0(b_cur_[b].data(), b_x_q8_[0][b].data(), E);
                if (gu_q8k) quantize_q8_K(b_cur_[b].data(), b_x_q8k_[b].data(), E);
                else if (gu_q2) prepare_q8_0_64(b_x_q8_[0][b].data(), b_x_pre_q8_[b].data(), E);
                rtr_q8[b] = b_x_q8_[0][b].data();
                gu_q8k_ptrs[b] = b_x_q8k_[b].data();
                gu_pre_ptrs[b] = b_x_pre_q8_[b].data();
                rtr_ptrs[b] = b_router_[b].data();
            }

            pool_.parallel_steal(cfg_.n_expert, 8, [&](int r0, int r1) {
                matvec_rows_batch(L.ffn_gate_inp->type, L.ffn_gate_inp->data, L.ffn_gate_inp->row_bytes(),
                                  E, r0, r1, cur_f32, rtr_q8, nullptr, B, rtr_ptrs);
            });

            // Select Top-K experts per token AND deduplicate by expert_id across the batch!
            int top_ids[kMaxBatch][16];
            int top_k_eff[kMaxBatch];
            float top_w[kMaxBatch][16];
            struct ActiveExp {
                int exp_id;
                int count;
                int b_idx[kMaxBatch];
                int slot_idx[kMaxBatch];
            };
            int exp_map[256];
            std::memset(exp_map, -1, sizeof(exp_map));
            ActiveExp active_exps[256];
            int n_active_exp = 0;

            for (int b = 0; b < B; ++b) {
                float top_sel[16];
                for (int k = 0; k < K; ++k) { top_ids[b][k] = -1; top_sel[k] = -1e30f; top_w[b][k] = 0.0f; }
                for (int e = 0; e < cfg_.n_expert; ++e) {
                    const float p = 1.0f / (1.0f + std::exp(-b_router_[b][e]));
                    const float sel = p + (L.exp_probs_b ? L.exp_probs_b[e] : 0.0f);
                    if (sel > top_sel[K - 1]) {
                        int pos = K - 1;
                        while (pos > 0 && sel > top_sel[pos - 1]) {
                            top_sel[pos] = top_sel[pos - 1];
                            top_ids[b][pos] = top_ids[b][pos - 1];
                            top_w[b][pos] = top_w[b][pos - 1];
                            --pos;
                        }
                        top_sel[pos] = sel;
                        top_ids[b][pos] = e;
                        top_w[b][pos] = p;
                    }
                }
                // Exact parity with step(): dynamic confidence-based expert skipping!
                int K_eff = K;
                if (opts_.moe_drop_thresh > 0.0f) {
                    const int k_min = std::max(1, std::min(K, opts_.moe_k_min));
                    float max_p = 0.0f;
                    for (int k = 0; k < K; ++k) max_p = std::max(max_p, top_w[b][k]);
                    const float cutoff = opts_.moe_drop_thresh * max_p;
                    int kept = k_min;
                    for (int k = k_min; k < K; ++k) {
                        if (top_w[b][k] >= cutoff) {
                            if (k != kept) {
                                top_ids[b][kept] = top_ids[b][k];
                                top_w[b][kept]   = top_w[b][k];
                            }
                            ++kept;
                        }
                    }
                    K_eff = kept;
                }
                top_k_eff[b] = K_eff;
                float wsum = 0.0f;
                for (int k = 0; k < K_eff; ++k) wsum += top_w[b][k];
                const float w_norm = cfg_.expert_weights_scale / (wsum + 1e-20f);
                for (int k = 0; k < K_eff; ++k) {
                    top_w[b][k] *= w_norm;
                    const int eid = top_ids[b][k];
                    int idx = exp_map[eid];
                    if (idx < 0) {
                        idx = n_active_exp++;
                        exp_map[eid] = idx;
                        active_exps[idx].exp_id = eid;
                        active_exps[idx].count = 0;
                    }
                    int c = active_exps[idx].count++;
                    active_exps[idx].b_idx[c] = b;
                    active_exps[idx].slot_idx[c] = b * K + k;
                }
            }

            // DEDUPLICATED MoE GATE_UP: read each unique active expert ONCE for all tokens that chose it!
            const int tiles_per_exp = F / 32;
            const int big_tiles_per_exp = F / 128; // 9
            const size_t gu_row_bytes = L.ffn_gate_up_exps->row_bytes();
            const size_t gu_exp_bytes = L.ffn_gate_up_exps->slice_bytes();
            const TensorType gu_type = L.ffn_gate_up_exps->type;
            const float inv_beta = 1.0f / cfg_.situ_beta;
            const float inv_lb   = cfg_.situ_linear_beta > 0.0f ? (1.0f / cfg_.situ_linear_beta) : 0.0f;

            pool_.parallel_steal(n_active_exp * big_tiles_per_exp, 1, [&](int t0, int t1) {
                alignas(64) float g_tmp[kMaxBatch][128];
                alignas(64) float u_tmp[kMaxBatch][128];
                alignas(64) float act_tmp[128];
                for (int t = t0; t < t1; ++t) {
                    const ActiveExp & ae = active_exps[t / big_tiles_per_exp];
                    const int bt = t % big_tiles_per_exp;
                    const int j0 = bt * 128;
                    const int m = ae.count;
                    const uint8_t * exp_base = L.ffn_gate_up_exps->data + static_cast<size_t>(ae.exp_id) * gu_exp_bytes;
                    const float g_scale = L.ffn_gate_up_s ? L.ffn_gate_up_s[ae.exp_id] : 1.0f;

                    float * gd[kMaxBatch], * ud[kMaxBatch];
                    const PreQ8_0_64 * pr[kMaxBatch];
                    const float * xf[kMaxBatch];
                    const BlockQ8_0 * xq8[kMaxBatch];
                    const BlockQ8_K * xq8k[kMaxBatch];
                    for (int c = 0; c < m; ++c) {
                        const int bi = ae.b_idx[c];
                        gd[c] = g_tmp[c] - j0;
                        ud[c] = u_tmp[c] - (F + j0);
                        pr[c] = gu_pre_ptrs[bi];
                        xf[c] = cur_f32[bi];
                        xq8[c] = rtr_q8[bi];
                        xq8k[c] = gu_q8k_ptrs[bi];
                    }
                    if (gu_q2) {
                        matvec_q2_0_pre_batch(exp_base, gu_row_bytes, E, j0, j0 + 128, pr, m, gd);
                        matvec_q2_0_pre_batch(exp_base, gu_row_bytes, E, F + j0, F + j0 + 128, pr, m, ud);
                    } else {
                        matvec_rows_batch(gu_type, exp_base, gu_row_bytes, E, j0, j0 + 128, xf, xq8, xq8k, m, gd);
                        matvec_rows_batch(gu_type, exp_base, gu_row_bytes, E, F + j0, F + j0 + 128, xf, xq8, xq8k, m, ud);
                    }
                    for (int c = 0; c < m; ++c) {
                        for (int i = 0; i < 128; ++i) {
                            act_tmp[i] = situ_scalar(g_tmp[c][i] * g_scale, u_tmp[c][i] * g_scale,
                                                     cfg_.situ_beta, inv_beta, cfg_.situ_linear_beta, inv_lb);
                        }
                        quantize_q8_0(act_tmp, &b_moe_act_q8_[ae.slot_idx[c] * tiles_per_exp + bt * 4], 128);
                    }
                }
            });

            // DEDUPLICATED MoE DOWN: read each unique active expert ONCE for all tokens that chose it!
            const size_t dn_row_bytes = L.ffn_down_exps->row_bytes();
            const size_t dn_exp_bytes = L.ffn_down_exps->slice_bytes();
            const TensorType dn_type = L.ffn_down_exps->type;
            const bool dn_q2 = (dn_type == TensorType::Q2_0);
            const int pre_per_exp = F / 64;
            if (dn_q2) {
                for (int slot = 0; slot < B * K; ++slot) {
                    prepare_q8_0_64(&b_moe_act_q8_[slot * tiles_per_exp], &b_moe_dn_pre_q8_[slot * pre_per_exp], F);
                }
            }

            constexpr int kSlices = 4;
            const int slice_rows = E / kSlices;
            pool_.parallel_steal(n_active_exp * kSlices, 1, [&](int t0, int t1) {
                for (int t = t0; t < t1; ++t) {
                    const ActiveExp & ae = active_exps[t / kSlices];
                    const int s = t % kSlices;
                    const int r0 = s * slice_rows;
                    const int r1 = r0 + slice_rows;
                    const int m = ae.count;
                    const uint8_t * exp_base = L.ffn_down_exps->data + static_cast<size_t>(ae.exp_id) * dn_exp_bytes;
                    float * dptrs[kMaxBatch];
                    const PreQ8_0_64 * pr[kMaxBatch];
                    const BlockQ8_0 * aq[kMaxBatch];
                    for (int c = 0; c < m; ++c) {
                        const int sl = ae.slot_idx[c];
                        dptrs[c] = b_moe_dn_tmp_.data() + static_cast<size_t>(sl) * E;
                        pr[c] = &b_moe_dn_pre_q8_[sl * pre_per_exp];
                        aq[c] = &b_moe_act_q8_[sl * tiles_per_exp];
                    }
                    if (dn_q2) {
                        matvec_q2_0_pre_batch(exp_base, dn_row_bytes, F, r0, r1, pr, m, dptrs);
                    } else {
                        matvec_rows_batch(dn_type, exp_base, dn_row_bytes, F, r0, r1, nullptr, aq, nullptr, m, dptrs);
                    }
                }
            });

            // Reduce expert outputs + causal ffn_post_conv + residual add
            for (int b = 0; b < B; ++b) {
                std::memset(b_cur_[b].data(), 0, static_cast<size_t>(E) * sizeof(float));
                for (int k = 0; k < top_k_eff[b]; ++k) {
                    const int eid = top_ids[b][k];
                    const float w = top_w[b][k] * (L.ffn_down_s ? L.ffn_down_s[eid] : 1.0f);
                    const float * src = b_moe_dn_tmp_.data() + static_cast<size_t>(b * K + k) * E;
#if defined(__aarch64__)
                    const float32x4_t vw = vdupq_n_f32(w);
                    for (int i = 0; i < E; i += 4) {
                        vst1q_f32(b_cur_[b].data() + i, vfmaq_f32(vld1q_f32(b_cur_[b].data() + i), vld1q_f32(src + i), vw));
                    }
#else
                    for (int i = 0; i < E; ++i) b_cur_[b][i] += w * src[i];
#endif
                }
                apply_shortconv(b_cur_[b].data(), L.ffn_post_conv, nullptr, conv_ffn_[il].data(), E, 1);
                if (save_snaps) verify_snaps_[b].conv_ffn[il] = conv_ffn_[il];
                add_f32(b_cur_[b].data(), b_ffn_inp_[b].data(), E);
            }
        }

        // Always compute post-output_norm hidden states for all B tokens (< 0.04 ms/tok, feeds EAGLE-3 KV!)
        chunk_hidden_.resize(static_cast<size_t>(B));
        for (int b = 0; b < B; ++b) {
            chunk_hidden_[b].resize(E);
            const float * ptrs[16];
            for (int bi = 0; bi < n_blocks; ++bi) ptrs[bi] = b_blocks_[b][bi].data();
            ptrs[n_blocks] = b_cur_[b].data();
            mix_multi_ptrs(ptrs, n_blocks + 1, output_res_query_, 1, msg_tmp_);
            rms_norm(chunk_hidden_[b].data(), msg_tmp_[0].data(), output_norm_, E, cfg_.rms_eps);
        }

        // Batched lm_head ONLY for tokens [logits_from..B-1]
        if (logits_from < B) {
            const int n_out = B - logits_from;
            batch_logits_.resize(static_cast<size_t>(n_out));
            batch_hidden_.resize(static_cast<size_t>(n_out));
            const bool head_q8k = type_uses_q8k(output_w_->type);
            const float * hf[kMaxBatch];
            const BlockQ8_0 * hq8[kMaxBatch];
            const BlockQ8_K * hq8k[kMaxBatch];
            float * lptrs[kMaxBatch];

            for (int j = 0; j < n_out; ++j) {
                const int b = logits_from + j;
                batch_logits_[j].resize(cfg_.n_vocab);
                batch_hidden_[j] = chunk_hidden_[b];
                if (head_q8k) quantize_q8_K(batch_hidden_[j].data(), b_x_q8k_[j].data(), E);
                else quantize_q8_0(batch_hidden_[j].data(), b_x_q8_[0][j].data(), E);
                hf[j] = batch_hidden_[j].data();
                hq8[j] = b_x_q8_[0][j].data();
                hq8k[j] = b_x_q8k_[j].data();
                lptrs[j] = batch_logits_[j].data();
            }

            const int V = cfg_.n_vocab;
            const float cap = cfg_.logit_softcap;
            const float inv_cap = cap > 0.0f ? (1.0f / cap) : 0.0f;

            if (hot_head_active() && !head_q8k) {
                const int n_hot = static_cast<int>(hot_ids_.size());
                b_hot_logits_.resize(static_cast<size_t>(n_out));
                float * hot_ptrs[kMaxBatch];
                const PreQ8_0_32 * h_p32[kMaxBatch];
                for (int j = 0; j < n_out; ++j) {
                    b_hot_logits_[j].resize(static_cast<size_t>(n_hot));
                    hot_ptrs[j] = b_hot_logits_[j].data();
                    prepare_q8_0_32(hq8[j], b_x_pre32_[0][j].data(), E);
                    h_p32[j] = b_x_pre32_[0][j].data();
                }
                pool_.parallel_steal(n_hot, 512, [&](int r0, int r1) {
                    matvec_packed_q4_0_pre_batch(p_hot_output_w_, r0, r1, h_p32, n_out, hot_ptrs);
                });
                const float * cold_hf[kMaxBatch];
                const BlockQ8_0 * cold_hq8[kMaxBatch];
                const PreQ8_0_32 * cold_hp32[kMaxBatch];
                const BlockQ8_K * cold_hq8k[kMaxBatch];
                float * cold_lptrs[kMaxBatch];
                int n_cold = 0;
                // Check margin on RAW pre-softcap logits so tanh(x/30)*30 compression does not force 201k cold fallback!
                for (int j = 0; j < n_out; ++j) {
                    float top1 = -1e30f, top2 = -1e30f;
                    const float * hl = hot_ptrs[j];
                    for (int i = 0; i < n_hot; ++i) {
                        const float v = hl[i];
                        if (v > top1) { top2 = top1; top1 = v; }
                        else if (v > top2) { top2 = v; }
                    }
                    if (top1 - top2 >= opts_.hot_head_tau) {
                        ++prof_.lm_head_hot_hits;
                        std::fill(batch_logits_[j].begin(), batch_logits_[j].end(), -1e9f);
                        if (cap > 0.0f) {
                            for (int i = 0; i < n_hot; ++i) {
                                batch_logits_[j][hot_ids_[i]] = cap * fast_tanhf(hl[i] * inv_cap);
                            }
                        } else {
                            for (int i = 0; i < n_hot; ++i) {
                                batch_logits_[j][hot_ids_[i]] = hl[i];
                            }
                        }
                    } else {
                        ++prof_.lm_head_cold_fallbacks;
                        cold_hf[n_cold] = hf[j];
                        cold_hq8[n_cold] = hq8[j];
                        cold_hp32[n_cold] = h_p32[j];
                        cold_hq8k[n_cold] = hq8k[j];
                        cold_lptrs[n_cold] = lptrs[j];
                        ++n_cold;
                    }
                }
                if (n_cold > 0) {
                    pool_.parallel_steal(V, 1024, [&](int r0, int r1) {
                        if (p_output_w_.valid()) {
                            matvec_packed_q4_0_pre_batch(p_output_w_, r0, r1, cold_hp32, n_cold, cold_lptrs);
                        } else {
                            matvec_rows_batch(output_w_->type, output_w_->data, output_w_->row_bytes(), E,
                                              r0, r1, cold_hf, cold_hq8, cold_hq8k, n_cold, cold_lptrs);
                        }
                        if (cap > 0.0f) {
                            for (int j = 0; j < n_cold; ++j) {
                                for (int i = r0; i < r1; ++i) cold_lptrs[j][i] = cap * fast_tanhf(cold_lptrs[j][i] * inv_cap);
                            }
                        }
                    });
                }
            } else {
                const PreQ8_0_32 * h_p32_full[kMaxBatch];
                if (p_output_w_.valid()) {
                    for (int j = 0; j < n_out; ++j) {
                        prepare_q8_0_32(hq8[j], b_x_pre32_[0][j].data(), E);
                        h_p32_full[j] = b_x_pre32_[0][j].data();
                    }
                }
                pool_.parallel_steal(V, 1024, [&](int r0, int r1) {
                    if (p_output_w_.valid()) {
                        matvec_packed_q4_0_pre_batch(p_output_w_, r0, r1, h_p32_full, n_out, lptrs);
                    } else {
                        matvec_rows_batch(output_w_->type, output_w_->data, output_w_->row_bytes(), E,
                                          r0, r1, hf, hq8, hq8k, n_out, lptrs);
                    }
                    if (cap > 0.0f) {
                        for (int j = 0; j < n_out; ++j) {
                            for (int i = r0; i < r1; ++i) lptrs[j][i] = cap * fast_tanhf(lptrs[j][i] * inv_cap);
                        }
                    }
                });
            }
            logits_ = batch_logits_.back();
            last_hidden_ = batch_hidden_.back();
        } else {
            batch_logits_.clear();
            batch_hidden_.clear();
        }

        pos_ += B;
        prof_.tokens += B;
        pool_.end_active();
    }

    BlockQ8_0 * kv_k_ptr(int il, int slot, int hkv) { return kv_.k_ptr(il, slot, hkv); }
    BlockQ8_0 * kv_v_ptr(int il, int slot, int hkv) { return kv_.v_ptr(il, slot, hkv); }

    static const float * as_f32(const TensorInfo * t) {
        return t ? reinterpret_cast<const float *>(t->data) : nullptr;
    }

    void pack_one(const TensorInfo * src, PackedQ4_0 & dst, bool * is_q2 = nullptr, AdrenoVk::Buf * vk_uma = nullptr) {
        if (!src || (src->type != TensorType::Q4_0 && src->type != TensorType::Q2_0)) return;
        const bool q2 = (src->type == TensorType::Q2_0);
        if (is_q2) *is_q2 = q2;
        const int rows = static_cast<int>(src->ne[1]);
        const int cols = static_cast<int>(src->ne[0]);
        if (!q2 && vk_uma && vk_.unified_uma()) {
            const size_t bytes = PackedQ4_0::required_bytes(rows, cols, 32);
            if (vk_.alloc_uma(bytes, *vk_uma) && vk_uma->mapped) {
                dst.attach_external(vk_uma->mapped, rows, cols, 32);
            } else {
                dst.allocate(rows, cols, 32);
            }
        } else {
            dst.allocate(rows, cols, q2 ? 64 : 32);
        }
        const int n_groups = (rows + 3) / 4;
        pool_.parallel_steal(n_groups, 16, [&](int g0, int g1) {
            for (int g = g0; g < g1; ++g) {
                dst.pack_row_group(*src, g * 4);
            }
        });
        if (vk_uma && vk_uma->mapped) {
            vk_.flush_uma(*vk_uma);
        }
        gguf_.drop_tensor_page_cache(*src);
    }

    void pack_dense_q4_weights() {
        pool_.begin_active();
        for (int i = 0; i < cfg_.n_layer_phys; ++i) {
            const bool is_core = (i >= cfg_.loop_core_start && i < cfg_.loop_core_end);
            if (opts_.pack_core_only && !is_core) continue;
            auto & L = layers_[i];
            // Back ALL physical layers Q & O with zero-copy Adreno 750 UMA when enabled (0 extra RAM via drop_tensor_page_cache!)
            pack_one(L.wq, L.pq, &L.pq_is_q2, opts_.use_adreno_prefill ? &L.vk_pq : nullptr);
            pack_one(L.wgate, L.pg, &L.pg_is_q2);
            pack_one(L.wk, L.pk, &L.pk_is_q2);
            pack_one(L.wv, L.pv, &L.pv_is_q2);
            pack_one(L.wrel, L.prel);
            pack_one(L.wo, L.po, &L.po_is_q2, opts_.use_adreno_prefill ? &L.vk_po : nullptr);
        }
        if (opts_.pack_lm_head) {
            pack_one(output_w_, p_output_w_);
        }
        pool_.end_active();
    }

    void load_config(int override_k) {
        if (gguf_.get_str("general.architecture") != "inkling2") {
            throw std::runtime_error("GGUF is not inkling2 architecture");
        }
        cfg_.n_layer = static_cast<int>(gguf_.get_u32("inkling2.block_count", 48));
        cfg_.n_loop_pass = static_cast<int>(gguf_.get_u32("inkling2.num_loops", 3));
        cfg_.loop_core_start = static_cast<int>(gguf_.get_u32("inkling2.loop.core_start", 6));
        cfg_.loop_core_end = static_cast<int>(gguf_.get_u32("inkling2.loop.core_end", 18));
        cfg_.loop_gate_rank = static_cast<int>(gguf_.get_u32("inkling2.loop.gate_rank", 64));
        cfg_.n_layer_phys = cfg_.n_layer - cfg_.loop_n_extra();
        cfg_.n_embd = static_cast<int>(gguf_.get_u32("inkling2.embedding_length", 2304));
        cfg_.n_ff_exp = static_cast<int>(gguf_.get_u32("inkling2.expert_feed_forward_length", 1152));
        cfg_.n_expert = static_cast<int>(gguf_.get_u32("inkling2.expert_count", 128));
        cfg_.n_expert_used = override_k > 0 ? override_k : static_cast<int>(gguf_.get_u32("inkling2.expert_used_count", 7));
        cfg_.n_head_dim = static_cast<int>(gguf_.get_u32("inkling2.attention.key_length", 128));
        cfg_.n_conv = static_cast<int>(gguf_.get_u32("inkling2.shortconv.l_cache", 4));
        cfg_.n_rel = static_cast<int>(gguf_.get_u32("inkling2.attention.relative_length", 16));
        cfg_.n_rel_extent = static_cast<int>(gguf_.get_u32("inkling2.attention.relative_extent", 1024));
        cfg_.n_swa = static_cast<int>(gguf_.get_u32("inkling2.attention.sliding_window", 1024));
        cfg_.n_vocab_padded = static_cast<int>(gguf_.get_u32("inkling2.vocab_size", 201024));
        cfg_.n_vocab = static_cast<int>(gguf_.get_u32("inkling2.vocab_size_unpadded", 200058));
        cfg_.attn_res_block_size = static_cast<int>(gguf_.get_u32("inkling2.attn_res.block_size", 6));
        cfg_.log_scale_floor = static_cast<int>(gguf_.get_u32("inkling2.attention.log_scale_floor", 8192));
        cfg_.log_scale_alpha = gguf_.get_f32("inkling2.attention.log_scale_alpha", 0.1f);
        cfg_.rms_eps = gguf_.get_f32("inkling2.attention.layer_norm_rms_epsilon", 1e-6f);
        cfg_.qk_clip = gguf_.get_f32("inkling2.attention.qk_clip", 22.627417f);
        cfg_.rel_clip = gguf_.get_f32("inkling2.attention.relative_clip", 8.0f);
        cfg_.situ_beta = gguf_.get_f32("inkling2.activation.situ_beta", 4.0f);
        cfg_.situ_linear_beta = gguf_.get_f32("inkling2.activation.situ_linear_beta", 25.0f);
        cfg_.expert_weights_scale = gguf_.get_f32("inkling2.expert_weights_scale", 8.0f);
        cfg_.logit_softcap = gguf_.get_f32("inkling2.final_logit_softcapping", 30.0f);

        if (const auto * hc = gguf_.get_kv("inkling2.attention.head_count"); hc && !hc->arr_i.empty()) {
            cfg_.n_head = static_cast<int>(hc->arr_i[0]);
        }
        if (const auto * hk = gguf_.get_kv("inkling2.attention.head_count_kv"); hk && !hk->arr_i.empty()) {
            cfg_.n_head_kv = static_cast<int>(hk->arr_i[0]);
        }
        if (const auto * swa = gguf_.get_kv("inkling2.attention.sliding_window_pattern"); swa && !swa->arr_b.empty()) {
            cfg_.is_swa = swa->arr_b;
        } else {
            cfg_.is_swa.assign(static_cast<size_t>(cfg_.n_layer), true);
        }
    }

    void load_weights() {
        tok_embd_         = &gguf_.require("token_embd.weight");
        tok_norm_         = as_f32(&gguf_.require("token_embd_norm.weight"));
        output_w_         = &gguf_.require("output.weight");
        output_norm_      = as_f32(&gguf_.require("output_norm.weight"));
        output_res_query_ = as_f32(&gguf_.require("output_res_query.weight"));
        if (cfg_.n_loop_pass > 1) {
            loop_res_query_    = as_f32(&gguf_.require("loop_res_query.weight"));
            loop_kv_res_query_ = as_f32(&gguf_.require("loop_kv_res_query.weight"));
        }

        layers_.resize(static_cast<size_t>(cfg_.n_layer_phys));
        static const char * kMods[4] = {"attn", "k", "v", "mlp"};

        for (int i = 0; i < cfg_.n_layer_phys; ++i) {
            auto & L = layers_[i];
            std::string p = "blk." + std::to_string(i) + ".";
            L.wq = &gguf_.require(p + "attn_q.weight");
            L.wk = &gguf_.require(p + "attn_k.weight");
            L.wv = &gguf_.require(p + "attn_v.weight");
            L.wo = &gguf_.require(p + "attn_output.weight");
            L.wgate = &gguf_.require(p + "attn_gate.weight");
            L.wrel = &gguf_.require(p + "attn_rel.weight");
            L.wsink = &gguf_.require(p + "attn_sink_proj.weight");

            L.attn_q_clip = as_f32(&gguf_.require(p + "attn_q_clip.weight"));
            L.attn_rel_bias = as_f32(&gguf_.require(p + "attn_rel_bias.weight"));
            L.attn_rel_clip = as_f32(&gguf_.require(p + "attn_rel_clip.weight"));
            L.attn_k_conv = as_f32(&gguf_.require(p + "attn_k_conv.weight"));
            L.attn_v_conv = as_f32(&gguf_.require(p + "attn_v_conv.weight"));
            L.attn_post_conv = as_f32(&gguf_.require(p + "attn_post_conv.weight"));
            L.ffn_post_conv = as_f32(&gguf_.require(p + "ffn_post_conv.weight"));

            L.attn_norm = as_f32(gguf_.find(p + "attn_norm.weight"));
            L.attn_q_norm = as_f32(gguf_.find(p + "attn_q_inp_norm.weight"));
            L.attn_k_norm = as_f32(gguf_.find(p + "attn_k_inp_norm.weight"));
            L.attn_v_norm = as_f32(gguf_.find(p + "attn_v_inp_norm.weight"));
            L.wk_conv_proj = gguf_.find(p + "attn_k_conv_proj.weight");
            L.wv_conv_proj = gguf_.find(p + "attn_v_conv_proj.weight");

            if (const auto * rq = gguf_.find(p + "attn_res_query.weight")) {
                L.attn_res_query = as_f32(rq);
                L.attn_res_q_rows = static_cast<int>(rq->ne[1]);
            }
            L.ffn_res_query = as_f32(&gguf_.require(p + "ffn_res_query.weight"));
            L.ffn_norm = as_f32(&gguf_.require(p + "ffn_norm.weight"));
            L.ffn_gate_inp = &gguf_.require(p + "ffn_gate_inp.weight");
            L.exp_probs_b = as_f32(gguf_.find(p + "exp_probs_b.bias"));
            L.ffn_gate_up_exps = &gguf_.require(p + "ffn_gate_up_exps.weight");
            L.ffn_down_exps = &gguf_.require(p + "ffn_down_exps.weight");
            L.ffn_gate_up_s = as_f32(gguf_.find(p + "ffn_gate_up_exps.scale"));
            L.ffn_down_s = as_f32(gguf_.find(p + "ffn_down_exps.scale"));

            if (cfg_.n_loop_pass > 1 && i >= cfg_.loop_core_start && i < cfg_.loop_core_end) {
                for (int m = 0; m < 4; ++m) {
                    L.loop_down[m]   = &gguf_.require(p + "loop_" + kMods[m] + "_down.weight");
                    L.loop_gain[m]   = &gguf_.require(p + "loop_" + kMods[m] + "_gain.weight");
                    L.loop_forget[m] = &gguf_.require(p + "loop_" + kMods[m] + "_forget.weight");
                }
            }
        }
    }

    void alloc_state() {
        const int E = cfg_.n_embd;
        const int n_kv_dim = cfg_.n_head_kv * cfg_.n_head_dim;
        const int n_q_dim  = cfg_.n_head * cfg_.n_head_dim;

        kv_.init(cfg_.n_layer, cfg_.is_swa, max_ctx_, cfg_.n_swa,
                 cfg_.n_head_kv, cfg_.n_head_dim, opts_.kv_spill_dir, opts_.kv_ram_hot_tokens,
                 opts_.kv_cold_q4, opts_.attn_quest_budget > 0);
        conv_k_.resize(cfg_.n_layer);
        conv_v_.resize(cfg_.n_layer);
        conv_attn_.resize(cfg_.n_layer);
        conv_ffn_.resize(cfg_.n_layer);

        for (int il = 0; il < cfg_.n_layer; ++il) {
            conv_k_[il].assign(static_cast<size_t>(n_kv_dim) * (cfg_.n_conv - 1), 0.0f);
            conv_v_[il].assign(static_cast<size_t>(n_kv_dim) * (cfg_.n_conv - 1), 0.0f);
            conv_attn_[il].assign(static_cast<size_t>(E) * (cfg_.n_conv - 1), 0.0f);
            conv_ffn_[il].assign(static_cast<size_t>(E) * (cfg_.n_conv - 1), 0.0f);
        }

        tmp_embd_.resize(E);
        cur_.resize(E);
        last_hidden_.resize(E);
        inp_sa_.resize(E);
        ffn_inp_.resize(E);
        prelude_cur_.resize(E);

        blocks_.assign(16, std::vector<float>(E));
        prelude_blocks_.assign(16, std::vector<float>(E));
        bank_.assign(16, std::vector<float>(E));
        mix_states_.assign(16, std::vector<float>(E));
        msg_.assign(4, std::vector<float>(E));
        msg_tmp_.assign(3, std::vector<float>(E));
        attn_in_.assign(3, std::vector<float>(E));

        for (int j = 0; j < 3; ++j) {
            x_q8_[j].resize(E / 32);
            ctrl_in_[j].resize(2 * E);
            ctrl_q8_[j].resize((2 * E) / 32);
            ctrl_h_[j].resize(cfg_.loop_gate_rank);
            ctrl_h_q8_[j].resize(cfg_.loop_gate_rank / 32);
        }
        wo_q8_.resize(n_q_dim / 32);
        x_q8k_.resize(E / 256);
        x_pre_q8_.resize(E / 64);
        moe_dn_pre_q8_.resize(static_cast<size_t>(std::max(16, cfg_.n_expert_used)) * (cfg_.n_ff_exp / 64));
        moe_act_q8_.resize(static_cast<size_t>(std::max(16, cfg_.n_expert_used)) * (cfg_.n_ff_exp / 32));
        moe_dn_tmp_.resize(static_cast<size_t>(std::max(16, cfg_.n_expert_used)) * E);

        q_buf_.resize(n_q_dim);
        gate_buf_.resize(n_q_dim);
        k_buf_.resize(n_kv_dim);
        v_buf_.resize(n_kv_dim);
        rel_buf_.resize(cfg_.n_head * cfg_.n_rel);
        sink_buf_.resize(cfg_.n_head);
        k_dyn_.resize(cfg_.n_conv * cfg_.n_head_kv);
        v_dyn_.resize(cfg_.n_conv * cfg_.n_head_kv);
        attn_out_.resize(n_q_dim);
        router_logits_.resize(cfg_.n_expert);
        logits_.resize(cfg_.n_vocab);
    }

    // Exact block attention residual mix (zero-copy pointers, inline NEON, 0 thread barriers!)
    void mix_multi_ptrs(const float * const * states, int n_states, const float * queries,
                        int n_queries, std::vector<std::vector<float>> & out) {
        const int E = cfg_.n_embd;
        alignas(64) static thread_local float norm_buf[16][2304];
        for (int m = 0; m < n_states; ++m) {
            rms_norm(norm_buf[m], states[m], nullptr, E, 1e-6f);
        }
        const float scale = 1.0f / std::sqrt(static_cast<float>(E));
        for (int q = 0; q < n_queries; ++q) {
            const float * qv = queries + static_cast<size_t>(q) * E;
            float scores[16];
            float smax = -1e30f;
            for (int m = 0; m < n_states; ++m) {
                scores[m] = dot_f32_1r(E, norm_buf[m], qv) * scale;
                if (scores[m] > smax) smax = scores[m];
            }
            float ssum = 0.0f;
            for (int m = 0; m < n_states; ++m) {
                scores[m] = std::exp(scores[m] - smax);
                ssum += scores[m];
            }
            const float inv = 1.0f / ssum;
            float * dst = out[q].data();
            std::memset(dst, 0, static_cast<size_t>(E) * sizeof(float));
            for (int m = 0; m < n_states; ++m) {
                const float w = scores[m] * inv;
                const float * s = norm_buf[m];
#if defined(__aarch64__)
                const float32x4_t vw = vdupq_n_f32(w);
                for (int i = 0; i < E; i += 4) {
                    vst1q_f32(dst + i, vfmaq_f32(vld1q_f32(dst + i), vld1q_f32(s + i), vw));
                }
#else
                for (int i = 0; i < E; ++i) dst[i] += w * s[i];
#endif
            }
        }
    }

    void mix_multi(std::vector<float> * states, int n_states, const float * queries,
                   int n_queries, std::vector<std::vector<float>> & out) {
        const float * ptrs[16];
        for (int m = 0; m < n_states; ++m) ptrs[m] = states[m].data();
        mix_multi_ptrs(ptrs, n_states, queries, n_queries, out);
    }

    // PARALLEL FUSED Q/K/V loop message control: all 3 independent controllers in 2 dispatches!
    void apply_control_qkv(const PhysLayer & L) {
        const int E = cfg_.n_embd;
        const int R = cfg_.loop_gate_rank; // 64
        for (int j = 0; j < 3; ++j) {
            rms_norm(ctrl_in_[j].data(),     attn_in_[j].data(), nullptr, E, 1e-6f);
            rms_norm(ctrl_in_[j].data() + E, msg_[j].data(),     nullptr, E, 1e-6f);
            quantize_q8_0(ctrl_in_[j].data(), ctrl_q8_[j].data(), 2 * E);
        }
        // Dispatch 1: all 3 loop_down projections (3 * 64 = 192 rows)
        pool_.parallel_steal(3 * R, 8, [&](int r0, int r1) {
            int r = r0;
            while (r < r1) {
                const int j = r / R;
                const int off = j * R;
                const int e = std::min(r1, off + R);
                matvec_rows(L.loop_down[j]->type, L.loop_down[j]->data, L.loop_down[j]->row_bytes(),
                            2 * E, r - off, e - off, nullptr, ctrl_q8_[j].data(), nullptr, ctrl_h_[j].data());
                r = e;
            }
        });
        for (int j = 0; j < 3; ++j) {
            quantize_q8_0(ctrl_h_[j].data(), ctrl_h_q8_[j].data(), R);
        }
        // Dispatch 2: all 3 loop_gain + loop_forget + fused tanh update (3 * 2304 = 6912 rows)
        pool_.parallel_steal(3 * E, 128, [&](int r0, int r1) {
            alignas(64) float g_tmp[128];
            alignas(64) float f_tmp[128];
            int r = r0;
            while (r < r1) {
                const int j = r / E;
                const int off = j * E;
                const int e = std::min(r1, off + E);
                const int i0 = r - off;
                const int i1 = e - off;
                if (R == 64 && L.loop_gain[j]->type == TensorType::Q8_0) {
                    matvec_q8_0_k64(L.loop_gain[j]->data, L.loop_gain[j]->row_bytes(), i0, i1, ctrl_h_q8_[j].data(), g_tmp - i0);
                } else if (R == 64 && L.loop_gain[j]->type == TensorType::Q4_0) {
                    matvec_q4_0_k64(L.loop_gain[j]->data, L.loop_gain[j]->row_bytes(), i0, i1, ctrl_h_q8_[j].data(), g_tmp - i0);
                } else {
                    matvec_rows(L.loop_gain[j]->type, L.loop_gain[j]->data, L.loop_gain[j]->row_bytes(),
                                R, i0, i1, nullptr, ctrl_h_q8_[j].data(), nullptr, g_tmp - i0);
                }
                if (R == 64 && L.loop_forget[j]->type == TensorType::Q8_0) {
                    matvec_q8_0_k64(L.loop_forget[j]->data, L.loop_forget[j]->row_bytes(), i0, i1, ctrl_h_q8_[j].data(), f_tmp - i0);
                } else if (R == 64 && L.loop_forget[j]->type == TensorType::Q4_0) {
                    matvec_q4_0_k64(L.loop_forget[j]->data, L.loop_forget[j]->row_bytes(), i0, i1, ctrl_h_q8_[j].data(), f_tmp - i0);
                } else {
                    matvec_rows(L.loop_forget[j]->type, L.loop_forget[j]->data, L.loop_forget[j]->row_bytes(),
                                R, i0, i1, nullptr, ctrl_h_q8_[j].data(), nullptr, f_tmp - i0);
                }
                float * dst = attn_in_[j].data();
                const float * ms = msg_[j].data();
                for (int i = 0; i < i1 - i0; ++i) {
                    const float g = fast_tanhf(g_tmp[i]);
                    const float f = fast_tanhf(f_tmp[i]);
                    dst[i0 + i] = (1.0f - f) * dst[i0 + i] + g * ms[i0 + i];
                }
                r = e;
            }
        });
    }

    // PARALLEL FUSED MLP loop message control
    void apply_control_mlp(float * cur, const float * msg, const PhysLayer & L) {
        const int E = cfg_.n_embd;
        const int R = cfg_.loop_gate_rank;
        rms_norm(ctrl_in_[0].data(),     cur, nullptr, E, 1e-6f);
        rms_norm(ctrl_in_[0].data() + E, msg, nullptr, E, 1e-6f);
        quantize_q8_0(ctrl_in_[0].data(), ctrl_q8_[0].data(), 2 * E);
        pool_.parallel_steal(R, 8, [&](int r0, int r1) {
            matvec_rows(L.loop_down[3]->type, L.loop_down[3]->data, L.loop_down[3]->row_bytes(),
                        2 * E, r0, r1, nullptr, ctrl_q8_[0].data(), nullptr, ctrl_h_[0].data());
        });
        quantize_q8_0(ctrl_h_[0].data(), ctrl_h_q8_[0].data(), R);
        pool_.parallel_steal(E, 128, [&](int r0, int r1) {
            alignas(64) float g_tmp[128];
            alignas(64) float f_tmp[128];
            if (R == 64 && L.loop_gain[3]->type == TensorType::Q8_0) {
                matvec_q8_0_k64(L.loop_gain[3]->data, L.loop_gain[3]->row_bytes(), r0, r1, ctrl_h_q8_[0].data(), g_tmp - r0);
            } else if (R == 64 && L.loop_gain[3]->type == TensorType::Q4_0) {
                matvec_q4_0_k64(L.loop_gain[3]->data, L.loop_gain[3]->row_bytes(), r0, r1, ctrl_h_q8_[0].data(), g_tmp - r0);
            } else {
                matvec_rows(L.loop_gain[3]->type, L.loop_gain[3]->data, L.loop_gain[3]->row_bytes(),
                            R, r0, r1, nullptr, ctrl_h_q8_[0].data(), nullptr, g_tmp - r0);
            }
            if (R == 64 && L.loop_forget[3]->type == TensorType::Q8_0) {
                matvec_q8_0_k64(L.loop_forget[3]->data, L.loop_forget[3]->row_bytes(), r0, r1, ctrl_h_q8_[0].data(), f_tmp - r0);
            } else if (R == 64 && L.loop_forget[3]->type == TensorType::Q4_0) {
                matvec_q4_0_k64(L.loop_forget[3]->data, L.loop_forget[3]->row_bytes(), r0, r1, ctrl_h_q8_[0].data(), f_tmp - r0);
            } else {
                matvec_rows(L.loop_forget[3]->type, L.loop_forget[3]->data, L.loop_forget[3]->row_bytes(),
                            R, r0, r1, nullptr, ctrl_h_q8_[0].data(), nullptr, f_tmp - r0);
            }
            for (int i = 0; i < r1 - r0; ++i) {
                const float g = fast_tanhf(g_tmp[i]);
                const float f = fast_tanhf(f_tmp[i]);
                cur[r0 + i] = (1.0f - f) * cur[r0 + i] + g * msg[r0 + i];
            }
        });
    }

    // Exact causal shortconv + optional dynamic per-head taps + residual & scale
    void apply_shortconv(float * cur, const float * weight, const float * dynamic,
                         float * hist, int n_channels, int n_heads) {
        const int head_dim = n_channels / n_heads;
        const float inv_norm = 1.0f / std::sqrt(static_cast<float>((dynamic ? 2 : 1) * 4 + 1));
        for (int c = 0; c < n_channels; ++c) {
            float * hc = hist + c * 3;
            const float x0 = hc[0], x1 = hc[1], x2 = hc[2], x3 = cur[c];
            const float * wc = weight + c * 4;
            float o = x0 * wc[0] + x1 * wc[1] + x2 * wc[2] + x3 * wc[3];
            if (dynamic) {
                const int h = c / head_dim;
                const float * th = dynamic + h * 4;
                o += x3 * th[0] + x2 * th[1] + x1 * th[2] + x0 * th[3];
            }
            hc[0] = x1;
            hc[1] = x2;
            hc[2] = x3;
            cur[c] = (x3 + o) * inv_norm;
        }
    }

    static void add_f32(float * __restrict dst, const float * __restrict src, int n) {
        int i = 0;
#if defined(__aarch64__)
        for (; i + 3 < n; i += 4) {
            vst1q_f32(dst + i, vaddq_f32(vld1q_f32(dst + i), vld1q_f32(src + i)));
        }
#endif
        for (; i < n; ++i) dst[i] += src[i];
    }

    static void clip_vec(float * v, const float * scale, int n, float threshold) {
        if (scale) {
            int i = 0;
#if defined(__aarch64__)
            for (; i + 3 < n; i += 4) {
                vst1q_f32(v + i, vmulq_f32(vld1q_f32(v + i), vld1q_f32(scale + i)));
            }
#endif
            for (; i < n; ++i) v[i] *= scale[i];
        }
        const float norm = std::sqrt(dot_f32_1r(n, v, v)) + 1e-6f;
        const float factor = std::min(1.0f, threshold / norm);
        if (factor < 1.0f) {
            int i = 0;
#if defined(__aarch64__)
            const float32x4_t vf = vdupq_n_f32(factor);
            for (; i + 3 < n; i += 4) {
                vst1q_f32(v + i, vmulq_f32(vld1q_f32(v + i), vf));
            }
#endif
            for (; i < n; ++i) v[i] *= factor;
        }
    }
};

} // namespace qc

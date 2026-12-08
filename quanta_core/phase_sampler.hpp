#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace qc {

// ============================================================================
// Phase-Aware + Entropy-Driven Sampler & Speculative/MoE Controller
// Target: Qwen4-35B-A3B low-bit (Q4Core-Q2) inference with DFlash2 & MoE pruning
// Zero heap allocations in the hot decode path.
// ============================================================================

enum class GenPhase : uint8_t {
    PRE_THINK = 0,
    IN_THINK  = 1,
    ANSWER    = 2
};

struct PhaseSamplerConfig {
    bool enabled = true;
    bool greedy  = false;  // When true (or !enabled), 100% deterministic Argmax

    // Special token IDs (Qwen3/Qwen4 GGUF defaults; override via BpeTokenizer::find_token)
    int32_t think_start_id = 151667;  // "<think>"
    int32_t think_end_id   = 151668;  // "</think>"
    int32_t newline_id     = 198;     // "\n"

    // Phase temperature schedule
    float t_pre_think  = 0.60f;
    float t_think      = 0.90f;  // IN_THINK high-entropy ceiling (broad exploration, anti-stall)
    float t_think_low  = 0.35f;  // IN_THINK low-entropy floor (maximizes DFlash2 acceptance)
    float t_answer     = 0.60f;  // ANSWER ceiling (preserves multilingual & code fidelity)
    float t_answer_low = 0.25f;  // ANSWER low-entropy floor

    // Normalized Shannon entropy H_t in [0, 1] over Top-K (K=64)
    float entropy_low  = 0.18f;
    float entropy_high = 0.55f;

    // Adaptive speculative decoding depth (DFlash2 / MTP)
    int spec_k_min = 2;  // High-entropy logical fork: avoid wasted MoE verify expert fanout
    int spec_k_max = 7;  // Low-entropy smooth stretch: saturate dense-layer weight reuse

    // Phase-aware MoE router pruning threshold (qwen4exp.hpp opts_.moe_drop_thresh semantics:
    // drops trailing experts whose normalized top-K router weight < threshold, 0.0f = full K)
    float moe_thresh_think_low = 0.085f;  // Aggressive pruning in IN_THINK low-entropy (~25-35% BW save)
    float moe_thresh_think_mid = 0.045f;  // Moderate pruning in IN_THINK mid-entropy
    float moe_thresh_full      = 0.000f;  // Full expert routing in ANSWER & high-entropy forks

    // Tail truncation & repetition control
    float min_p            = 0.05f;  // Cuts Q2 long-tail quantization noise under high T
    float top_p            = 0.95f;
    float presence_penalty = 0.00f;  // Additive penalty for tokens present in recent window
    int   presence_window  = 128;    // Up to kMaxPresenceWindow (128)

    // Zero-overhead loop circuit breaker
    int   suffix_loop_mlen       = 12;     // SuffixDrafterV5 match length threshold in IN_THINK
    int   ngram_n                = 4;      // Rolling 64-token N-gram fallback length
    int   ngram_repeat_thresh    = 3;      // Repeats of same N-gram in 64-tok window -> loop
    int   single_repeat_thresh   = 6;      // Consecutive identical tokens -> loop
    int   kick_duration_tokens   = 16;     // Duration of kick-out pulse
    float kick_temp              = 1.10f;  // Instantaneous temperature spike during kick
    float kick_rep_penalty       = 1.25f;  // Short-term multiplicative penalty during kick
    int   max_kicks_before_close = 3;      // Force-close think if loop survives this many kicks

    // Thinking budget (0 = unlimited)
    int think_budget_tokens = 1024;

    // Deterministic PRNG seed
    uint64_t seed = 0x517cc1b727220a95ULL;
};

struct StepDecision {
    GenPhase phase                  = GenPhase::PRE_THINK;
    float    norm_entropy           = 0.0f;   // H_t in [0, 1]
    float    effective_temp         = 0.0f;
    int      recommended_spec_k     = 4;
    float    recommended_moe_thresh = 0.0f;
    bool     loop_kick_active       = false;
    int      kick_remaining         = 0;
    bool     force_close_think      = false;
    int32_t  forced_token           = -1;     // >= 0 when emitting smooth \n</think>\n
    int      kept_after_min_p       = 0;
    int      kept_after_top_p       = 0;
};

struct PhaseSamplerStats {
    int total_tokens           = 0;
    int think_tokens           = 0;
    int answer_tokens          = 0;
    int loop_kicks_triggered   = 0;
    int suffix_loop_hits       = 0;
    int ngram_loop_hits        = 0;
    int force_closes_triggered = 0;
};

class PhaseAwareSampler {
public:
    static constexpr int kTopK              = 64;
    static constexpr int kLoopWindow        = 64;
    static constexpr int kMaxPresenceWindow = 128;
    static constexpr int kPresenceTableSize = 512;  // Power of 2, load factor <= 0.25

    explicit PhaseAwareSampler(const PhaseSamplerConfig & cfg = {}) : cfg_(cfg) {
        reset(GenPhase::PRE_THINK);
    }

    void configure(const PhaseSamplerConfig & cfg, GenPhase initial_phase = GenPhase::PRE_THINK) {
        cfg_ = cfg;
        reset(initial_phase);
    }

    const PhaseSamplerConfig & config() const noexcept { return cfg_; }
    GenPhase phase() const noexcept { return phase_; }
    const PhaseSamplerStats & stats() const noexcept { return stats_; }
    bool is_greedy_mode() const noexcept { return cfg_.greedy || !cfg_.enabled; }

    void set_initial_phase(GenPhase p) noexcept {
        phase_ = p;
    }

    void reset(GenPhase initial_phase = GenPhase::PRE_THINK) noexcept {
        phase_          = initial_phase;
        stats_          = {};
        rng_state_      = cfg_.seed ? cfg_.seed : 0x517cc1b727220a95ULL;
        last_token_     = -1;
        same_tok_run_   = 0;
        kick_remaining_ = 0;
        kick_count_     = 0;

        close_len_ = 0;
        close_idx_ = 0;

        loop_head_  = 0;
        loop_count_ = 0;

        pres_head_  = 0;
        pres_count_ = 0;
        for (auto & slot : pres_table_) {
            slot.token = -1;
            slot.count = 0;
        }
    }

    // Hook for SuffixDrafterV5: pass matched prefix length `mlen` from suffix.propose(...)
    void observe_suffix_match(int match_len) noexcept {
        if (is_greedy_mode()) return;
        if (phase_ != GenPhase::IN_THINK) return;
        if (close_idx_ < close_len_) return;
        if (cfg_.suffix_loop_mlen > 0 && match_len >= cfg_.suffix_loop_mlen) {
            ++stats_.suffix_loop_hits;
            trigger_loop_kick();
        }
    }

    // Advance state machine, presence window, loop detector, and thinking budget
    void on_token(int32_t token_id) noexcept {
        ++stats_.total_tokens;

        if (token_id == last_token_) {
            ++same_tok_run_;
        } else {
            same_tok_run_ = 1;
            last_token_   = token_id;
        }

        // Update presence ring buffer & O(1) tombstone-free open-addressed count table
        push_presence(token_id);

        // Phase transitions
        if (cfg_.think_start_id >= 0 && token_id == cfg_.think_start_id) {
            phase_          = GenPhase::IN_THINK;
            loop_head_      = 0;
            loop_count_     = 0;
            kick_remaining_ = 0;
            kick_count_     = 0;
            close_len_      = 0;
            close_idx_      = 0;
            return;
        }
        if (cfg_.think_end_id >= 0 && token_id == cfg_.think_end_id) {
            phase_          = GenPhase::ANSWER;
            kick_remaining_ = 0;
            // Do NOT clear close_queue_ here so trailing '\n' finishes cleanly
            return;
        }

        if (phase_ == GenPhase::IN_THINK) {
            ++stats_.think_tokens;
            push_loop_ring(token_id);

            if (!is_greedy_mode()) {
                // Decay active kick pulse
                if (kick_remaining_ > 0) {
                    --kick_remaining_;
                }

                // Check thinking budget
                if (cfg_.think_budget_tokens > 0 &&
                    stats_.think_tokens >= cfg_.think_budget_tokens &&
                    close_idx_ >= close_len_) {
                    arm_force_close();
                    return;
                }

                // Rolling 64-token N-gram / consecutive-token loop fallback
                if (close_idx_ >= close_len_ && detect_rolling_loop()) {
                    ++stats_.ngram_loop_hits;
                    trigger_loop_kick();
                }
            }
        } else if (phase_ == GenPhase::ANSWER) {
            ++stats_.answer_tokens;
        }
    }

    // Pure read-only evaluation of entropy & tri-control decision (zero heap alloc)
    StepDecision evaluate(const float * logits, int vocab_size) const noexcept {
        StepDecision dec;
        dec.phase = phase_;

        if (is_greedy_mode()) {
            dec.norm_entropy           = 0.0f;
            dec.effective_temp         = 0.0f;
            dec.recommended_spec_k     = cfg_.spec_k_max;
            dec.recommended_moe_thresh = cfg_.moe_thresh_full;
            dec.loop_kick_active       = false;
            dec.kick_remaining         = 0;
            dec.force_close_think      = false;
            dec.forced_token           = -1;
            dec.kept_after_min_p       = 1;
            dec.kept_after_top_p       = 1;
            return dec;
        }

        // Pending smooth force-close sequence (\n</think>\n): skip speculative drafting
        if (close_idx_ < close_len_) {
            dec.force_close_think      = true;
            dec.forced_token           = close_queue_[close_idx_];
            dec.effective_temp         = 0.0f;
            dec.recommended_spec_k     = 0;
            dec.recommended_moe_thresh = cfg_.moe_thresh_full;
            dec.kept_after_min_p       = 1;
            dec.kept_after_top_p       = 1;
            return dec;
        }

        std::array<LogitItem, kTopK> topk;
        const int k_n = extract_topk(logits, vocab_size, topk, /*apply_penalties=*/false);
        const float h_norm = compute_norm_entropy(topk, k_n);
        fill_control_decision(dec, h_norm);
        return dec;
    }

    StepDecision evaluate(const std::vector<float> & logits) const noexcept {
        return evaluate(logits.data(), static_cast<int>(logits.size()));
    }

    // Evaluate + sample next token (zero heap allocations).
    // When auto_advance is true (default), automatically calls on_token(sampled_id).
    int32_t sample(const float * logits, int vocab_size,
                   StepDecision * out_decision = nullptr,
                   bool auto_advance = true) noexcept {
        if (vocab_size <= 0 || logits == nullptr) {
            if (out_decision) *out_decision = StepDecision{};
            return 0;
        }

        // Strict greedy regression gate: 100% bit-exact parity with Qwen4ExpEngine::argmax_vec
        if (is_greedy_mode()) {
            const int32_t best = static_cast<int32_t>(
                std::max_element(logits, logits + vocab_size) - logits);
            if (out_decision) {
                *out_decision = evaluate(logits, vocab_size);
            }
            if (auto_advance) on_token(best);
            return best;
        }

        // Smooth force-close injection (\n -> </think> -> \n): skip speculative drafting
        if (close_idx_ < close_len_) {
            const int32_t forced = close_queue_[close_idx_];
            if (out_decision) {
                StepDecision dec;
                dec.phase                  = phase_;
                dec.force_close_think      = true;
                dec.forced_token           = forced;
                dec.effective_temp         = 0.0f;
                dec.recommended_spec_k     = 0;
                dec.recommended_moe_thresh = cfg_.moe_thresh_full;
                dec.kept_after_min_p       = 1;
                dec.kept_after_top_p       = 1;
                *out_decision = dec;
            }
            if (auto_advance) {
                ++close_idx_;
                on_token(forced);
            }
            return forced;
        }

        // Step 1: Zero-heap Top-K extraction (pre-filtered before hash lookup when penalized)
        const bool need_pen = (cfg_.presence_penalty > 0.0f) ||
                              (kick_remaining_ > 0 && cfg_.kick_rep_penalty > 1.0f);
        std::array<LogitItem, kTopK> topk;
        const int k_n = extract_topk(logits, vocab_size, topk, need_pen);
        if (k_n <= 0) {
            if (out_decision) *out_decision = StepDecision{};
            if (auto_advance) on_token(0);
            return 0;
        }

        // Step 2: Normalized Shannon entropy H_t in [0, 1] over unpenalized raw logits
        const float h_norm = compute_norm_entropy(topk, k_n);
        StepDecision dec;
        dec.phase = phase_;
        fill_control_decision(dec, h_norm);

        // Step 3: Temperature-scaled softmax -> min_p -> top_p -> categorical sample
        int32_t chosen = topk[0].id;
        if (dec.effective_temp <= 1e-5f || k_n <= 1) {
            dec.kept_after_min_p = 1;
            dec.kept_after_top_p = 1;
        } else {
            std::array<float, kTopK> probs;
            const float max_l = topk[0].logit;
            const float inv_t = 1.0f / dec.effective_temp;
            float sum = 0.0f;
            for (int i = 0; i < k_n; ++i) {
                const float w = std::exp((topk[i].logit - max_l) * inv_t);
                probs[i] = w;
                sum += w;
            }
            const float inv_sum = (sum > 0.0f) ? (1.0f / sum) : 1.0f;
            for (int i = 0; i < k_n; ++i) {
                probs[i] *= inv_sum;
            }

            // min_p truncation: keep tokens with p_i >= min_p * p_max (always keep index 0)
            int keep_min_p = k_n;
            if (cfg_.min_p > 0.0f && cfg_.min_p < 1.0f) {
                const float cutoff = cfg_.min_p * probs[0];
                keep_min_p = 1;
                for (int i = 1; i < k_n; ++i) {
                    if (probs[i] >= cutoff) {
                        ++keep_min_p;
                    } else {
                        break;  // topk & probs are sorted descending
                    }
                }
            }
            dec.kept_after_min_p = keep_min_p;

            // Renormalize surviving min_p candidates before top_p nucleus filter
            float mp_sum = 0.0f;
            for (int i = 0; i < keep_min_p; ++i) mp_sum += probs[i];
            const float inv_mp = (mp_sum > 0.0f) ? (1.0f / mp_sum) : 1.0f;
            for (int i = 0; i < keep_min_p; ++i) probs[i] *= inv_mp;

            // top_p nucleus truncation
            int keep_top_p = keep_min_p;
            if (cfg_.top_p > 0.0f && cfg_.top_p < 1.0f) {
                float cum = 0.0f;
                for (int i = 0; i < keep_min_p; ++i) {
                    cum += probs[i];
                    if (cum >= cfg_.top_p) {
                        keep_top_p = i + 1;
                        break;
                    }
                }
            }
            dec.kept_after_top_p = keep_top_p;

            // Categorical draw from [0, keep_top_p)
            float final_sum = 0.0f;
            for (int i = 0; i < keep_top_p; ++i) final_sum += probs[i];
            const float r = next_uniform_f32() * final_sum;
            float acc = 0.0f;
            chosen = topk[keep_top_p - 1].id;
            for (int i = 0; i < keep_top_p; ++i) {
                acc += probs[i];
                if (r <= acc) {
                    chosen = topk[i].id;
                    break;
                }
            }
        }

        if (out_decision) *out_decision = dec;
        if (auto_advance) on_token(chosen);
        return chosen;
    }

    int32_t sample(const std::vector<float> & logits,
                   StepDecision * out_decision = nullptr,
                   bool auto_advance = true) noexcept {
        return sample(logits.data(), static_cast<int>(logits.size()), out_decision, auto_advance);
    }

private:
    struct LogitItem {
        float   logit     = -1e30f;  // Penalized logit used for ranking & sampling
        float   raw_logit = -1e30f;  // Unpenalized logit used for consistent H_t
        int32_t id        = 0;
    };

    struct PresenceSlot {
        int32_t  token = -1;
        uint16_t count = 0;
    };

    // Fast zero-allocation xorshift64* PRNG
    uint64_t next_u64() noexcept {
        uint64_t x = rng_state_;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        rng_state_ = x;
        return x * 0x2545F4914F6CDD1DULL;
    }

    float next_uniform_f32() noexcept {
        // 24-bit mantissa precision in [0, 1)
        return static_cast<float>(next_u64() >> 40) * (1.0f / 16777216.0f);
    }

    static uint32_t hash_token(int32_t tok) noexcept {
        uint32_t x = static_cast<uint32_t>(tok);
        x ^= x >> 16;
        x *= 0x7feb352dU;
        x ^= x >> 15;
        x *= 0x846ca68bU;
        x ^= x >> 16;
        return x;
    }

    int presence_count(int32_t tok) const noexcept {
        constexpr uint32_t mask = kPresenceTableSize - 1;
        uint32_t idx = hash_token(tok) & mask;
        for (int probe = 0; probe < kPresenceTableSize; ++probe) {
            const auto & s = pres_table_[idx];
            if (s.count == 0) return 0;
            if (s.token == tok) return static_cast<int>(s.count);
            idx = (idx + 1) & mask;
        }
        return 0;
    }

    void presence_add(int32_t tok) noexcept {
        constexpr uint32_t mask = kPresenceTableSize - 1;
        uint32_t idx = hash_token(tok) & mask;
        for (int probe = 0; probe < kPresenceTableSize; ++probe) {
            auto & s = pres_table_[idx];
            if (s.count == 0) {
                s.token = tok;
                s.count = 1;
                return;
            }
            if (s.token == tok) {
                ++s.count;
                return;
            }
            idx = (idx + 1) & mask;
        }
    }

    void presence_remove(int32_t tok) noexcept {
        constexpr uint32_t mask = kPresenceTableSize - 1;
        uint32_t idx = hash_token(tok) & mask;
        for (int probe = 0; probe < kPresenceTableSize; ++probe) {
            auto & s = pres_table_[idx];
            if (s.count == 0) return;
            if (s.token == tok) {
                if (--s.count > 0) return;
                // Backward-shift deletion: zero tombstones ever
                uint32_t hole = idx;
                uint32_t cur  = (hole + 1) & mask;
                while (pres_table_[cur].count > 0) {
                    const uint32_t home = hash_token(pres_table_[cur].token) & mask;
                    if (((cur - home) & mask) >= ((cur - hole) & mask)) {
                        pres_table_[hole] = pres_table_[cur];
                        hole = cur;
                    }
                    cur = (cur + 1) & mask;
                }
                pres_table_[hole].token = -1;
                pres_table_[hole].count = 0;
                return;
            }
            idx = (idx + 1) & mask;
        }
    }

    void push_presence(int32_t tok) noexcept {
        const int win = std::clamp(cfg_.presence_window, 1, kMaxPresenceWindow);
        if (pres_count_ >= win) {
            const int evict_pos = (pres_head_ + kMaxPresenceWindow - win) % kMaxPresenceWindow;
            presence_remove(pres_ring_[evict_pos]);
        } else {
            ++pres_count_;
        }
        pres_ring_[pres_head_] = tok;
        pres_head_ = (pres_head_ + 1) % kMaxPresenceWindow;
        presence_add(tok);
    }

    void push_loop_ring(int32_t tok) noexcept {
        loop_ring_[loop_head_] = tok;
        loop_head_ = (loop_head_ + 1) % kLoopWindow;
        if (loop_count_ < kLoopWindow) ++loop_count_;
    }

    int32_t loop_ring_at(int age_from_oldest) const noexcept {
        const int start = (loop_head_ + kLoopWindow - loop_count_) % kLoopWindow;
        return loop_ring_[(start + age_from_oldest) % kLoopWindow];
    }

    // Internal 64-token rolling N-gram + single-token run loop detector
    bool detect_rolling_loop() const noexcept {
        if (cfg_.single_repeat_thresh > 0 && same_tok_run_ >= cfg_.single_repeat_thresh) {
            return true;
        }
        const int n = std::clamp(cfg_.ngram_n, 2, 16);
        if (loop_count_ < n * 2) return false;

        int matches = 1;  // The latest N-gram itself
        const int latest_start = loop_count_ - n;
        for (int s = 0; s <= latest_start - 1; ++s) {
            bool eq = true;
            for (int k = 0; k < n; ++k) {
                if (loop_ring_at(s + k) != loop_ring_at(latest_start + k)) {
                    eq = false;
                    break;
                }
            }
            if (eq) {
                ++matches;
                if (matches >= cfg_.ngram_repeat_thresh) return true;
            }
        }
        return false;
    }

    void trigger_loop_kick() noexcept {
        if (kick_remaining_ > 0) return;  // Already in an active kick pulse
        ++kick_count_;
        if (cfg_.max_kicks_before_close > 0 && kick_count_ > cfg_.max_kicks_before_close) {
            arm_force_close();
            return;
        }
        ++stats_.loop_kicks_triggered;
        kick_remaining_ = std::max(1, cfg_.kick_duration_tokens);
        // Clear pre-kick history so post-kick trajectory is judged cleanly without stale false hits
        loop_head_  = 0;
        loop_count_ = 0;
    }

    void arm_force_close() noexcept {
        if (close_idx_ < close_len_) return;  // Already armed
        close_len_ = 0;
        close_idx_ = 0;
        if (cfg_.newline_id >= 0 && last_token_ != cfg_.newline_id) {
            close_queue_[close_len_++] = cfg_.newline_id;
        }
        if (cfg_.think_end_id >= 0) {
            close_queue_[close_len_++] = cfg_.think_end_id;
        }
        if (cfg_.newline_id >= 0) {
            close_queue_[close_len_++] = cfg_.newline_id;
        }
        if (close_len_ > 0) {
            ++stats_.force_closes_triggered;
        }
    }

    // Zero-heap Top-K selection sorted descending by (optionally penalized) logit.
    // Fast-path: because penalties only decrease logits (v_pen <= v_raw), we skip
    // hash lookups whenever filled == k_cap and v_raw <= min_val.
    int extract_topk(const float * logits, int vocab_size,
                     std::array<LogitItem, kTopK> & out,
                     bool apply_penalties) const noexcept {
        const int k_cap = std::min(kTopK, vocab_size);
        int filled = 0;
        float min_val = -1e30f;
        int min_idx = 0;

        const bool use_pres = apply_penalties && (cfg_.presence_penalty > 0.0f);
        const bool use_kick = apply_penalties && (kick_remaining_ > 0) && (cfg_.kick_rep_penalty > 1.0f);

        for (int32_t i = 0; i < vocab_size; ++i) {
            const float raw_v = logits[i];
            if (!(raw_v == raw_v)) continue;  // Guard against NaN logits
            if (filled == k_cap && raw_v <= min_val) continue;

            float v = raw_v;
            if (use_pres || use_kick) {
                const int cnt = presence_count(i);
                if (cnt > 0) {
                    if (use_pres) v -= cfg_.presence_penalty;
                    if (use_kick) {
                        v = (v > 0.0f) ? (v / cfg_.kick_rep_penalty) : (v * cfg_.kick_rep_penalty);
                    }
                }
            }

            if (filled < k_cap) {
                out[filled] = {v, raw_v, i};
                if (filled == 0 || v < min_val) {
                    min_val = v;
                    min_idx = filled;
                }
                ++filled;
            } else if (v > min_val) {
                out[min_idx] = {v, raw_v, i};
                // Refresh minimum in fixed 64-element array
                min_val = out[0].logit;
                min_idx = 0;
                for (int j = 1; j < k_cap; ++j) {
                    if (out[j].logit < min_val) {
                        min_val = out[j].logit;
                        min_idx = j;
                    }
                }
            }
        }

        std::sort(out.begin(), out.begin() + filled,
                  [](const LogitItem & a, const LogitItem & b) {
                      if (a.logit != b.logit) return a.logit > b.logit;
                      return a.id < b.id;
                  });
        return filled;
    }

    // Normalized Shannon entropy H_t in [0, 1] over Top-K raw distribution (T = 1.0)
    static float compute_norm_entropy(const std::array<LogitItem, kTopK> & topk, int k_n) noexcept {
        if (k_n <= 1) return 0.0f;
        float max_l = topk[0].raw_logit;
        for (int i = 1; i < k_n; ++i) {
            if (topk[i].raw_logit > max_l) max_l = topk[i].raw_logit;
        }
        std::array<float, kTopK> p;
        float sum = 0.0f;
        for (int i = 0; i < k_n; ++i) {
            const float w = std::exp(topk[i].raw_logit - max_l);
            p[i] = w;
            sum += w;
        }
        if (sum <= 0.0f) return 0.0f;
        const float inv_sum = 1.0f / sum;
        float h = 0.0f;
        for (int i = 0; i < k_n; ++i) {
            const float pi = p[i] * inv_sum;
            if (pi > 1e-12f) {
                h -= pi * std::log(pi);
            }
        }
        const float h_max = std::log(static_cast<float>(k_n));
        if (h_max <= 0.0f) return 0.0f;
        return std::clamp(h / h_max, 0.0f, 1.0f);
    }

    void fill_control_decision(StepDecision & dec, float h_norm) const noexcept {
        dec.norm_entropy      = h_norm;
        dec.loop_kick_active  = (kick_remaining_ > 0);
        dec.kick_remaining    = kick_remaining_;
        dec.force_close_think = false;
        dec.forced_token      = -1;

        const float span  = std::max(1e-4f, cfg_.entropy_high - cfg_.entropy_low);
        const float alpha = std::clamp((h_norm - cfg_.entropy_low) / span, 0.0f, 1.0f);

        // 1. Adaptive speculative depth: low entropy -> spec_k_max (6-7), high entropy -> spec_k_min (2-3)
        if (dec.loop_kick_active) {
            dec.recommended_spec_k = cfg_.spec_k_min;
        } else {
            const float kf = static_cast<float>(cfg_.spec_k_max) -
                             alpha * static_cast<float>(cfg_.spec_k_max - cfg_.spec_k_min);
            dec.recommended_spec_k = std::clamp(
                static_cast<int>(std::lround(kf)), cfg_.spec_k_min, cfg_.spec_k_max);
        }

        // 2. Phase-aware dynamic temperature & continuous MoE pruning threshold
        switch (phase_) {
            case GenPhase::IN_THINK: {
                float t = cfg_.t_think_low + alpha * (cfg_.t_think - cfg_.t_think_low);
                if (dec.loop_kick_active) {
                    t = std::max(t, cfg_.kick_temp);
                }
                dec.effective_temp = t;

                if (dec.loop_kick_active || alpha >= 0.85f) {
                    // High-entropy logical fork or loop escape: restore full expert routing
                    dec.recommended_moe_thresh = cfg_.moe_thresh_full;
                } else if (alpha <= 0.25f) {
                    // Low-entropy smooth stretch: aggressive MoE pruning (-25%..35% BW)
                    dec.recommended_moe_thresh = cfg_.moe_thresh_think_low;
                } else if (alpha <= 0.55f) {
                    // Continuous linear ramp: moe_thresh_think_low -> moe_thresh_think_mid
                    const float beta = (alpha - 0.25f) / 0.30f;
                    dec.recommended_moe_thresh =
                        cfg_.moe_thresh_think_low * (1.0f - beta) +
                        cfg_.moe_thresh_think_mid * beta;
                } else {
                    // Continuous linear ramp: moe_thresh_think_mid -> moe_thresh_full
                    const float beta = (alpha - 0.55f) / 0.30f;
                    dec.recommended_moe_thresh =
                        cfg_.moe_thresh_think_mid * (1.0f - beta) +
                        cfg_.moe_thresh_full * beta;
                }
                break;
            }
            case GenPhase::ANSWER: {
                // Strictly bounded <= t_answer (0.6) and always full expert routing
                const float t_hi = cfg_.t_answer;
                const float t_lo = std::min(cfg_.t_answer_low, t_hi);
                dec.effective_temp         = std::min(t_hi, t_lo + alpha * (t_hi - t_lo));
                dec.recommended_moe_thresh = cfg_.moe_thresh_full;
                break;
            }
            case GenPhase::PRE_THINK:
            default: {
                const float t_hi = cfg_.t_pre_think;
                const float t_lo = std::min(cfg_.t_answer_low, t_hi);
                dec.effective_temp         = t_lo + alpha * (t_hi - t_lo);
                dec.recommended_moe_thresh = cfg_.moe_thresh_full;
                break;
            }
        }
    }

    PhaseSamplerConfig cfg_;
    GenPhase           phase_          = GenPhase::PRE_THINK;
    PhaseSamplerStats  stats_          = {};
    uint64_t           rng_state_      = 0x517cc1b727220a95ULL;
    int32_t            last_token_     = -1;
    int                same_tok_run_   = 0;
    int                kick_remaining_ = 0;
    int                kick_count_     = 0;

    std::array<int32_t, 3> close_queue_ = {};
    int                    close_len_   = 0;
    int                    close_idx_   = 0;

    std::array<int32_t, kLoopWindow> loop_ring_ = {};
    int                              loop_head_  = 0;
    int                              loop_count_ = 0;

    std::array<int32_t, kMaxPresenceWindow>      pres_ring_  = {};
    int                                          pres_head_  = 0;
    int                                          pres_count_ = 0;
    std::array<PresenceSlot, kPresenceTableSize> pres_table_ = {};
};

}  // namespace qc

#include "phase_sampler.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

static int g_tests_run    = 0;
static int g_tests_failed = 0;

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        ++g_tests_run;                                                                   \
        if (!(cond)) {                                                                   \
            ++g_tests_failed;                                                            \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);       \
        }                                                                                \
    } while (0)

#define CHECK_NEAR(a, b, eps)                                                            \
    do {                                                                                 \
        ++g_tests_run;                                                                   \
        const double _a = static_cast<double>(a);                                        \
        const double _b = static_cast<double>(b);                                        \
        if (std::fabs(_a - _b) > static_cast<double>(eps)) {                             \
            ++g_tests_failed;                                                            \
            std::fprintf(stderr, "FAIL [%s:%d]: %s (%.6f) != %s (%.6f)\n",               \
                         __FILE__, __LINE__, #a, _a, #b, _b);                            \
        }                                                                                \
    } while (0)

static std::vector<float> make_peaked_logits(int vocab, int32_t peak_id, float peak_val = 12.0f) {
    std::vector<float> logits(vocab, -8.0f);
    logits[peak_id] = peak_val;
    return logits;
}

static std::vector<float> make_flat_logits(int vocab, int n_active = 64, float val = 2.0f) {
    std::vector<float> logits(vocab, -10.0f);
    for (int i = 0; i < n_active && i < vocab; ++i) {
        logits[i] = val - 0.001f * static_cast<float>(i);
    }
    return logits;
}

static void test_phase_transitions() {
    qc::PhaseSamplerConfig cfg;
    cfg.think_start_id = 151667;
    cfg.think_end_id   = 151668;
    qc::PhaseAwareSampler sampler(cfg);

    CHECK(sampler.phase() == qc::GenPhase::PRE_THINK);

    sampler.on_token(42);
    CHECK(sampler.phase() == qc::GenPhase::PRE_THINK);

    sampler.on_token(151667);  // <think>
    CHECK(sampler.phase() == qc::GenPhase::IN_THINK);

    sampler.on_token(100);
    sampler.on_token(101);
    CHECK(sampler.phase() == qc::GenPhase::IN_THINK);
    CHECK(sampler.stats().think_tokens == 2);

    sampler.on_token(151668);  // </think>
    CHECK(sampler.phase() == qc::GenPhase::ANSWER);

    sampler.on_token(200);
    CHECK(sampler.phase() == qc::GenPhase::ANSWER);
    CHECK(sampler.stats().answer_tokens == 1);

    // Custom token IDs via runtime tokenizer lookup
    qc::PhaseSamplerConfig custom;
    custom.think_start_id = 248068;
    custom.think_end_id   = 248069;
    sampler.configure(custom, qc::GenPhase::PRE_THINK);
    sampler.on_token(248068);
    CHECK(sampler.phase() == qc::GenPhase::IN_THINK);
    sampler.on_token(248069);
    CHECK(sampler.phase() == qc::GenPhase::ANSWER);
}

static void test_entropy_tri_control() {
    qc::PhaseSamplerConfig cfg;
    qc::PhaseAwareSampler sampler(cfg);
    sampler.set_initial_phase(qc::GenPhase::IN_THINK);

    // 1. Low-entropy smooth stretch in IN_THINK
    auto low_h = make_peaked_logits(256, 7, 14.0f);
    qc::StepDecision d_low = sampler.evaluate(low_h);
    CHECK(d_low.phase == qc::GenPhase::IN_THINK);
    CHECK(d_low.norm_entropy < cfg.entropy_low);
    CHECK_NEAR(d_low.effective_temp, cfg.t_think_low, 1e-4f);
    CHECK(d_low.recommended_spec_k >= 6 && d_low.recommended_spec_k <= 7);
    CHECK_NEAR(d_low.recommended_moe_thresh, cfg.moe_thresh_think_low, 1e-5f);
    CHECK(d_low.recommended_moe_thresh > 0.0f);

    // 2. High-entropy logical fork in IN_THINK
    auto high_h = make_flat_logits(256, 64, 2.0f);
    qc::StepDecision d_high = sampler.evaluate(high_h);
    CHECK(d_high.phase == qc::GenPhase::IN_THINK);
    CHECK(d_high.norm_entropy > cfg.entropy_high);
    CHECK_NEAR(d_high.effective_temp, cfg.t_think, 1e-4f);
    CHECK(d_high.recommended_spec_k >= 2 && d_high.recommended_spec_k <= 3);
    CHECK_NEAR(d_high.recommended_moe_thresh, cfg.moe_thresh_full, 1e-6f);

    // 3. Monotonic & continuous MoE thresh ramp across intermediate entropies
    float prev_moe = cfg.moe_thresh_think_low;
    for (int step = 0; step <= 20; ++step) {
        const float peak = 10.0f - 0.5f * static_cast<float>(step);
        std::vector<float> sweep(128, 0.0f);
        sweep[0] = peak;
        qc::StepDecision ds = sampler.evaluate(sweep);
        CHECK(ds.recommended_moe_thresh <= prev_moe + 1e-6f);
        CHECK(ds.recommended_moe_thresh >= 0.0f);
        prev_moe = ds.recommended_moe_thresh;
    }

    // 4. ANSWER phase: temp strictly <= t_answer (0.60), moe_thresh always 0.0 (full experts)
    sampler.on_token(cfg.think_end_id);
    CHECK(sampler.phase() == qc::GenPhase::ANSWER);

    qc::StepDecision d_ans_high = sampler.evaluate(high_h);
    CHECK(d_ans_high.effective_temp <= cfg.t_answer + 1e-6f);
    CHECK_NEAR(d_ans_high.effective_temp, cfg.t_answer, 1e-4f);
    CHECK(d_ans_high.recommended_spec_k >= 2 && d_ans_high.recommended_spec_k <= 3);
    CHECK_NEAR(d_ans_high.recommended_moe_thresh, 0.0f, 1e-6f);

    qc::StepDecision d_ans_low = sampler.evaluate(low_h);
    CHECK(d_ans_low.effective_temp <= cfg.t_answer + 1e-6f);
    CHECK_NEAR(d_ans_low.effective_temp, cfg.t_answer_low, 1e-4f);
    CHECK(d_ans_low.recommended_spec_k >= 6 && d_ans_low.recommended_spec_k <= 7);
    CHECK_NEAR(d_ans_low.recommended_moe_thresh, 0.0f, 1e-6f);
}

static void test_min_p_truncation_and_presence_penalty() {
    qc::PhaseSamplerConfig cfg;
    cfg.t_answer         = 1.0f;
    cfg.t_answer_low     = 1.0f;  // Lock T = 1.0 to test exact analytical min_p boundary
    cfg.min_p            = 0.05f;
    cfg.top_p            = 0.9999f;
    cfg.presence_penalty = 0.0f;
    cfg.seed             = 12345ULL;

    qc::PhaseAwareSampler sampler(cfg);
    sampler.set_initial_phase(qc::GenPhase::ANSWER);

    // At T = 1.0:
    // p_i / p_0 = exp(logit_i - logit_0).
    // ln(0.05) = -2.995732...
    // Token 0: 0.00 -> ratio 1.000 (kept)
    // Token 1: -2.50 -> ratio 0.0821 >= 0.05 (kept)
    // Token 2: -3.20 -> ratio 0.0408 < 0.05 (CUT)
    // Tokens 3..127: -5.00 -> ratio 0.0067 < 0.05 (CUT — Q2 long-tail noise)
    std::vector<float> logits(128, -5.0f);
    logits[0] =  0.0f;
    logits[1] = -2.5f;
    logits[2] = -3.2f;

    int seen_0 = 0, seen_1 = 0, seen_tail = 0;
    for (int i = 0; i < 400; ++i) {
        qc::StepDecision dec;
        int32_t tok = sampler.sample(logits, &dec, /*auto_advance=*/false);
        CHECK(dec.kept_after_min_p == 2);
        if (tok == 0) ++seen_0;
        else if (tok == 1) ++seen_1;
        else ++seen_tail;
    }
    CHECK(seen_0 > 0);
    CHECK(seen_1 > 0);
    CHECK(seen_tail == 0);  // Zero long-tail noise tokens ever sampled

    // Verify presence_penalty demotes recently seen token AND evaluate/sample norm_entropy stay aligned
    cfg.presence_penalty = 3.0f;
    cfg.min_p            = 0.50f;
    sampler.configure(cfg, qc::GenPhase::ANSWER);
    std::vector<float> tie_logits(64, -10.0f);
    tie_logits[10] = 5.0f;
    tie_logits[11] = 4.5f;
    sampler.on_token(10);  // Token 10 is now in presence window -> penalized to 2.0 < 4.5
    qc::StepDecision dec_eval = sampler.evaluate(tie_logits);
    qc::StepDecision dec_samp;
    int32_t tok_p = sampler.sample(tie_logits, &dec_samp, /*auto_advance=*/false);
    CHECK(tok_p == 11);
    CHECK_NEAR(dec_eval.norm_entropy, dec_samp.norm_entropy, 1e-5f);

    // NaN guard: NaN logits must be ignored without corrupting Top-K selection
    std::vector<float> nan_logits(128, -5.0f);
    nan_logits[0]  = std::numeric_limits<float>::quiet_NaN();
    nan_logits[42] = 8.0f;
    nan_logits[99] = std::numeric_limits<float>::quiet_NaN();
    int32_t tok_nan = sampler.sample(nan_logits, nullptr, /*auto_advance=*/false);
    CHECK(tok_nan == 42);
}

static void test_loop_circuit_breaker_and_recovery() {
    qc::PhaseSamplerConfig cfg;
    cfg.think_budget_tokens    = 500;
    cfg.ngram_n                = 4;
    cfg.ngram_repeat_thresh    = 3;
    cfg.kick_duration_tokens   = 16;
    cfg.kick_temp              = 1.10f;
    cfg.kick_rep_penalty       = 1.50f;
    cfg.max_kicks_before_close = 3;
    cfg.seed                   = 999ULL;

    qc::PhaseAwareSampler sampler(cfg);
    sampler.set_initial_phase(qc::GenPhase::IN_THINK);

    // 1. Feed synthetic 4-gram loop [10, 11, 12, 13] x 3
    const int32_t pattern[4] = {10, 11, 12, 13};
    for (int rep = 0; rep < 3; ++rep) {
        for (int k = 0; k < 4; ++k) {
            sampler.on_token(pattern[k]);
        }
    }

    CHECK(sampler.stats().ngram_loop_hits >= 1);
    CHECK(sampler.stats().loop_kicks_triggered == 1);

    // Evaluate immediately after loop detection: kick pulse must be active
    auto trap_logits = make_peaked_logits(128, 10, 4.0f);
    trap_logits[77] = 3.6f;  // Escape token not in loop pattern
    qc::StepDecision d_kick = sampler.evaluate(trap_logits);
    CHECK(d_kick.loop_kick_active);
    CHECK(d_kick.kick_remaining == 16);
    CHECK_NEAR(d_kick.effective_temp, cfg.kick_temp, 1e-4f);
    CHECK(d_kick.recommended_spec_k == cfg.spec_k_min);
    CHECK_NEAR(d_kick.recommended_moe_thresh, 0.0f, 1e-6f);

    // Sample during kick: penalized token 10 (4.0 / 1.5 = 2.67) loses to escape token 77 (3.6)
    int escaped = 0;
    for (int step = 0; step < 16; ++step) {
        qc::StepDecision ds;
        int32_t t = sampler.sample(trap_logits, &ds, /*auto_advance=*/true);
        if (t == 77) ++escaped;
        trap_logits[77] = -5.0f;
        trap_logits[80 + step] = 6.0f;
    }
    CHECK(escaped >= 1);

    // After 16 tokens of non-looping output, kick pulse decays cleanly AND
    // emitting the old 4-gram once later does NOT false-trigger Kick #2 (ring was cleared)
    auto clean_logits = make_peaked_logits(128, 99, 12.0f);
    qc::StepDecision d_after = sampler.evaluate(clean_logits);
    CHECK(!d_after.loop_kick_active);
    CHECK(d_after.kick_remaining == 0);
    CHECK_NEAR(d_after.effective_temp, cfg.t_think_low, 1e-4f);

    for (int k = 0; k < 4; ++k) sampler.on_token(pattern[k]);
    CHECK(sampler.stats().loop_kicks_triggered == 1);
    CHECK(!sampler.evaluate(clean_logits).loop_kick_active);

    // 2. SuffixDrafterV5 hook test
    sampler.reset(qc::GenPhase::IN_THINK);
    sampler.observe_suffix_match(cfg.suffix_loop_mlen);
    CHECK(sampler.stats().suffix_loop_hits == 1);
    CHECK(sampler.stats().loop_kicks_triggered == 1);
    CHECK(sampler.evaluate(clean_logits).loop_kick_active);

    // 3. Repeated unbreakable loops exceed max_kicks_before_close -> force_close_think
    //    and stats_.loop_kicks_triggered equals exactly max_kicks_before_close (3), not 4!
    sampler.reset(qc::GenPhase::IN_THINK);
    for (int step = 0; step < 120; ++step) {
        sampler.on_token(pattern[step % 4]);
    }
    qc::StepDecision d_esc = sampler.evaluate(clean_logits);
    CHECK(d_esc.force_close_think);
    CHECK(d_esc.recommended_spec_k == 0);
    CHECK(d_esc.forced_token == cfg.newline_id || d_esc.forced_token == cfg.think_end_id);
    CHECK(sampler.stats().loop_kicks_triggered == cfg.max_kicks_before_close);
}

static void test_think_budget_force_close() {
    qc::PhaseSamplerConfig cfg;
    cfg.think_budget_tokens = 20;
    cfg.think_start_id      = 151667;
    cfg.think_end_id        = 151668;
    cfg.newline_id          = 198;

    qc::PhaseAwareSampler sampler(cfg);
    sampler.on_token(cfg.think_start_id);
    CHECK(sampler.phase() == qc::GenPhase::IN_THINK);

    for (int i = 0; i < 20; ++i) {
        sampler.on_token(1000 + i);  // Distinct tokens, no loop
    }
    CHECK(sampler.stats().think_tokens == 20);
    CHECK(sampler.stats().force_closes_triggered == 1);

    auto dummy_logits = make_peaked_logits(256, 5, 10.0f);
    qc::StepDecision d1, d2, d3, d4;

    // Smooth injection: '\n' -> '</think>' -> '\n', with recommended_spec_k == 0
    int32_t t1 = sampler.sample(dummy_logits, &d1);
    CHECK(d1.force_close_think);
    CHECK(d1.recommended_spec_k == 0);
    CHECK(t1 == cfg.newline_id);
    CHECK(sampler.phase() == qc::GenPhase::IN_THINK);

    int32_t t2 = sampler.sample(dummy_logits, &d2);
    CHECK(d2.force_close_think);
    CHECK(d2.recommended_spec_k == 0);
    CHECK(t2 == cfg.think_end_id);
    CHECK(sampler.phase() == qc::GenPhase::ANSWER);

    int32_t t3 = sampler.sample(dummy_logits, &d3);
    CHECK(d3.force_close_think);
    CHECK(d3.recommended_spec_k == 0);
    CHECK(t3 == cfg.newline_id);
    CHECK(sampler.phase() == qc::GenPhase::ANSWER);

    // Next step resumes normal ANSWER sampling
    int32_t t4 = sampler.sample(dummy_logits, &d4);
    CHECK(!d4.force_close_think);
    CHECK(d4.forced_token == -1);
    CHECK(d4.phase == qc::GenPhase::ANSWER);
    CHECK(d4.effective_temp <= cfg.t_answer + 1e-6f);
    CHECK_NEAR(d4.recommended_moe_thresh, 0.0f, 1e-6f);
    CHECK(t4 == 5);

    // If last token before budget hit was already '\n', omit duplicate leading '\n'
    sampler.reset(qc::GenPhase::IN_THINK);
    for (int i = 0; i < 19; ++i) sampler.on_token(2000 + i);
    sampler.on_token(cfg.newline_id);
    qc::StepDecision da, db;
    CHECK(sampler.sample(dummy_logits, &da) == cfg.think_end_id);
    CHECK(da.force_close_think);
    CHECK(sampler.sample(dummy_logits, &db) == cfg.newline_id);
    CHECK(db.force_close_think);
    CHECK(sampler.phase() == qc::GenPhase::ANSWER);
}

static void test_greedy_determinism_gate() {
    auto run_greedy_trace = [](bool greedy_flag, bool enabled_flag) {
        qc::PhaseSamplerConfig cfg;
        cfg.greedy              = greedy_flag;
        cfg.enabled             = enabled_flag;
        cfg.think_budget_tokens = 10;  // Must NOT trigger force-close in greedy mode
        cfg.presence_penalty    = 2.0f;
        cfg.seed                = 42ULL;

        qc::PhaseAwareSampler sampler(cfg);
        sampler.set_initial_phase(qc::GenPhase::IN_THINK);

        std::vector<int32_t> trace;
        for (int step = 0; step < 120; ++step) {
            std::vector<float> logits(256, -1.0f);
            for (int j = 0; j < 64; ++j) logits[j] = 1.0f;
            const int32_t expected = (step % 4 == 0) ? 17 : (step % 64);
            logits[expected] = 1.05f;

            sampler.observe_suffix_match(32);  // Must be ignored in greedy mode
            qc::StepDecision dec;
            int32_t tok = sampler.sample(logits, &dec);
            const int32_t ref_argmax = static_cast<int32_t>(
                std::max_element(logits.begin(), logits.end()) - logits.begin());

            CHECK(tok == ref_argmax);
            CHECK(!dec.force_close_think);
            CHECK(!dec.loop_kick_active);
            CHECK_NEAR(dec.effective_temp, 0.0f, 1e-6f);
            CHECK_NEAR(dec.recommended_moe_thresh, 0.0f, 1e-6f);
            trace.push_back(tok);
        }
        return trace;
    };

    auto t_greedy_1   = run_greedy_trace(/*greedy=*/true,  /*enabled=*/true);
    auto t_greedy_2   = run_greedy_trace(/*greedy=*/true,  /*enabled=*/true);
    auto t_disabled_1 = run_greedy_trace(/*greedy=*/false, /*enabled=*/false);
    CHECK(t_greedy_1 == t_greedy_2);
    CHECK(t_greedy_1 == t_disabled_1);
}

static void test_presence_table_long_horizon_stress() {
    qc::PhaseSamplerConfig cfg;
    cfg.presence_penalty = 5.0f;
    cfg.presence_window  = 128;
    cfg.min_p            = 0.50f;
    cfg.t_answer         = 0.10f;
    cfg.t_answer_low     = 0.10f;
    qc::PhaseAwareSampler sampler(cfg);
    sampler.set_initial_phase(qc::GenPhase::ANSWER);

    // Push 2000 distinct tokens through the 128-slot ring buffer to exercise backward-shift eviction
    for (int32_t i = 0; i < 2000; ++i) {
        sampler.on_token(i);
    }

    // Token 1999 is inside [1872, 1999] (penalized by 5.0), token 500 was evicted (unpenalized)
    std::vector<float> logits(2048, -20.0f);
    logits[1999] = 6.0f;  // penalized -> 1.0
    logits[500]  = 5.5f;  // evicted   -> 5.5 (should win)
    int32_t tok = sampler.sample(logits, nullptr, /*auto_advance=*/false);
    CHECK(tok == 500);
}

int main() {
    test_phase_transitions();
    test_entropy_tri_control();
    test_min_p_truncation_and_presence_penalty();
    test_loop_circuit_breaker_and_recovery();
    test_think_budget_force_close();
    test_greedy_determinism_gate();
    test_presence_table_long_horizon_stress();

    if (g_tests_failed == 0) {
        std::printf("ALL %d CHECKS PASSED\n", g_tests_run);
        return 0;
    }
    std::fprintf(stderr, "FAILED %d / %d CHECKS\n", g_tests_failed, g_tests_run);
    return 1;
}

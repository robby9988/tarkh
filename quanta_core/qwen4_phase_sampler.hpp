#pragma once

#include "bpe.hpp"
#include "phase_sampler.hpp"
#include "qwen4exp.hpp"

#include <algorithm>
#include <optional>

namespace qc {

inline void bind_qwen4_phase_tokens(PhaseSamplerConfig & cfg, const BpeTokenizer & tok) {
    cfg.think_start_id = tok.find_token("<think>");
    cfg.think_end_id = tok.find_token("</think>");
    const auto newline = tok.encode("\n", false);
    cfg.newline_id = (newline.size() == 1 && tok.decode_piece(newline.front()) == "\n") ? newline.front() : -1;
}

class Qwen4PhaseSampler {
public:
    Qwen4PhaseSampler(Qwen4ExpEngine & engine, const PhaseSamplerConfig & cfg, GenPhase initial_phase)
        : engine_(engine), baseline_moe_thresh_(engine.moe_drop_thresh()) {
        if (cfg.enabled && !cfg.greedy) {
            sampler_.emplace(cfg);
            sampler_->set_initial_phase(initial_phase);
        }
    }

    Qwen4PhaseSampler(const Qwen4PhaseSampler &) = delete;
    Qwen4PhaseSampler & operator=(const Qwen4PhaseSampler &) = delete;
    ~Qwen4PhaseSampler() {
        if (sampler_) engine_.set_moe_drop_thresh(baseline_moe_thresh_);
    }

    int32_t sample(const std::vector<float> & logits) noexcept {
        if (!sampler_) return engine_.argmax_vec(logits);
        StepDecision draw;
        const int32_t token = sampler_->sample(logits, &draw);
        // Phase boundaries and forced tokens become the next round's root.
        // Their forward pass then uses the new phase's routing.
        can_accept_draft_ = !draw.force_close_think && draw.phase == sampler_->phase();
        control_ = draw.force_close_think ? draw : sampler_->control(draw.norm_entropy);
        return token;
    }

    bool can_accept_draft() const noexcept { return can_accept_draft_; }

    void observe_suffix_match(int match_len) noexcept {
        if (!sampler_) return;
        sampler_->observe_suffix_match(match_len);
        control_ = sampler_->control(control_.norm_entropy);
    }

    int limit_spec_k(int spec_k) const noexcept {
        return sampler_ ? std::min(spec_k, control_.recommended_spec_k) : spec_k;
    }

    // Returns whether the decoded KV uses routing different from the prefill.
    bool apply_moe_threshold() noexcept {
        if (!sampler_) return false;
        engine_.set_moe_drop_thresh(control_.recommended_moe_thresh);
        return control_.recommended_moe_thresh != baseline_moe_thresh_;
    }

private:
    Qwen4ExpEngine & engine_;
    float baseline_moe_thresh_;
    std::optional<PhaseAwareSampler> sampler_;
    StepDecision control_;
    bool can_accept_draft_ = true;
};

} // namespace qc

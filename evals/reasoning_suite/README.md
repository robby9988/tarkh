# Tarkh Automated Reasoning & Zero-Loop Evaluation Suite (`evals/reasoning_suite/`)

Designed to close the evaluation blind spot of English-only Blind PPL by measuring **real multi-step reasoning accuracy**, **repetition loop rate (`0.0%` red line)**, and **effective end-to-end solving throughput (`Tasks/min`)** for low-bit MoE models (e.g., `Q2_0`/`Q4_0` Dual-Precision, dynamic `--moe-thresh`, and phase-aware sampling + loop-breaker upgrades).

---

## 1. Prompt Suite (`prompts_reasoning.jsonl`)

24 high-discrimination problems (6 per category) with deterministic ground-truth answers and extraction regexes:

| Category | Count | Focus |
|---|---:|---|
| `gpqa_science` | 6 | Quantum spin precession, adiabatic thermodynamics, Chargaff DNA, dielectrics, decay, Stefan-Boltzmann |
| `aime_math` | 6 | Modular exponentiation, inclusion-exclusion, Vieta cubics, inradius, combinatorics, recurrences |
| `zh_logic` | 6 | Knights & knaves, linear ordering, balance weighing, calendar deduction, mislabeled boxes, classic trap |
| `opencode_debug` | 6 | Python late-binding closures, mutable defaults, C++ binary search, bit hacks, ring buffers, SQL NULLs |

---

## 2. Usage

### Dry-Run Self-Verification (Zero Model Required)
Runs a built-in A/B simulation comparing `baseline_q2_greedy` (injecting English/CJK `<think>` loops and budget truncation) against `phase_aware_antiloop` (0% loop rate):
```bash
python3 evals/reasoning_suite/eval_reasoning_loops.py --dry-run
```

### Local Tarkh CLI Batch Evaluation
```bash
python3 evals/reasoning_suite/eval_reasoning_loops.py \
    --run-name "tarkh_q2_phase_sampling" \
    --cli-cmd "./tarkh -m model.gguf --moe-thresh 0.05 -p {prompt}" \
    --output-json /tmp/run_phase.json \
    --output-md /tmp/run_phase.md
```

### OpenAI-Compatible Local Server (e.g., Tarkh HTTP Server)
```bash
python3 evals/reasoning_suite/eval_reasoning_loops.py \
    --run-name "tarkh_256e_proactive" \
    --openai-url "http://127.0.0.1:8080/v1" \
    --model "qwen4-exp-256e" \
    --output-json /tmp/run_256e.json
```

### A/B Comparison Report
```bash
python3 evals/reasoning_suite/eval_reasoning_loops.py \
    --compare /tmp/run_baseline.json /tmp/run_phase.json
```

---

## 3. Quality Gate Criteria

| Metric | Gate Target | Rationale |
|---|---|---|
| **Loop Rate (Any)** | **`0.0%` (PASS)** | Hard red line: detects consecutive/high-frequency word N-gram loops, CJK char-level loops, and repeated sentences in both `<think>` and final answers |
| **Budget Truncation Rate** | `< 5.0%` | Flags unclosed `<think>` blocks or runaway reasoning traces |
| **Correct Tasks/min** | Maximize | Captures real user value (accuracy × effective end-to-end speed) rather than raw tok/s inflated by looping |

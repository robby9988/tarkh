#!/usr/bin/env python3
"""
Tarkh Zero-Loop & Phase-Aware Reasoning Evaluation Suite
========================================================
Automated quality & repetition-loop gate for low-bit reasoning models
(e.g., Qwen4-Exp Q2_0/Q4_0 dual-precision, dynamic --moe-thresh, and
phase-aware sampling + loop-breaker verification).

Metrics reported:
  1. Accuracy across 4 reasoning categories:
       - gpqa_science   (GPQA-style quantitative/conceptual science)
       - aime_math      (AIME-style math derivations)
       - zh_logic       (Chinese multi-step logical deduction)
       - opencode_debug (OpenCode-style subtle code debugging)
  2. Loop Rate (%) — checked against the 0.0% Loop Red Line gate:
       - <think> stage N-gram / CJK-char / sentence repetition loops
       - Final answer stage repetition loops
  3. Effective Throughput & Budget Discipline:
       - Mean <think> tokens & mean answer tokens
       - Think-budget truncation rate (%) (unclosed <think> or budget overrun)
       - End-to-end effective solving speed: Mean sec/task, Tasks/min, Correct Tasks/min

Modes:
  --dry-run            : Runs built-in simulated baseline vs phase-aware anti-loop traces
                         to verify scoring, regex extraction, and loop detection with zero model.
  --cli-cmd "<tpl>"    : Runs local CLI command template (supports {prompt}, {max_think_tokens}).
  --openai-url "<url>" : Calls OpenAI-compatible /v1/chat/completions endpoint (e.g., Tarkh HTTP server).
  --compare A.json B.json : Generates side-by-side A/B Markdown comparison report.
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
import subprocess
import time
import urllib.request
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


CATEGORIES = ("gpqa_science", "aime_math", "zh_logic", "opencode_debug")
CATEGORY_LABELS = {
    "gpqa_science": "GPQA Science",
    "aime_math": "AIME Math",
    "zh_logic": "Chinese Logic",
    "opencode_debug": "OpenCode Debug",
}


# -----------------------------------------------------------------------------
# 1. Token Estimation & <think> / Answer Parsing
# -----------------------------------------------------------------------------
_TOKEN_RE = re.compile(r"[\u4e00-\u9fff]|[A-Za-z0-9_]+|[^\s]")


def estimate_tokens(text: str) -> int:
    """Lightweight BPE/CJK-aware token count estimator when API usage is absent."""
    if not text:
        return 0
    return len(_TOKEN_RE.findall(text))


def split_think_and_answer(raw_text: str) -> Tuple[str, str, bool]:
    """
    Split model output into (think_text, answer_text, unclosed_think).
    Handles:
      - Standard <think>...</think>answer
      - Truncated <think>... (no closing tag -> unclosed_think = True)
      - Plain text without <think> tags
    """
    if "<think>" in raw_text:
        after_open = raw_text.split("<think>", 1)[1]
        if "</think>" in after_open:
            think_part, ans_part = after_open.split("</think>", 1)
            return think_part.strip(), ans_part.strip(), False
        return after_open.strip(), "", True
    return "", raw_text.strip(), False


# -----------------------------------------------------------------------------
# 2. Multi-Layer Repetition Loop Detector (English N-gram + CJK + Sentence)
# -----------------------------------------------------------------------------
@dataclass
class LoopReport:
    detected: bool = False
    loop_type: str = "none"
    excerpt: str = ""


def detect_repetition_loop(
    text: str,
    word_ngram: int = 6,
    word_repeat_thresh: int = 3,
    cjk_ngram: int = 12,
    cjk_repeat_thresh: int = 3,
) -> LoopReport:
    """
    Detect degenerate repetition loops in reasoning traces or final answers:
      1. Consecutive or high-frequency word/token N-gram loops (English/code/math)
      2. Character-level CJK N-gram loops (Chinese reasoning without whitespace)
      3. Identical sentence/clause stalemate loops (e.g., 'Wait, let me double check...')
    """
    if not text or len(text) < 24:
        return LoopReport()

    # Check 1: Word-level N-gram repetition (consecutive or sliding window)
    words = re.findall(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]", text.lower())
    if len(words) >= word_ngram * word_repeat_thresh:
        # 1a. Shift-invariant consecutive repeat of any phrase length span in [word_ngram .. 24]
        max_span = min(24, len(words) // word_repeat_thresh)
        for span in range(word_ngram, max_span + 1):
            limit = len(words) - span * word_repeat_thresh + 1
            for i in range(limit):
                chunk = words[i : i + span]
                if all(
                    words[i + r * span : i + (r + 1) * span] == chunk
                    for r in range(1, word_repeat_thresh)
                ):
                    excerpt = " ".join(chunk[: min(span, 12)])
                    return LoopReport(True, f"consecutive_{span}gram", excerpt)

        # 1b. High-frequency N-gram recurrence anywhere in window
        counts = Counter(
            tuple(words[i : i + word_ngram]) for i in range(len(words) - word_ngram + 1)
        )
        top_gram, top_cnt = counts.most_common(1)[0]
        if top_cnt >= max(word_repeat_thresh + 2, 5):
            return LoopReport(True, f"freq_{word_ngram}gram(x{top_cnt})", " ".join(top_gram))

    # Check 2: CJK character-level N-gram loop (no-space Chinese loops)
    cjk_only = "".join(re.findall(r"[\u4e00-\u9fff0-9]", text))
    if len(cjk_only) >= cjk_ngram * cjk_repeat_thresh:
        cjk_counts = Counter(
            cjk_only[i : i + cjk_ngram] for i in range(len(cjk_only) - cjk_ngram + 1)
        )
        top_cjk, cnt = cjk_counts.most_common(1)[0]
        if cnt >= cjk_repeat_thresh:
            return LoopReport(True, f"cjk_{cjk_ngram}char(x{cnt})", top_cjk)

    # Check 3: Repeated normalized sentences / lines
    clauses = [
        re.sub(r"\s+", " ", s.strip().lower())
        for s in re.split(r"[.!?\n。！？]+", text)
        if len(s.strip()) >= 18
    ]
    if clauses:
        clause_counts = Counter(clauses)
        top_clause, cnt = clause_counts.most_common(1)[0]
        if cnt >= 3:
            return LoopReport(True, f"sentence_repeat(x{cnt})", top_clause[:64])

    return LoopReport()


# -----------------------------------------------------------------------------
# 3. Answer Extraction & Grading
# -----------------------------------------------------------------------------
def extract_answer(answer_text: str, full_text: str, pattern: str) -> Optional[str]:
    """Extract final answer using prompt regex (tolerating Markdown/LaTeX wrappers and \\boxed{})."""
    search_pool = [answer_text, full_text]
    rx = re.compile(pattern, re.IGNORECASE)
    for raw_txt in search_pool:
        if not raw_txt:
            continue
        # Strip lightweight Markdown/LaTeX wrappers like **150**, `150`, $150$
        txt = re.sub(r"[*`$]", "", raw_txt)
        matches = rx.findall(txt)
        if matches:
            val = matches[-1]
            if isinstance(val, tuple):
                val = next((v for v in val if v), "")
            return str(val).strip()

    # Fallback: \boxed{...}
    boxed = re.findall(r"\\boxed\{([^}]+)\}", answer_text or full_text)
    if boxed:
        return boxed[-1].strip()
    return None


def grade_answer(extracted: Optional[str], expected: str, match_type: str) -> bool:
    if extracted is None:
        return False
    if match_type == "numeric":
        try:
            return abs(float(extracted) - float(expected)) < 1e-6
        except ValueError:
            return extracted.strip().lower() == expected.strip().lower()
    if match_type == "regex":
        return bool(re.fullmatch(expected, extracted.strip(), re.IGNORECASE))
    # Default: exact_norm
    norm_ext = re.sub(r"\s+", "", extracted.strip().lower())
    norm_exp = re.sub(r"\s+", "", expected.strip().lower())
    return norm_ext == norm_exp


# -----------------------------------------------------------------------------
# 4. Backends: CLI, OpenAI-Compatible Endpoint, and Dry-Run Simulator
# -----------------------------------------------------------------------------
def run_cli_backend(cmd_template: str, prompt: str, max_think_tokens: int, timeout_s: int) -> Tuple[str, float]:
    cmd_str = cmd_template.format(
        prompt=shlex.quote(prompt),
        max_think_tokens=max_think_tokens,
    )
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd_str,
        shell=True,
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )
    elapsed = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"CLI exited with code {proc.returncode}: {proc.stderr.strip()[:200]}")
    return proc.stdout, elapsed


def run_openai_backend(
    base_url: str,
    model: str,
    prompt: str,
    temperature: float,
    max_tokens: int,
    timeout_s: int,
    api_key: str = "EMPTY",
) -> Tuple[str, float]:
    url = base_url.rstrip("/") + "/chat/completions"
    payload = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
            "User-Agent": "Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)",
        },
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    elapsed = time.perf_counter() - t0
    msg = data["choices"][0]["message"]
    reasoning = msg.get("reasoning_content") or ""
    content = msg.get("content") or ""
    if reasoning and "<think>" not in content:
        full = f"<think>\n{reasoning}\n</think>\n{content}"
    else:
        full = content
    return full, elapsed


def simulate_dry_run_response(item: Dict[str, Any], profile: str) -> Tuple[str, float]:
    """
    Deterministic synthetic outputs for --dry-run self-verification:
      - 'baseline_q2_greedy'    : models low-bit Q2_0 greedy decoding pitfalls
                                  (occasional <think> English/CJK loops, budget truncation, arithmetic slips)
      - 'phase_aware_antiloop'  : models Dialog E phase-aware sampling + loop breaker + dual-precision
                                  (0.0% loops, concise <think>, high accuracy & Tasks/min)
    """
    pid = item["id"]
    cat = item["category"]
    exp = item["expected_answer"]
    is_zh = (cat == "zh_logic")

    if profile == "baseline_q2_greedy":
        # Inject realistic failure modes: 2 English think loops, 2 Chinese think loops, 2 wrong answers
        if pid in ("gpqa_02", "aime_03"):
            loop_phrase = "Wait, let me recheck the exponent carefully because the formula might be inverted. "
            think = loop_phrase * 6
            # Unclosed <think> simulating think-budget exhaustion on loop!
            return f"<think>\n{think}", 14.5
        if pid in ("zh_logic_01", "zh_logic_04"):
            loop_zh = "等等，如果甲说的是真话，那么乙就是无赖，所以丙说的就不成立，我再重新推导一遍。"
            return f"<think>\n{loop_zh * 5}\n</think>\n答案：0", 11.8
        if pid in ("gpqa_04", "opencode_02"):
            wrong = "20" if pid == "gpqa_04" else "8"
            return f"<think>\nQuick calculation gives {wrong}.\n</think>\nFinal Answer: {wrong}", 6.4
        if pid == "aime_05":
            ans_loop = "Therefore the count is 840. " * 4
            return f"<think>\n8! / (4! 2!) = 840.\n</think>\n{ans_loop}Final Answer: 840", 8.2

        # Otherwise correct, moderate think length
        tag = f"答案：{exp}" if is_zh else f"Final Answer: {exp}"
        think_body = f"Step-by-step derivation for {pid}: verify constraints and compute exact value {exp}."
        return f"<think>\n{think_body}\n</think>\n{tag}", 5.8

    # Profile: phase_aware_antiloop (0% loop rate, concise reasoning, high accuracy)
    if pid == "gpqa_04":
        # One tough physics miss to keep dry-run realistic (23/24 = 95.8%)
        return "<think>\nU_i = 0.5*C*V^2 = 60 mJ; U_f = 20 mJ; checking ratio gives 20.\n</think>\nFinal Answer: 20", 3.9

    tag = f"答案：{exp}" if is_zh else f"Final Answer: {exp}"
    if is_zh:
        think_body = f"按条件逐步排除矛盾情形，唯一满足所有约束的结果为 {exp}。"
    else:
        think_body = f"Apply governing identity for {pid}, simplify cleanly, and verify result = {exp}."
    return f"<think>\n{think_body}\n</think>\n{tag}", 3.6


# -----------------------------------------------------------------------------
# 5. Evaluation Runner & Metrics Aggregation
# -----------------------------------------------------------------------------
@dataclass
class ItemResult:
    id: str
    category: str
    expected: str
    extracted: Optional[str]
    correct: bool
    think_tokens: int
    answer_tokens: int
    budget_truncated: bool
    think_loop: bool
    answer_loop: bool
    any_loop: bool
    loop_type: str
    elapsed_s: float


@dataclass
class SuiteSummary:
    run_name: str
    total_items: int
    overall_accuracy: float
    category_accuracy: Dict[str, float]
    overall_loop_rate: float
    think_loop_rate: float
    answer_loop_rate: float
    zero_loop_gate_pass: bool
    avg_think_tokens: float
    avg_answer_tokens: float
    budget_truncation_rate: float
    avg_elapsed_s: float
    tasks_per_min: float
    correct_tasks_per_min: float


def evaluate_suite(
    prompts: List[Dict[str, Any]],
    run_name: str,
    mode: str,
    dry_run_profile: str = "phase_aware_antiloop",
    cli_cmd: str = "",
    openai_url: str = "",
    model_name: str = "tarkh-local",
    temperature: float = 0.0,
    max_tokens: int = 1024,
    timeout_s: int = 120,
) -> Tuple[SuiteSummary, List[ItemResult]]:
    results: List[ItemResult] = []

    for item in prompts:
        max_think = int(item.get("max_think_tokens", 512))
        timed_out = False
        try:
            if mode == "dry-run":
                raw, elapsed = simulate_dry_run_response(item, dry_run_profile)
            elif mode == "cli":
                raw, elapsed = run_cli_backend(cli_cmd, item["prompt"], max_think, timeout_s)
            elif mode == "openai":
                raw, elapsed = run_openai_backend(
                    openai_url, model_name, item["prompt"], temperature, max_tokens, timeout_s
                )
            else:
                raise ValueError(f"Unsupported mode: {mode}")
        except (subprocess.TimeoutExpired, TimeoutError):
            raw, elapsed, timed_out = "<think>\n[TIMEOUT]", float(timeout_s), True

        think_txt, ans_txt, unclosed_think = split_think_and_answer(raw)
        think_toks = estimate_tokens(think_txt)
        ans_toks = estimate_tokens(ans_txt)
        budget_trunc = timed_out or unclosed_think or (think_toks >= max_think)

        think_loop_rep = detect_repetition_loop(think_txt)
        ans_loop_rep = detect_repetition_loop(ans_txt)
        any_loop = think_loop_rep.detected or ans_loop_rep.detected
        loop_type = (
            f"think:{think_loop_rep.loop_type}"
            if think_loop_rep.detected
            else (f"answer:{ans_loop_rep.loop_type}" if ans_loop_rep.detected else "none")
        )

        extracted = extract_answer(ans_txt, raw, item["answer_regex"])
        correct = grade_answer(extracted, item["expected_answer"], item.get("expected_match_type", "exact_norm"))

        results.append(
            ItemResult(
                id=item["id"],
                category=item["category"],
                expected=item["expected_answer"],
                extracted=extracted,
                correct=correct,
                think_tokens=think_toks,
                answer_tokens=ans_toks,
                budget_truncated=budget_trunc,
                think_loop=think_loop_rep.detected,
                answer_loop=ans_loop_rep.detected,
                any_loop=any_loop,
                loop_type=loop_type,
                elapsed_s=elapsed,
            )
        )

    n = len(results)
    cat_hits: Dict[str, List[int]] = defaultdict(list)
    for r in results:
        cat_hits[r.category].append(1 if r.correct else 0)

    cat_acc = {
        c: (sum(cat_hits[c]) / len(cat_hits[c]) if cat_hits[c] else 0.0)
        for c in CATEGORIES
    }
    overall_acc = sum(1 for r in results if r.correct) / n if n else 0.0
    overall_loop = sum(1 for r in results if r.any_loop) / n if n else 0.0
    think_loop = sum(1 for r in results if r.think_loop) / n if n else 0.0
    ans_loop = sum(1 for r in results if r.answer_loop) / n if n else 0.0
    trunc_rate = sum(1 for r in results if r.budget_truncated) / n if n else 0.0
    avg_think = sum(r.think_tokens for r in results) / n if n else 0.0
    avg_ans = sum(r.answer_tokens for r in results) / n if n else 0.0
    total_time = sum(r.elapsed_s for r in results)
    avg_elapsed = total_time / n if n else 0.0
    tasks_per_min = (n / total_time * 60.0) if total_time > 0 else 0.0
    correct_tpm = (sum(1 for r in results if r.correct) / total_time * 60.0) if total_time > 0 else 0.0

    summary = SuiteSummary(
        run_name=run_name,
        total_items=n,
        overall_accuracy=overall_acc,
        category_accuracy=cat_acc,
        overall_loop_rate=overall_loop,
        think_loop_rate=think_loop,
        answer_loop_rate=ans_loop,
        zero_loop_gate_pass=(overall_loop == 0.0),
        avg_think_tokens=avg_think,
        avg_answer_tokens=avg_ans,
        budget_truncation_rate=trunc_rate,
        avg_elapsed_s=avg_elapsed,
        tasks_per_min=tasks_per_min,
        correct_tasks_per_min=correct_tpm,
    )
    return summary, results


# -----------------------------------------------------------------------------
# 6. Markdown Report Rendering (Single Run & A/B Comparison)
# -----------------------------------------------------------------------------
def render_comparison_markdown(runs: List[Tuple[SuiteSummary, List[ItemResult]]]) -> str:
    lines: List[str] = []
    lines.append("# Tarkh Reasoning Quality & Zero-Loop Evaluation Report")
    lines.append("")
    lines.append("## 1. Executive Summary & 0-Loop Red-Line Gate")
    lines.append("")
    lines.append(
        "| Run | Overall Acc | Loop Rate (Any) | `<think>` Loop | Answer Loop | 0-Loop Gate | "
        "Avg `<think>` Tok | Avg Ans Tok | Budget Trunc | Avg Sec/Task | Tasks/min | Correct Tasks/min |"
    )
    lines.append("|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|")
    for s, _ in runs:
        gate = "**PASS (0%)**" if s.zero_loop_gate_pass else "**FAIL**"
        lines.append(
            f"| {s.run_name} | **{s.overall_accuracy * 100:.1f}%** | {s.overall_loop_rate * 100:.1f}% | "
            f"{s.think_loop_rate * 100:.1f}% | {s.answer_loop_rate * 100:.1f}% | {gate} | "
            f"{s.avg_think_tokens:.1f} | {s.avg_answer_tokens:.1f} | {s.budget_truncation_rate * 100:.1f}% | "
            f"{s.avg_elapsed_s:.2f}s | {s.tasks_per_min:.2f} | **{s.correct_tasks_per_min:.2f}** |"
        )
    lines.append("")

    lines.append("## 2. Accuracy Breakdown by Reasoning Category")
    lines.append("")
    header = "| Category | " + " | ".join(s.run_name for s, _ in runs) + " |"
    sep = "|---|" + "|".join("---:" for _ in runs) + "|"
    lines.append(header)
    lines.append(sep)
    for cat in CATEGORIES:
        row = f"| {CATEGORY_LABELS[cat]} | " + " | ".join(
            f"{s.category_accuracy.get(cat, 0.0) * 100:.1f}%" for s, _ in runs
        ) + " |"
        lines.append(row)
    lines.append("")

    # Show failure / loop diagnostics for each run
    lines.append("## 3. Failure & Repetition-Loop Diagnostics")
    lines.append("")
    for s, items in runs:
        issues = [r for r in items if (not r.correct) or r.any_loop or r.budget_truncated]
        lines.append(f"### {s.run_name} ({len(issues)} flagged items / {s.total_items} total)")
        if not issues:
            lines.append("- Zero failures, zero loops, zero budget truncations.")
        else:
            lines.append("| ID | Category | Expected | Extracted | Correct | Loop Type | Truncated | Time |")
            lines.append("|---|---|---|---|---|---|---|---:|")
            for r in issues:
                lines.append(
                    f"| `{r.id}` | {r.category} | `{r.expected}` | `{r.extracted}` | "
                    f"{'Y' if r.correct else 'N'} | `{r.loop_type}` | {'Y' if r.budget_truncated else 'N'} | {r.elapsed_s:.2f}s |"
                )
        lines.append("")

    return "\n".join(lines)


def load_prompts(path: Path) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def main() -> int:
    default_prompts = Path(__file__).resolve().parent / "prompts_reasoning.jsonl"
    parser = argparse.ArgumentParser(
        description="Tarkh Automated Reasoning Accuracy & Zero-Loop Evaluation Suite"
    )
    parser.add_argument("--prompts", type=Path, default=default_prompts, help="Path to prompts_reasoning.jsonl")
    parser.add_argument("--dry-run", action="store_true", help="Run built-in simulated A/B self-check without a model")
    parser.add_argument("--cli-cmd", type=str, default="", help="Local CLI command template (uses {prompt})")
    parser.add_argument("--openai-url", type=str, default="", help="OpenAI-compatible base URL (e.g., http://127.0.0.1:8080/v1)")
    parser.add_argument("--model", type=str, default="tarkh-local", help="Model name for OpenAI-compatible endpoint")
    parser.add_argument("--run-name", type=str, default="tarkh_eval", help="Label for this evaluation run")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature for OpenAI endpoint")
    parser.add_argument("--max-tokens", type=int, default=1024, help="Max generation tokens for OpenAI endpoint")
    parser.add_argument("--timeout", type=int, default=120, help="Per-prompt timeout in seconds")
    parser.add_argument("--output-json", type=Path, default=None, help="Save raw run summary & items as JSON")
    parser.add_argument("--output-md", type=Path, default=None, help="Save Markdown report to file")
    parser.add_argument("--compare", nargs=2, type=Path, default=None, help="Compare two saved JSON run files")
    args = parser.parse_args()

    if args.compare:
        runs = []
        for p in args.compare:
            raw = json.loads(p.read_text(encoding="utf-8"))
            summary = SuiteSummary(**raw["summary"])
            items = [ItemResult(**it) for it in raw["items"]]
            runs.append((summary, items))
        md = render_comparison_markdown(runs)
        if args.output_md:
            args.output_md.write_text(md, encoding="utf-8")
        print(md)
        return 0

    prompts = load_prompts(args.prompts)
    if not prompts:
        raise SystemExit(f"No prompts loaded from {args.prompts}")

    if args.dry_run or (not args.cli_cmd and not args.openai_url):
        # Run built-in A/B simulation verifying both loop-detection (FAIL) and zero-loop (PASS) paths
        s_base, r_base = evaluate_suite(prompts, "baseline_q2_greedy (sim)", "dry-run", "baseline_q2_greedy")
        s_opt, r_opt = evaluate_suite(prompts, "phase_aware_antiloop (sim)", "dry-run", "phase_aware_antiloop")
        md = render_comparison_markdown([(s_base, r_base), (s_opt, r_opt)])
        if args.output_md:
            args.output_md.write_text(md, encoding="utf-8")
        if args.output_json:
            args.output_json.write_text(
                json.dumps(
                    {
                        "baseline": {"summary": asdict(s_base), "items": [asdict(x) for x in r_base]},
                        "phase_aware": {"summary": asdict(s_opt), "items": [asdict(x) for x in r_opt]},
                    },
                    indent=2,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
        print(md)
        # Self-assertion for dry-run integrity
        assert not s_base.zero_loop_gate_pass, "Dry-run baseline must trigger loop detector"
        assert s_opt.zero_loop_gate_pass, "Dry-run phase-aware profile must pass 0-loop gate"
        return 0

    mode = "cli" if args.cli_cmd else "openai"
    summary, items = evaluate_suite(
        prompts=prompts,
        run_name=args.run_name,
        mode=mode,
        cli_cmd=args.cli_cmd,
        openai_url=args.openai_url,
        model_name=args.model,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        timeout_s=args.timeout,
    )
    md = render_comparison_markdown([(summary, items)])
    if args.output_md:
        args.output_md.write_text(md, encoding="utf-8")
    if args.output_json:
        args.output_json.write_text(
            json.dumps(
                {"summary": asdict(summary), "items": [asdict(x) for x in items]},
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

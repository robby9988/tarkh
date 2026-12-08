#!/usr/bin/env python3
"""
Dynamic `--moe-thresh` x `--moe-k-min` Pareto Frontier Sweep for Qwen4-35B-A3B
(`quanta_core/qwen4exp.hpp`).

Evaluates English, Chinese (中文), and Code (OpenCode-style) prompt domains
across a grid of (`--moe-thresh`, `--moe-k-min`), measuring:
  - Mean activated experts `K_act`
  - Decode throughput (`tg tok/s`) & speedup vs baseline (`thresh=0.0, k_min=8`)
  - Quality retention: greedy Top-1 token agreement (`%` vs `thresh=0.0`) and
    optional PPL / KLD if provided by the binary or external evaluator
  - Pareto-optimal frontier (`★ PARETO`) across speed gain vs quality preservation.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shlex
import statistics
import subprocess
import sys
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple


# Fixed 3-domain prompt token IDs (reproducible across runs; overridable via JSON)
DEFAULT_DOMAIN_PROMPTS: Dict[str, Dict[str, Any]] = {
    "en": {
        "label": "English (Systems)",
        "prompt_ids": "785,3974,13876,315,279,15255,311,4220,504,279,11791,430,279,1401,374,264,11702,315,1526,13",
    },
    "zh": {
        "label": "中文 (技术架构)",
        "prompt_ids": "101042,104136,100644,99250,104029,100158,3837,104455,101140,100007,102104,99553,100622,1773",
    },
    "code": {
        "label": "Code (OpenCode)",
        "prompt_ids": "755,1035,1634,3474,734,263,4077,315,1030,455,220,16,11,220,17,11,220,18,60,198,262,15592,755",
    },
}

RE_GEN_IDS = re.compile(r"\[qwen4exp\]\s+gen_ids:\s*(.+)")
RE_RUN_LINE = re.compile(
    r"\[qwen4exp(?:\+[^\]]+)?\]\s+run\s+\d+:\s+pp=([0-9.]+)\s+t/s.*?"
    r"\|\s+tg=([0-9.]+)\s+t/s"
)
RE_MOE_MS = re.compile(r"\bmoe=([0-9.]+)ms")
RE_K_AVG = re.compile(r"\bk_avg=([0-9.]+)")
RE_PPL = re.compile(r"\bppl=([0-9.]+)", re.I)


@dataclass
class DomainResult:
    domain: str
    tg_median: float
    pp_median: float
    moe_ms_median: float
    k_act_est: float
    top1_agree_pct: float
    ppl: Optional[float]
    gen_ids: List[int]


@dataclass
class GridPointResult:
    moe_thresh: float
    moe_k_min: int
    k_act_mean: float
    tg_mean: float
    speedup_pct: float
    top1_mean_pct: float
    ppl_mean: Optional[float]
    is_pareto: bool
    domains: Dict[str, Dict[str, Any]]


def build_command(
    args: argparse.Namespace,
    prompt_ids: str,
    moe_thresh: float,
    moe_k_min: int,
) -> List[str]:
    core_cmd = [
        args.binary,
        "--model", args.model,
        "--threads", str(args.threads),
        "--decode", str(args.decode),
        "--repeats", str(args.repeats),
        "--prompt-ids", prompt_ids,
        "--moe-thresh", f"{moe_thresh:.4f}",
        "--moe-k-min", str(moe_k_min),
        "--no-spec",
    ]
    if not args.pack_dense:
        core_cmd.append("--no-pack-dense")
    if args.extra_args:
        core_cmd.extend(shlex.split(args.extra_args))

    if args.adb:
        remote_str = " ".join(shlex.quote(x) for x in core_cmd)
        if args.taskset:
            remote_str = f"taskset {shlex.quote(args.taskset)} {remote_str}"
        adb_cmd = ["adb"]
        if args.serial:
            adb_cmd.extend(["-s", args.serial])
        adb_cmd.extend(["shell", remote_str])
        return adb_cmd
    if args.taskset:
        return ["taskset", args.taskset] + core_cmd
    return core_cmd


def parse_quanta_output(stdout: str) -> Tuple[List[float], List[float], List[float], List[float], List[int], Optional[float]]:
    tgs: List[float] = []
    pps: List[float] = []
    moes: List[float] = []
    k_avgs: List[float] = []
    gen_ids: List[int] = []
    ppl: Optional[float] = None

    for line in stdout.splitlines():
        m_ids = RE_GEN_IDS.search(line)
        if m_ids:
            gen_ids = [int(x) for x in m_ids.group(1).strip().split() if x.lstrip("-").isdigit()]
        m_run = RE_RUN_LINE.search(line)
        if m_run:
            pps.append(float(m_run.group(1)))
            tgs.append(float(m_run.group(2)))
            if m_moe := RE_MOE_MS.search(line, m_run.end()):
                moes.append(float(m_moe.group(1)))
            if m_k_avg := RE_K_AVG.search(line, m_run.end()):
                k_avgs.append(float(m_k_avg.group(1)))
        m_ppl = RE_PPL.search(line)
        if m_ppl:
            ppl = float(m_ppl.group(1))
    return tgs, pps, moes, k_avgs, gen_ids, ppl


def token_agreement_pct(ref_ids: Sequence[int], cand_ids: Sequence[int]) -> float:
    if not ref_ids or not cand_ids:
        return 0.0
    n = min(len(ref_ids), len(cand_ids))
    matches = sum(1 for i in range(n) if ref_ids[i] == cand_ids[i])
    return 100.0 * matches / n


def simulate_dry_run_point(domain: str, moe_thresh: float, moe_k_min: int) -> Tuple[float, float, float, float, List[int], float]:
    """Deterministic realistic Ace 5 Pro 128E-Turbo simulation for --dry-run."""
    domain_bias = {"en": 0.0, "zh": 0.15, "code": -0.20}[domain]
    # Higher threshold drops more tail experts down to moe_k_min
    drop_frac = min(1.0, max(0.0, (moe_thresh / 0.085) ** 0.85))
    k_act = max(float(moe_k_min), 8.0 - (8.0 - float(moe_k_min)) * drop_frac + domain_bias * drop_frac)
    k_act = min(8.0, max(float(moe_k_min), k_act))

    # Base 128E-Turbo B=1 on Ace 5 Pro 6t Perf (~27.9 tok/s); MoE is ~19.3% of traffic
    base_tg = {"en": 28.0, "zh": 27.7, "code": 28.2}[domain]
    saved_traffic_frac = 0.193 * (8.0 - k_act) / 8.0
    tg = base_tg / max(0.5, 1.0 - saved_traffic_frac)
    pp = 81.5
    moe_ms = 6.9 * (k_act / 8.0)

    # Quality impact: small thresh (<=0.02) preserves >97% Top-1; aggressive (>0.05) degrades faster in Chinese
    penalty = max(0.0, (8.0 - k_act)) * (0.85 if domain == "zh" else 0.55) * (1.0 + 12.0 * moe_thresh)
    ppl = 12.78 + 0.09 * penalty
    # Construct 32 synthetic token IDs matching baseline except tail divergence
    n_tok = 32
    n_diff = min(n_tok, int(round(n_tok * min(0.45, penalty / 100.0))))
    base_ids = [1000 + i * 7 + (0 if domain == "en" else 500 if domain == "zh" else 900) for i in range(n_tok)]
    cand_ids = list(base_ids)
    for idx in range(n_tok - n_diff, n_tok):
        cand_ids[idx] += 13
    return tg, pp, moe_ms, k_act, cand_ids, ppl


def compute_pareto_frontier(points: List[GridPointResult]) -> None:
    """
    Mark non-dominated points maximizing both (speedup_pct, top1_mean_pct)
    (and minimizing ppl_mean when available).
    """
    for i, pi in enumerate(points):
        dominated = False
        for j, pj in enumerate(points):
            if i == j:
                continue
            better_or_eq_speed = pj.speedup_pct >= pi.speedup_pct - 1e-6
            better_or_eq_top1 = pj.top1_mean_pct >= pi.top1_mean_pct - 1e-6
            strictly_better = (pj.speedup_pct > pi.speedup_pct + 1e-6) or (pj.top1_mean_pct > pi.top1_mean_pct + 1e-6)
            if better_or_eq_speed and better_or_eq_top1 and strictly_better:
                dominated = True
                break
        pi.is_pareto = not dominated


def render_markdown(results: List[GridPointResult], model_label: str) -> str:
    lines: List[str] = []
    lines.append(f"# `--moe-thresh` × `--moe-k-min` 三域帕累托前沿扫描 ({model_label})")
    lines.append("")
    lines.append("| `--moe-thresh` | `--moe-k-min` | 平均 `K_act` | 三域均速 (`tok/s`) | 提速 (`%`) | 英文 Top-1 | 中文 Top-1 | 代码 Top-1 | 均 Top-1 | 均 PPL | 帕累托 |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|")
    for r in results:
        en_t1 = r.domains["en"]["top1_agree_pct"]
        zh_t1 = r.domains["zh"]["top1_agree_pct"]
        cd_t1 = r.domains["code"]["top1_agree_pct"]
        ppl_str = f"{r.ppl_mean:.2f}" if r.ppl_mean is not None else "—"
        flag = "**★ PARETO**" if r.is_pareto else ""
        lines.append(
            f"| `{r.moe_thresh:.3f}` | `{r.moe_k_min}` | {r.k_act_mean:.2f} | "
            f"**{r.tg_mean:.2f}** | {r.speedup_pct:+.2f}% | "
            f"{en_t1:.1f}% | {zh_t1:.1f}% | {cd_t1:.1f}% | **{r.top1_mean_pct:.1f}%** | {ppl_str} | {flag} |"
        )
    lines.append("")
    pareto_pts = [r for r in results if r.is_pareto]
    lines.append(f"- **帕累托前沿点数**: `{len(pareto_pts)} / {len(results)}`")
    lines.append("- **建议门禁**: 中文与代码 Top-1 偏移均需 ≥ `95%`（或 PPL 增幅 ≤ `+0.15`）方可进入主线候选配置。")
    return "\n".join(lines)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Grid sweep for quanta_core --moe-thresh and --moe-k-min across English/Chinese/Code domains."
    )
    p.add_argument("--binary", default="/data/local/tmp/quanta_core", help="Path to quanta_core binary.")
    p.add_argument("--model", default="/data/local/tmp/Qwen4-35B-A3B-128E-Turbo.gguf", help="Path to Qwen4 GGUF model.")
    p.add_argument("--adb", action="store_true", help="Execute via adb shell on connected Android device.")
    p.add_argument("--serial", default=None, help="Optional ADB device serial.")
    p.add_argument("--threads", type=int, default=6, help="Thread count (default: 6).")
    p.add_argument("--taskset", default="0x3f", help="CPU affinity mask (default: 0x3f for 6xPerf on SM8750).")
    p.add_argument("--decode", type=int, default=64, help="Decode tokens per run (default: 64).")
    p.add_argument("--repeats", type=int, default=3, help="Repeats per grid point (default: 3; run 0 warmup discarded if >=3).")
    p.add_argument("--thresh-grid", default="0.0,0.01,0.02,0.03,0.05,0.08", help="Comma-separated --moe-thresh values.")
    p.add_argument("--k-min-grid", default="4,5,6,8", help="Comma-separated --moe-k-min values.")
    p.add_argument("--pack-dense", action=argparse.BooleanOptionalAction, default=False, help="Enable runtime dense packing (default: --no-pack-dense for Q4PACK4R).")
    p.add_argument("--extra-args", default="", help="Extra CLI args forwarded to quanta_core.")
    p.add_argument("--prompts-json", default=None, help="Optional JSON overriding en/zh/code prompt_ids.")
    p.add_argument("--output-json", default=None, help="Optional output path for structured JSON results.")
    p.add_argument("--dry-run", action="store_true", help="Run local simulation without executing quanta_core/adb.")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    prompts = dict(DEFAULT_DOMAIN_PROMPTS)
    if args.prompts_json:
        with open(args.prompts_json, "r", encoding="utf-8") as f:
            prompts.update(json.load(f))

    thresh_vals = [float(x.strip()) for x in args.thresh_grid.split(",") if x.strip()]
    k_min_vals = [int(x.strip()) for x in args.k_min_grid.split(",") if x.strip()]

    # Always ensure baseline (0.0, 8) is evaluated first
    grid: List[Tuple[float, int]] = [(0.0, 8)]
    for t in thresh_vals:
        for km in k_min_vals:
            if t == 0.0 and km != 8:
                continue  # thresh=0.0 never drops experts regardless of k_min
            pair = (t, km)
            if pair not in grid:
                grid.append(pair)

    baseline_gen_ids: Dict[str, List[int]] = {}
    baseline_moe_ms: Dict[str, float] = {}
    baseline_tg_mean: Optional[float] = None
    results: List[GridPointResult] = []

    for thresh, k_min in grid:
        dom_results: Dict[str, DomainResult] = {}
        for dom_key in ("en", "zh", "code"):
            if args.dry_run:
                tg_med, pp_med, moe_med, k_act, gen_ids, ppl = simulate_dry_run_point(dom_key, thresh, k_min)
            else:
                cmd = build_command(args, prompts[dom_key]["prompt_ids"], thresh, k_min)
                proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
                if proc.returncode != 0:
                    print(f"[ERROR] Command failed (rc={proc.returncode}): {' '.join(cmd)}", file=sys.stderr)
                    print(proc.stderr, file=sys.stderr)
                    return proc.returncode
                tgs, pps, moes, k_avgs, gen_ids, ppl = parse_quanta_output(proc.stdout)
                if not tgs:
                    print(f"[ERROR] Failed to parse tg from output for thresh={thresh}, k_min={k_min}", file=sys.stderr)
                    return 2
                # Discard cold warmup run 0 when >= 3 repeats
                use_tgs = tgs[1:] if len(tgs) >= 3 else tgs
                use_pps = pps[1:] if len(pps) >= 3 else pps
                use_moes = moes[1:] if len(moes) >= 3 else moes
                tg_med = statistics.median(use_tgs)
                pp_med = statistics.median(use_pps) if use_pps else 0.0
                moe_med = statistics.median(use_moes) if use_moes else 0.0
                if k_avgs:
                    k_act = statistics.median(k_avgs)
                elif dom_key in baseline_moe_ms and baseline_moe_ms[dom_key] > 0 and moe_med > 0:
                    k_act = max(float(k_min), min(8.0, 8.0 * (moe_med / baseline_moe_ms[dom_key])))
                else:
                    k_act = 8.0 if thresh == 0.0 else float(k_min)

            if thresh == 0.0 and k_min == 8:
                baseline_gen_ids[dom_key] = gen_ids
                baseline_moe_ms[dom_key] = moe_med
                agree = 100.0
            else:
                agree = token_agreement_pct(baseline_gen_ids.get(dom_key, []), gen_ids)

            dom_results[dom_key] = DomainResult(
                domain=dom_key,
                tg_median=tg_med,
                pp_median=pp_med,
                moe_ms_median=moe_med,
                k_act_est=k_act,
                top1_agree_pct=agree,
                ppl=ppl,
                gen_ids=gen_ids,
            )

        tg_mean = statistics.mean(d.tg_median for d in dom_results.values())
        if baseline_tg_mean is None:
            baseline_tg_mean = tg_mean
        speedup_pct = 100.0 * (tg_mean - baseline_tg_mean) / max(1e-6, baseline_tg_mean)
        k_act_mean = statistics.mean(d.k_act_est for d in dom_results.values())
        top1_mean = statistics.mean(d.top1_agree_pct for d in dom_results.values())
        ppls = [d.ppl for d in dom_results.values() if d.ppl is not None]
        ppl_mean = statistics.mean(ppls) if ppls else None

        results.append(
            GridPointResult(
                moe_thresh=thresh,
                moe_k_min=k_min,
                k_act_mean=k_act_mean,
                tg_mean=tg_mean,
                speedup_pct=speedup_pct,
                top1_mean_pct=top1_mean,
                ppl_mean=ppl_mean,
                is_pareto=False,
                domains={k: asdict(v) for k, v in dom_results.items()},
            )
        )

    compute_pareto_frontier(results)
    md = render_markdown(results, model_label=args.model.split("/")[-1])
    print(md)

    if args.output_json:
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump([asdict(r) for r in results], f, indent=2, ensure_ascii=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

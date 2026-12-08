#!/usr/bin/env python3
"""
SM8750-AB (OnePlus Ace 5 Pro, 16 GB RAM) Theoretical Ceiling Model & Measured Comparator
for Qwen4-35B-A3B (96E-Turbo & 128E-Turbo) in Tarkh / quanta_core.

Follows the `inference-optimisation` ceiling methodology:
  - Decode is memory-bandwidth bound: exact per-tensor byte accounting from
    `quanta_core/qwen4exp.hpp` and `quanta_core/gguf.hpp` (or directly parsed
    from a real `.gguf` header via `--gguf`).
  - Speculative verification models the exact independent MoE expert union
    expectation: E[unique] = E * (1 - (1 - K/E)^(spec_k + 1)) plus DFlash2
    parallel block draft cost (212 MiB Q4_0 + Hot-32K draft head).
  - Prefill is compute bound: 2 * active_linear_params + causal full-attention
    FLOPs + DeltaNet recurrent state FLOPs, divided by practical MFU * peak FLOPs.
  - Supports `--measured <json>` to compute attainment (% of ceiling) tables.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Exact GGUF block sizes from quanta_core/gguf.hpp
# ---------------------------------------------------------------------------
QUANT_BYTES_PER_ELEM: Dict[str, float] = {
    "F32": 4.0,
    "F16": 2.0,
    "BF16": 2.0,
    "Q8_0": 34.0 / 32.0,     # 1.0625 B/elem (8.50 bpw)
    "Q4_0": 18.0 / 32.0,     # 0.5625 B/elem (4.50 bpw)
    "Q2_0": 18.0 / 64.0,     # 0.28125 B/elem (2.25 bpw, Tarkh Zero-LUT Q2_0)
    "Q1_0": 18.0 / 128.0,    # 0.140625 B/elem (1.125 bpw)
    "Q3_K": 110.0 / 256.0,   # 0.4296875 B/elem (3.44 bpw)
    "Q4_K": 144.0 / 256.0,   # 0.5625 B/elem (4.50 bpw)
    "Q2_K": 84.0 / 256.0,    # 0.328125 B/elem (2.625 bpw)
}

# Exact Qwen4-35B-A3B architectural constants from quanta_core/qwen4exp.hpp
QWEN4_ARCH = {
    "n_layer": 40,
    "n_deltanet_layers": 30,
    "n_full_attn_layers": 10,
    "n_embd": 2048,
    "n_head": 16,
    "n_head_kv": 2,
    "n_head_dim": 256,
    "n_rot": 64,
    "n_ff_exp": 512,
    "n_ff_shexp": 512,
    "n_expert_used": 8,
    "hc_count": 4,
    "hc_lr": 256,
    "ssm_d_state": 128,
    "ssm_n_group": 16,
    "ssm_dt_rank": 32,
    "ssm_conv_k": 4,
    "n_vocab": 248320,
    "hot_vocab": 65536 + 280,  # 65536 hot rows + special tokens [248040..248319]
    "ple_flash_gib": 5.36,     # Lazy pread Flash PLE table (0 MiB resident by default)
}

# OnePlus Ace 5 Pro (Snapdragon 8 Elite SM8750-AB, 16 GB LPDDR5X/5T-9600)
# Bandwidth tiers in GB/s (decimal 1e9 B/s, consistent with DRAM spec sheets)
SM8750_DEFAULT_BANDWIDTHS: Dict[str, Tuple[str, float]] = {
    "oryon_6t_perf": ("Oryon 6t 单丛集 (6×Perf 12MB L2 实测档)", 56.0),
    "oryon_8t_all": ("Oryon 8t 全核 (2×Prime+6×Perf 实测档)", 65.0),
    "lpddr5x_9600": ("LPDDR5X/5T-9600 理论满频带宽", 76.8),
    "soc_bus_peak": ("SM8750 SoC 总线峰值上限", 84.8),
}

# Practical ARMv8.6 i8mm SMMLA compute ceiling on Oryon v2 (6×Perf vs 8t)
# Note: Per inference-optimisation methodology, practical prefill ceiling uses
# ~50% MFU of measured peak GEMM throughput.
SM8750_DEFAULT_PEAK_GOPS_I8MM = 1450.0  # ~1.45 TOPS practical measured GEMM on Oryon v2 6-8t
SM8750_DEFAULT_MFU = 0.50


@dataclass
class ModelVariant:
    name: str
    n_expert: int
    nominal_active_gib: float
    target_ram_note: str
    top_k: int = 8
    expert_quant: str = "Q2_0"
    dense_quant: str = "Q4_0"
    lm_head_quant: str = "Q4_0"
    use_hot_64k: bool = True
    kv_k8v4: bool = True
    # DFlash2 drafter parameters (from quanta_core/qwen4_dflash2.hpp)
    df2_layers_mb: float = 160.0       # 5 dense Q4_0 layers + 2-tap conv (~160 MB active read)
    df2_draft_vocab: int = 32768       # Android default df2_vocab=32768 (rank-256 selector / hot head)
    df2_rank_selector_mb: float = 2.5  # rank-256 candidate selector projection overhead


@dataclass
class ComponentBreakdown:
    deltanet_q4_bytes: float
    moe_active_q2_bytes: float
    full_gqa_q4_bytes: float
    hyper_conn_q4_bytes: float
    lm_head_bytes: float
    shared_expert_q4_bytes: float
    fp16_state_rw_bytes: float
    router_f32_bytes: float
    kv_read_bytes: float
    # Auxiliary totals
    moe_all_experts_bytes: float
    moe_one_expert_all_layers_bytes: float
    tok_embd_bytes: float
    lm_head_full_bytes: float
    kv_bytes_per_token: float
    active_linear_params: float

    @property
    def b1_total_bytes(self) -> float:
        return (
            self.deltanet_q4_bytes
            + self.moe_active_q2_bytes
            + self.full_gqa_q4_bytes
            + self.hyper_conn_q4_bytes
            + self.lm_head_bytes
            + self.shared_expert_q4_bytes
            + self.fp16_state_rw_bytes
            + self.router_f32_bytes
            + self.kv_read_bytes
        )

    @property
    def dense_plus_state_bytes(self) -> float:
        """All non-routed-expert bytes read per forward verification pass."""
        return self.b1_total_bytes - self.moe_active_q2_bytes

    @property
    def resident_weights_bytes(self) -> float:
        """Total RAM-resident active model weights (excluding Flash PLE)."""
        return (
            self.deltanet_q4_bytes
            + self.full_gqa_q4_bytes
            + self.hyper_conn_q4_bytes
            + self.shared_expert_q4_bytes
            + self.router_f32_bytes
            + self.moe_all_experts_bytes
            + self.lm_head_full_bytes
            + self.tok_embd_bytes
        )


def compute_breakdown(
    variant: ModelVariant,
    ctx_len: int = 512,
    k_act_override: Optional[float] = None,
    gguf_overrides: Optional[Dict[str, float]] = None,
) -> ComponentBreakdown:
    """Compute exact per-component byte traffic for B=1 decode and resident footprint."""
    a = QWEN4_ARCH
    L = a["n_layer"]
    L_dn = a["n_deltanet_layers"]
    L_gqa = a["n_full_attn_layers"]
    H = a["n_embd"]
    b_dense = QUANT_BYTES_PER_ELEM[variant.dense_quant]
    b_exp = QUANT_BYTES_PER_ELEM[variant.expert_quant]
    b_head = QUANT_BYTES_PER_ELEM[variant.lm_head_quant]
    b_f16 = QUANT_BYTES_PER_ELEM["F16"]
    b_f32 = QUANT_BYTES_PER_ELEM["F32"]

    # 1. DeltaNet Q4_0 (30 layers)
    # wqkv_z: (2*k_dim + 2*v_dim) x H = (2*2048 + 2*4096) x 2048 = 12288 x 2048
    # ssm_out: H x v_dim = 2048 x 4096
    # ssm_beta_alpha: 2*nv x H = 64 x 2048 (F32)
    # ssm_conv1d + dt + a + norm: (8192*4 + 32*2 + 128) F32
    k_dim = a["ssm_n_group"] * a["ssm_d_state"]   # 2048
    v_dim = a["ssm_dt_rank"] * a["ssm_d_state"]   # 4096
    c_dim = 2 * k_dim + v_dim                     # 8192
    qkvz_dim = 2 * k_dim + 2 * v_dim              # 12288

    dn_wqkvz = qkvz_dim * H * b_dense
    dn_out = H * v_dim * b_dense
    dn_ba = (2 * a["ssm_dt_rank"]) * H * b_f32
    dn_small = (c_dim * a["ssm_conv_k"] + 2 * a["ssm_dt_rank"] + a["ssm_d_state"]) * b_f32
    deltanet_q4_bytes = L_dn * (dn_wqkvz + dn_out + dn_ba + dn_small)

    # 2. Full GQA Q4_0 (10 layers)
    # wq (interleaved Q + Gate): 2 * n_head * head_dim x H = 8192 x 2048
    # wk: n_head_kv * head_dim x H = 512 x 2048
    # wv: n_head_kv * head_dim x H = 512 x 2048
    # wo: H x (n_head * head_dim) = 2048 x 4096
    q_dim = 2 * a["n_head"] * a["n_head_dim"]
    kv_dim = a["n_head_kv"] * a["n_head_dim"]
    o_dim = a["n_head"] * a["n_head_dim"]
    gqa_per_l = (q_dim * H + 2 * kv_dim * H + H * o_dim) * b_dense + (2 * a["n_head_dim"]) * b_f32
    full_gqa_q4_bytes = L_gqa * gqa_per_l

    # 3. Hyper-Connections Q4_0 (40 layers x 2 sub-blocks + output head HC)
    hc_dim = a["hc_count"] * H  # 8192
    hc_sub = ((a["hc_lr"] + a["hc_count"]) * hc_dim + hc_dim * a["hc_lr"]) * b_dense + hc_dim * b_f32
    hc_head = (a["hc_lr"] * hc_dim + hc_dim * a["hc_lr"]) * b_dense + hc_dim * b_f32
    hyper_conn_q4_bytes = L * 2 * hc_sub + hc_head

    # 4. Shared Expert Q4_0 (40 layers: gate, up, down + gate_inp)
    shexp_per_l = (3 * a["n_ff_shexp"] * H) * b_dense + H * b_f32
    shared_expert_q4_bytes = L * shexp_per_l

    # 5. Router F32 (40 layers: E x H)
    router_f32_bytes = L * variant.n_expert * H * b_f32

    # 6. MoE Routed Experts Q2_0 (40 layers: 3 * n_ff_exp * H per expert)
    one_exp_per_layer = 3 * a["n_ff_exp"] * H * b_exp
    moe_one_expert_all_layers = L * one_exp_per_layer
    k_eff = k_act_override if k_act_override is not None else float(variant.top_k)
    moe_active_q2_bytes = k_eff * moe_one_expert_all_layers
    moe_all_experts_bytes = variant.n_expert * moe_one_expert_all_layers

    # 7. LM Head Q4_0 (Hot-64K vs full 248K)
    lm_head_full_bytes = a["n_vocab"] * H * b_head
    lm_head_bytes = (a["hot_vocab"] * H * b_head) if variant.use_hot_64k else lm_head_full_bytes
    tok_embd_bytes = a["n_vocab"] * H * b_head

    # 8. FP16 DeltaNet Recurrent State Read + Write
    # 30 layers x 32 heads x 128 x 128 x 2 bytes (read + write = 2x)
    ssm_state_bytes = L_dn * a["ssm_dt_rank"] * a["ssm_d_state"] * a["ssm_d_state"] * b_f16
    fp16_state_rw_bytes = 2.0 * ssm_state_bytes

    # 9. KV cache (only 10 Full GQA layers have KV!)
    # K8V4: K in Q8_0 (34/32 B/elem), V in Q4_0 (18/32 B/elem) -> total 52/32 = 1.625 B/elem pair
    if variant.kv_k8v4:
        kv_bytes_per_token = L_gqa * kv_dim * (QUANT_BYTES_PER_ELEM["Q8_0"] + QUANT_BYTES_PER_ELEM["Q4_0"])
    else:
        kv_bytes_per_token = L_gqa * 2 * kv_dim * b_f16
    kv_read_bytes = kv_bytes_per_token * ctx_len

    # Active linear parameters per token (for Prefill compute ceiling)
    active_linear_params = (
        L_dn * (qkvz_dim * H + H * v_dim + 2 * a["ssm_dt_rank"] * H)
        + L_gqa * (q_dim * H + 2 * kv_dim * H + H * o_dim)
        + L * 2 * ((a["hc_lr"] + a["hc_count"]) * hc_dim + hc_dim * a["hc_lr"])
        + L * (3 * a["n_ff_shexp"] * H)
        + L * (variant.n_expert * H)
        + L * k_eff * (3 * a["n_ff_exp"] * H)
        + (a["hot_vocab"] if variant.use_hot_64k else a["n_vocab"]) * H
    )

    if gguf_overrides:
        deltanet_q4_bytes = gguf_overrides.get("deltanet", deltanet_q4_bytes)
        full_gqa_q4_bytes = gguf_overrides.get("full_gqa", full_gqa_q4_bytes)
        hyper_conn_q4_bytes = gguf_overrides.get("hyper_conn", hyper_conn_q4_bytes)
        shared_expert_q4_bytes = gguf_overrides.get("shared_expert", shared_expert_q4_bytes)
        router_f32_bytes = gguf_overrides.get("router", router_f32_bytes)
        if "moe_all" in gguf_overrides:
            moe_all_experts_bytes = gguf_overrides["moe_all"]
            moe_one_expert_all_layers = moe_all_experts_bytes / variant.n_expert
            moe_active_q2_bytes = k_eff * moe_one_expert_all_layers
        if "lm_head_full" in gguf_overrides:
            lm_head_full_bytes = gguf_overrides["lm_head_full"]
            lm_head_bytes = (
                lm_head_full_bytes * (a["hot_vocab"] / a["n_vocab"])
                if variant.use_hot_64k
                else lm_head_full_bytes
            )

    return ComponentBreakdown(
        deltanet_q4_bytes=deltanet_q4_bytes,
        moe_active_q2_bytes=moe_active_q2_bytes,
        full_gqa_q4_bytes=full_gqa_q4_bytes,
        hyper_conn_q4_bytes=hyper_conn_q4_bytes,
        lm_head_bytes=lm_head_bytes,
        shared_expert_q4_bytes=shared_expert_q4_bytes,
        fp16_state_rw_bytes=fp16_state_rw_bytes,
        router_f32_bytes=router_f32_bytes,
        kv_read_bytes=kv_read_bytes,
        moe_all_experts_bytes=moe_all_experts_bytes,
        moe_one_expert_all_layers_bytes=moe_one_expert_all_layers,
        tok_embd_bytes=tok_embd_bytes,
        lm_head_full_bytes=lm_head_full_bytes,
        kv_bytes_per_token=kv_bytes_per_token,
        active_linear_params=active_linear_params,
    )


def expected_unique_experts(n_expert: int, top_k: float, batch_tokens: int) -> float:
    """
    Independent uniform routing expectation of distinct MoE experts loaded
    across a verification batch of `batch_tokens = spec_k + 1` tokens:
        E[U] = E * (1 - (1 - K / E)^B)
    """
    p_select = min(1.0, max(0.0, top_k / float(n_expert)))
    return float(n_expert) * (1.0 - (1.0 - p_select) ** batch_tokens)


def expected_accepted_length(spec_k: int, alpha: float) -> float:
    """
    Expected accepted tokens per verification step (including the 1 bonus token):
        AL(k, alpha) = (1 - alpha^(k + 1)) / (1 - alpha)
    """
    if spec_k <= 0:
        return 1.0
    if abs(1.0 - alpha) < 1e-6:
        return float(spec_k + 1)
    return (1.0 - alpha ** (spec_k + 1)) / (1.0 - alpha)


def spec_verify_bytes_per_emitted_token(
    variant: ModelVariant,
    bd: ComponentBreakdown,
    spec_k: int,
    alpha: float,
    k_act: Optional[float] = None,
    include_draft_cost: bool = True,
) -> Dict[str, float]:
    """
    Compute per-step verify + DFlash2 draft bytes and effective bytes per emitted token.
    In DFlash2 (parallel block drafter), all `spec_k` draft tokens are produced in
    ONE parallel forward pass (B = spec_k + 1) through the 5-layer drafter.
    """
    batch_b = spec_k + 1
    k_eff = k_act if k_act is not None else float(variant.top_k)
    e_unique = expected_unique_experts(variant.n_expert, k_eff, batch_b)
    verify_moe_bytes = e_unique * bd.moe_one_expert_all_layers_bytes

    # Dense weights + LM head + KV are read once for the batch; FP16 state is
    # read+written once per committed token (or against thread-local 64 KB S_tmp).
    verify_bytes = bd.dense_plus_state_bytes + verify_moe_bytes

    if spec_k > 0 and include_draft_cost:
        # DFlash2 1-pass parallel draft: 5 dense layers (~160 MB) + Hot-32K draft head
        draft_head_bytes = variant.df2_draft_vocab * QWEN4_ARCH["n_embd"] * QUANT_BYTES_PER_ELEM["Q4_0"]
        draft_bytes = variant.df2_layers_mb * 1e6 + draft_head_bytes + variant.df2_rank_selector_mb * 1e6
    else:
        draft_bytes = 0.0

    al = expected_accepted_length(spec_k, alpha)
    total_step_bytes = verify_bytes + draft_bytes
    bytes_per_emitted = total_step_bytes / al
    return {
        "spec_k": float(spec_k),
        "batch_b": float(batch_b),
        "e_unique_experts": e_unique,
        "verify_moe_mb": verify_moe_bytes / 1e6,
        "verify_total_mb": verify_bytes / 1e6,
        "draft_mb": draft_bytes / 1e6,
        "al": al,
        "bytes_per_emitted_mb": bytes_per_emitted / 1e6,
        "bytes_per_emitted": bytes_per_emitted,
    }


def prefill_ceiling_tps(
    bd: ComponentBreakdown,
    prompt_len: int,
    peak_gops: float = SM8750_DEFAULT_PEAK_GOPS_I8MM,
    mfu: float = SM8750_DEFAULT_MFU,
) -> Dict[str, float]:
    """
    Compute-bound prefill ceiling per `references/ceilings.md`:
      flops_per_token = 2 * active_linear_params
                      + 4 * n_full_attn_layers * n_heads * head_dim * (L / 2)
                      + deltanet_recurrent_flops
    """
    a = QWEN4_ARCH
    linear_flops = 2.0 * bd.active_linear_params
    attn_flops = 4.0 * a["n_full_attn_layers"] * a["n_head"] * a["n_head_dim"] * (prompt_len / 2.0)
    # DeltaNet recurrent state update: 30 layers * 32 heads * (4 * dk * dk) FLOPs/token
    dn_state_flops = a["n_deltanet_layers"] * a["ssm_dt_rank"] * (4.0 * a["ssm_d_state"] * a["ssm_d_state"])
    total_flops_per_tok = linear_flops + attn_flops + dn_state_flops
    practical_flops_s = mfu * peak_gops * 1e9
    tps = practical_flops_s / total_flops_per_tok
    return {
        "prompt_len": float(prompt_len),
        "gflops_per_tok": total_flops_per_tok / 1e9,
        "linear_gflops": linear_flops / 1e9,
        "attn_gflops": attn_flops / 1e9,
        "dn_state_gflops": dn_state_flops / 1e9,
        "prefill_ceiling_tps": tps,
    }


def parse_gguf_component_overrides(gguf_path: str) -> Dict[str, float]:
    """
    Lightweight GGUF v2/v3 header reader to inspect actual tensor byte sizes when
    a real checkpoint path is passed via `--gguf`. Falls back cleanly if absent.
    """
    if not os.path.isfile(gguf_path):
        raise FileNotFoundError(f"GGUF file not found: {gguf_path}")
    # Map GGUF ggml_type / Tarkh TensorType enum (quanta_core/gguf.hpp) to bytes/elem
    ggml_bpe = {
        0: 4.0,             # F32
        1: 2.0,             # F16
        2: 18.0 / 32.0,     # Q4_0
        8: 34.0 / 32.0,     # Q8_0
        10: 84.0 / 256.0,   # Q2_K
        11: 110.0 / 256.0,  # Q3_K
        12: 144.0 / 256.0,  # Q4_K
        13: 176.0 / 256.0,  # Q5_K
        14: 210.0 / 256.0,  # Q6_K
        15: 292.0 / 256.0,  # Q8_K
        16: 66.0 / 256.0,   # IQ2_XXS
        17: 74.0 / 256.0,   # IQ2_XS
        19: 50.0 / 256.0,   # IQ1_S
        29: 56.0 / 256.0,   # IQ1_M
        30: 2.0,            # BF16
        40: 36.0 / 64.0,    # NVFP4
        41: 18.0 / 128.0,   # Tarkh Q1_0
        42: 18.0 / 64.0,    # Tarkh Q2_0
        64: 46.0 / 256.0,   # Tarkh IQ1_XS
        65: 42.0 / 256.0,   # Tarkh IQ1_XXS
    }
    buckets = {
        "deltanet": 0.0,
        "full_gqa": 0.0,
        "hyper_conn": 0.0,
        "shared_expert": 0.0,
        "router": 0.0,
        "moe_all": 0.0,
        "lm_head_full": 0.0,
    }
    with open(gguf_path, "rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"Not a GGUF file (magic={magic!r})")
        version, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {version}")

        def read_str() -> str:
            (n,) = struct.unpack("<Q", f.read(8))
            return f.read(n).decode("utf-8", errors="replace")

        def skip_val(vtype: int) -> None:
            fixed = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
            if vtype in fixed:
                f.seek(fixed[vtype], os.SEEK_CUR)
            elif vtype == 8:
                read_str()
            elif vtype == 9:
                at, alen = struct.unpack("<IQ", f.read(12))
                for _ in range(alen):
                    skip_val(at)
            else:
                raise ValueError(f"Unknown GGUF metadata type {vtype}")

        for _ in range(n_kv):
            _ = read_str()
            (vt,) = struct.unpack("<I", f.read(4))
            skip_val(vt)

        for _ in range(n_tensors):
            name = read_str()
            (ndims,) = struct.unpack("<I", f.read(4))
            dims = struct.unpack(f"<{ndims}Q", f.read(8 * ndims))
            ttype, _offset = struct.unpack("<IQ", f.read(12))
            elems = 1
            for d in dims:
                elems *= d
            bpe = ggml_bpe.get(ttype, QUANT_BYTES_PER_ELEM["Q2_0"] if "exps" in name else QUANT_BYTES_PER_ELEM["Q4_0"])
            nbytes = elems * bpe
            if "attn_qkv_gate" in name or "ssm_" in name:
                buckets["deltanet"] += nbytes
            elif any(k in name for k in ("attn_q.", "attn_k.", "attn_v.", "attn_output.", "attn_q_norm", "attn_k_norm")):
                buckets["full_gqa"] += nbytes
            elif "hc_" in name:
                buckets["hyper_conn"] += nbytes
            elif "shexp" in name:
                buckets["shared_expert"] += nbytes
            elif "ffn_gate_inp." in name:
                buckets["router"] += nbytes
            elif "exps.weight" in name:
                buckets["moe_all"] += nbytes
            elif name == "output.weight":
                buckets["lm_head_full"] += nbytes

    return {k: v for k, v in buckets.items() if v > 0.0}


def render_markdown_report(
    variants: List[ModelVariant],
    bandwidths: Dict[str, Tuple[str, float]],
    ctx_len: int,
    alpha: float,
    k_act_override: Optional[float],
    peak_gops: float,
    mfu: float,
    measured: Optional[Dict[str, Any]] = None,
    gguf_overrides: Optional[Dict[str, float]] = None,
) -> str:
    lines: List[str] = []
    lines.append("# OnePlus Ace 5 Pro (16 GB · SM8750-AB) — Qwen4-35B-A3B 理论上限账本")
    lines.append("")
    lines.append(
        f"- **硬件锚点**: Snapdragon 8 Elite (SM8750-AB), 16 GB LPDDR5X/5T-9600 "
        f"(理论 `76.8 GB/s` / SoC 总线 `84.8 GB/s`), Oryon v2 (2×Prime 12 MB L2 + 6×Perf 12 MB L2 + 8 MB SLC, 无 L3)"
    )
    lines.append(
        f"- **评测假设**: `ctx={ctx_len}`, DFlash2 单步接受率 `alpha={alpha:.2f}`, "
        f"激活专家 `K_act={k_act_override if k_act_override is not None else 8}`, "
        f"Prefill 实用算力 `{peak_gops * mfu:.0f} GOPS` (`MFU={mfu:.0%}` of `{peak_gops:.0f} GOPS`)"
    )
    if gguf_overrides:
        lines.append("- **张量口径**: 已从真实 GGUF 文件头读取实际张量字节数")
    else:
        lines.append("- **张量口径**: 按 `quanta_core/qwen4exp.hpp` 精确维度与 `gguf.hpp` 量化块大小 (`Q4_0=18B/32`, `Q2_0=18B/64`) 计算")
    lines.append("")

    for v in variants:
        bd = compute_breakdown(v, ctx_len=ctx_len, k_act_override=k_act_override, gguf_overrides=gguf_overrides)
        total_b1 = bd.b1_total_bytes
        lines.append(f"## {v.name} ({v.n_expert}E, 标称常驻 `{v.nominal_active_gib:.2f} GiB` + `{QWEN4_ARCH['ple_flash_gib']:.2f} GiB` Flash PLE)")
        lines.append("")
        lines.append(f"> {v.target_ram_note} · 理论常驻权重 `{bd.resident_weights_bytes / 1073741824:.2f} GiB` · 10 层 Full GQA KV (`K8V4`) = `{bd.kv_bytes_per_token / 1024:.2f} KiB/tok`")
        lines.append("")

        # 1. Per-component byte table
        lines.append("### 1. B=1 解码单 Token 内存读取构成")
        lines.append("")
        lines.append("| 张量组件 | 量化 / 精度 | 单 Token 流量 (MB) | 单 Token 流量 (MiB) | 占比 |")
        lines.append("|---|---|---:|---:|---:|")
        rows = [
            ("DeltaNet 线性注意力 (30L)", f"{v.dense_quant} (+F32 gate/conv)", bd.deltanet_q4_bytes),
            (f"激活 MoE 专家 (40L, K={k_act_override if k_act_override is not None else v.top_k}/{v.n_expert})", v.expert_quant, bd.moe_active_q2_bytes),
            ("Hyper-Connections (40L×2 + Head)", v.dense_quant, bd.hyper_conn_q4_bytes),
            ("Full GQA 注意力 (10L, Q+Gate)", v.dense_quant, bd.full_gqa_q4_bytes),
            ("Hot-64K LM Head (65,816 rows)" if v.use_hot_64k else "Full 248K LM Head", v.lm_head_quant, bd.lm_head_bytes),
            ("Shared Expert (40L)", v.dense_quant, bd.shared_expert_q4_bytes),
            ("FP16 DeltaNet 状态读写 (30L R+W)", "FP16 (2×30 MiB)", bd.fp16_state_rw_bytes),
            (f"Router 路由门控 (40L, {v.n_expert}E)", "F32", bd.router_f32_bytes),
            (f"Full GQA KV 读取 (10L, ctx={ctx_len})", "K8V4" if v.kv_k8v4 else "FP16", bd.kv_read_bytes),
        ]
        for label, qtype, nbytes in rows:
            pct = 100.0 * nbytes / total_b1
            lines.append(f"| {label} | `{qtype}` | {nbytes / 1e6:.2f} | {nbytes / 1048576:.2f} | {pct:.1f}% |")
        lines.append(f"| **合计 (`B=1` Plain Decode)** | — | **{total_b1 / 1e6:.2f}** | **{total_b1 / 1048576:.2f}** | **100.0%** |")
        lines.append("")

        # 2. Bandwidth tiers x spec-k (0..7)
        lines.append(f"### 2. 多带宽档位 × 推测深度 (`spec-k = 0..7`, `alpha = {alpha:.2f}`) 解码上限 (tok/s)")
        lines.append("")
        bw_keys = list(bandwidths.keys())
        header_bws = " | ".join(f"{bandwidths[k][1]:.1f} GB/s (`{k}`)" for k in bw_keys)
        lines.append(f"| `spec-k` | `B` | 期望唯一专家 `E[U]` | 期望接受长 `AL` | 单输出 Token 流量 (MB) | {header_bws} |")
        lines.append("|---:|---:|---:|---:|---:|" + "---:|" * len(bw_keys))

        spec_rows: Dict[int, Dict[str, float]] = {}
        for sk in range(0, 8):
            st = spec_verify_bytes_per_emitted_token(v, bd, sk, alpha=alpha, k_act=k_act_override)
            spec_rows[sk] = st
            tps_cols = " | ".join(f"**{bandwidths[k][1] * 1e9 / st['bytes_per_emitted']:.2f}**" for k in bw_keys)
            lines.append(
                f"| `{sk}` | {int(st['batch_b'])} | {st['e_unique_experts']:.2f} | "
                f"{st['al']:.2f} | {st['bytes_per_emitted_mb']:.1f} | {tps_cols} |"
            )
        lines.append("")

        # 3. Prefill ceiling
        lines.append("### 3. Prefill 算力受限理论上限 (Oryon v2 `i8mm SMMLA`)")
        lines.append("")
        lines.append("| Prompt 长度 | Linear FLOPs/tok (G) | Full-Attn FLOPs/tok (G) | DeltaNet State FLOPs/tok (G) | 实用上限 (`tok/s`) |")
        lines.append("|---:|---:|---:|---:|---:|")
        pf_map: Dict[int, float] = {}
        for plen in (256, 1024, 4096):
            pf = prefill_ceiling_tps(bd, plen, peak_gops=peak_gops, mfu=mfu)
            pf_map[plen] = pf["prefill_ceiling_tps"]
            lines.append(
                f"| `pp{plen}` | {pf['linear_gflops']:.2f} | {pf['attn_gflops']:.2f} | "
                f"{pf['dn_state_gflops']:.2f} | **{pf['prefill_ceiling_tps']:.1f}** |"
            )
        lines.append("")

        # 4. Optional measured comparison
        if measured and v.name in measured:
            m = measured[v.name]
            lines.append(f"### 4. 实测达成率对比 (`{v.name}`)")
            lines.append("")
            lines.append("| 指标 | 实测值 (`tok/s`) | 6t 单丛集上限 | 6t 达成率 | 76.8 GB/s 满频上限 | 满频达成率 |")
            lines.append("|---|---:|---:|---:|---:|---:|")
            bw_6t = bandwidths["oryon_6t_perf"][1] * 1e9
            bw_full = bandwidths["lpddr5x_9600"][1] * 1e9
            if "tg_b1" in m:
                c6 = bw_6t / spec_rows[0]["bytes_per_emitted"]
                cf = bw_full / spec_rows[0]["bytes_per_emitted"]
                val = float(m["tg_b1"])
                lines.append(f"| Plain `B=1` Decode | **{val:.2f}** | {c6:.2f} | {100.0*val/c6:.1f}% | {cf:.2f} | {100.0*val/cf:.1f}% |")
            if "tg_df2" in m:
                sk_m = int(m.get("spec_k", 3))
                sk_m = max(1, min(7, sk_m))
                c6 = bw_6t / spec_rows[sk_m]["bytes_per_emitted"]
                cf = bw_full / spec_rows[sk_m]["bytes_per_emitted"]
                val = float(m["tg_df2"])
                lines.append(f"| DFlash2 (`spec-k={sk_m}`) | **{val:.2f}** | {c6:.2f} | {100.0*val/c6:.1f}% | {cf:.2f} | {100.0*val/cf:.1f}% |")
            if "pp256" in m:
                c_pf = pf_map[256]
                val = float(m["pp256"])
                lines.append(f"| Prefill `pp256` | **{val:.2f}** | {c_pf:.1f} *(算力上限)* | {100.0*val/c_pf:.1f}% | — | — |")
            lines.append("")

    return "\n".join(lines)


def build_json_payload(
    variants: List[ModelVariant],
    bandwidths: Dict[str, Tuple[str, float]],
    ctx_len: int,
    alpha: float,
    k_act_override: Optional[float],
    peak_gops: float,
    mfu: float,
    gguf_overrides: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "hardware": "OnePlus Ace 5 Pro (16 GB RAM, SM8750-AB)",
        "ctx_len": ctx_len,
        "alpha": alpha,
        "bandwidths_gbs": {k: v[1] for k, v in bandwidths.items()},
        "variants": {},
    }
    for v in variants:
        bd = compute_breakdown(v, ctx_len=ctx_len, k_act_override=k_act_override, gguf_overrides=gguf_overrides)
        spec_list = []
        for sk in range(0, 8):
            st = spec_verify_bytes_per_emitted_token(v, bd, sk, alpha=alpha, k_act=k_act_override)
            st["ceilings_tps"] = {k: round(bw * 1e9 / st["bytes_per_emitted"], 2) for k, (_, bw) in bandwidths.items()}
            spec_list.append(st)
        out["variants"][v.name] = {
            "n_expert": v.n_expert,
            "nominal_active_gib": v.nominal_active_gib,
            "calculated_resident_gib": round(bd.resident_weights_bytes / 1073741824, 3),
            "b1_total_mb": round(bd.b1_total_bytes / 1e6, 2),
            "components_mb": {
                "deltanet_q4": round(bd.deltanet_q4_bytes / 1e6, 2),
                "moe_active_q2": round(bd.moe_active_q2_bytes / 1e6, 2),
                "full_gqa_q4": round(bd.full_gqa_q4_bytes / 1e6, 2),
                "hyper_conn_q4": round(bd.hyper_conn_q4_bytes / 1e6, 2),
                "lm_head": round(bd.lm_head_bytes / 1e6, 2),
                "shared_expert_q4": round(bd.shared_expert_q4_bytes / 1e6, 2),
                "fp16_state_rw": round(bd.fp16_state_rw_bytes / 1e6, 2),
                "router_f32": round(bd.router_f32_bytes / 1e6, 2),
                "kv_read": round(bd.kv_read_bytes / 1e6, 2),
            },
            "spec_ceilings": spec_list,
            "prefill_ceilings": [prefill_ceiling_tps(bd, p, peak_gops=peak_gops, mfu=mfu) for p in (256, 1024, 4096)],
        }
    return out


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="SM8750-AB (OnePlus Ace 5 Pro) Qwen4-35B-A3B (96E & 128E) theoretical ceiling & attainment comparator."
    )
    p.add_argument("--model", choices=["96e", "128e", "both"], default="both", help="Model variant to report (default: both).")
    p.add_argument("--ctx", type=int, default=512, help="Working context length for KV read accounting (default: 512).")
    p.add_argument("--alpha", type=float, default=0.80, help="Per-token DFlash2 acceptance probability (default: 0.80).")
    p.add_argument("--k-act", type=float, default=None, help="Override active MoE experts K_act (e.g. from --moe-thresh sweep).")
    p.add_argument("--full-head", action="store_true", help="Model full 248K LM Head instead of Hot-64K.")
    p.add_argument("--bw-6t", type=float, default=56.0, help="Measured 6t single-cluster bandwidth in GB/s (default: 56.0).")
    p.add_argument("--bw-8t", type=float, default=65.0, help="Measured 8t full-core bandwidth in GB/s (default: 65.0).")
    p.add_argument("--peak-gops", type=float, default=SM8750_DEFAULT_PEAK_GOPS_I8MM, help="Measured peak i8mm GEMM GOPS (default: 1450).")
    p.add_argument("--mfu", type=float, default=SM8750_DEFAULT_MFU, help="Prefill practical MFU fraction (default: 0.50).")
    p.add_argument("--gguf", type=str, default=None, help="Optional path to a real .gguf checkpoint to read actual tensor bytes.")
    p.add_argument("--measured", type=str, default=None, help="Optional JSON file with measured tok/s to compute attainment table.")
    p.add_argument("--json", action="store_true", help="Emit machine-readable JSON instead of Markdown.")
    p.add_argument("--dry-run", action="store_true", help="Run with synthetic Ace 5 Pro measured JSON to verify attainment table rendering.")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)

    all_variants = [
        ModelVariant(
            name="96E-Turbo",
            n_expert=96,
            nominal_active_gib=4.74,
            target_ram_note="12 GB 兼容基线 / 16 GB 极速对照档",
            use_hot_64k=not args.full_head,
        ),
        ModelVariant(
            name="128E-Turbo",
            n_expert=128,
            nominal_active_gib=5.80,
            target_ram_note="16 GB Ace 5 Pro 满血主力目标（扣除 ColorOS 15 后保留 3–4 GiB 余量）",
            use_hot_64k=not args.full_head,
        ),
    ]
    if args.model == "96e":
        variants = [all_variants[0]]
    elif args.model == "128e":
        variants = [all_variants[1]]
    else:
        variants = all_variants

    bws = dict(SM8750_DEFAULT_BANDWIDTHS)
    bws["oryon_6t_perf"] = (bws["oryon_6t_perf"][0], args.bw_6t)
    bws["oryon_8t_all"] = (bws["oryon_8t_all"][0], args.bw_8t)

    gguf_overrides = parse_gguf_component_overrides(args.gguf) if args.gguf else None

    measured: Optional[Dict[str, Any]] = None
    if args.measured:
        with open(args.measured, "r", encoding="utf-8") as f:
            raw_m = json.load(f)
        if isinstance(raw_m, dict) and "model" in raw_m and raw_m["model"] not in raw_m:
            measured = {str(raw_m["model"]): raw_m}
        else:
            measured = raw_m
    elif args.dry_run:
        measured = {
            "96E-Turbo": {"tg_b1": 28.4, "tg_df2": 42.1, "spec_k": 3, "pp256": 82.5},
            "128E-Turbo": {"tg_b1": 27.9, "tg_df2": 40.3, "spec_k": 3, "pp256": 81.2},
        }

    if args.json:
        payload = build_json_payload(
            variants=variants,
            bandwidths=bws,
            ctx_len=args.ctx,
            alpha=args.alpha,
            k_act_override=args.k_act,
            peak_gops=args.peak_gops,
            mfu=args.mfu,
            gguf_overrides=gguf_overrides,
        )
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0

    md = render_markdown_report(
        variants=variants,
        bandwidths=bws,
        ctx_len=args.ctx,
        alpha=args.alpha,
        k_act_override=args.k_act,
        peak_gops=args.peak_gops,
        mfu=args.mfu,
        measured=measured,
        gguf_overrides=gguf_overrides,
    )
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

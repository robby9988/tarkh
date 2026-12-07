#!/usr/bin/env python3
"""Static-shape PyTorch reconstruction of Qwen4 DFlash2 (DF2P v1) for QAIRT HTP v79 (SM8750).

Strictly mirrors `quanta_core/qwen4_dflash2.hpp` (Wave 9 DF2P v1):
  - L = 5 dense Qwen3 layers
  - H = 2048, NH = 16, NKV = 2 (GQA 8:1), HD = 128, I = 6144
  - Fixed parallel draft block B = 8 (row 0 = anchor token, rows 1..7 = MASK)
  - Dynamic 2-tap causal grouped conv before & after Attention and MLP (group = 16, G = 128)
  - Sliding 2048-token window backed by fixed kRing = 2064 ring KV slots per layer
  - Rank-256 Candidate Selector hidden projection (2048 -> 256)
  - Target model multi-layer tap projection (n_taps * H = 10240 -> H = 2048) + hidden_norm

All dynamic shapes, dynamic slices, BOOL->FLOAT casts, Einsum, Mod, Floor, Where,
Expand, and ScatterND ops are eliminated by construction so the exported ONNX graph
compiles cleanly on Qualcomm SM8750 Hexagon HTP v79 (6x HVX + 1x HMX, 8 MB VTCM).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

ExportMode = Literal["core_only", "core_plus_selector"]


@dataclass(frozen=True)
class DFlash2Config:
    """Exact DF2P v1 geometry matching `quanta_core/qwen4_dflash2.hpp`."""

    hidden_size: int = 2048          # H_
    num_layers: int = 5              # L_
    num_heads: int = 16              # NH_
    num_kv_heads: int = 2            # NKV_
    head_dim: int = 128              # HD_
    intermediate_size: int = 6144    # I_
    window_size: int = 2048          # window_
    ring_size: int = 2064            # kRing
    block_size: int = 8              # block_size_ / kMaxRows (fixed B=8)
    max_drafts: int = 7              # kMaxDrafts = B - 1
    conv_group: int = 16             # group_ (G = H / group_ = 128)
    rank: int = 256                  # rank_ (Candidate Selector low-rank dim)
    n_taps: int = 5                  # fc.weight [2048, 10240] -> 5 tap layers
    rope_theta: float = 10_000_000.0 # rope_theta_
    rms_eps: float = 1e-6            # eps_
    context_chunk: int = 8           # Static chunk size for context_update graph

    @property
    def num_conv_groups(self) -> int:
        assert self.hidden_size % self.conv_group == 0
        return self.hidden_size // self.conv_group

    @property
    def dyn_cols(self) -> int:
        # 4 * G = 512: [pre_tap0 (G), pre_tap1 (G), post_tap0 (G), post_tap1 (G)]
        return 4 * self.num_conv_groups

    @property
    def q_dim(self) -> int:
        return self.num_heads * self.head_dim

    @property
    def kv_dim(self) -> int:
        return self.num_kv_heads * self.head_dim

    @property
    def gqa_ratio(self) -> int:
        assert self.num_heads % self.num_kv_heads == 0
        return self.num_heads // self.num_kv_heads

    @property
    def total_kv_len(self) -> int:
        # Fixed ring slots (2064) + current bidirectional block (8) = 2072
        return self.ring_size + self.block_size


class HtpRMSNorm(nn.Module):
    """HTP-friendly RMSNorm using Mul(x, x) instead of Pow(x, 2)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean_sq = torch.mean(x * x, dim=-1, keepdim=True)
        inv_rms = torch.rsqrt(mean_sq + self.eps)
        return x * inv_rms * self.weight


def apply_rope_neox_static(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Apply NeoX split-half RoPE using precomputed static cos/sin tables.

    Matches `apply_rope_neox` in `quanta_core/qwen4_dflash2.hpp`:
      x_out[i]        = x[i] * cos[i] - x[i + half] * sin[i]
      x_out[i + half] = x[i + half] * cos[i] + x[i] * sin[i]
    """
    half = x.shape[-1] // 2
    x0 = x[..., :half]
    x1 = x[..., half:]
    y0 = x0 * cos - x1 * sin
    y1 = x1 * cos + x0 * sin
    return torch.cat([y0, y1], dim=-1)


class DynamicGroupedConv2(nn.Module):
    """HTP-friendly static 2-tap causal grouped convolution pair (pre + post).

    Matches `run_conv2` in `quanta_core/qwen4_dflash2.hpp`:
      out[b, c] = resid[b, c]
                + (base0[c] + d0[b, c // group]) * x[b, c]
                + (b > 0 ? (base1[c] + d1[b, c // group]) * x[b - 1, c] : 0)
    """

    def __init__(self, cfg: DFlash2Config) -> None:
        super().__init__()
        self.hidden_size = cfg.hidden_size
        self.block_size = cfg.block_size
        self.group = cfg.conv_group
        self.num_groups = cfg.num_conv_groups
        self.kernel_projection = nn.Linear(cfg.hidden_size, cfg.dyn_cols, bias=False)
        self.base_kernel = nn.Parameter(torch.zeros(4, cfg.hidden_size))
        self.register_buffer(
            "zero_pad",
            torch.zeros(1, 1, cfg.hidden_size, dtype=torch.float32),
            persistent=False,
        )

    def _apply_2tap(
        self,
        x: torch.Tensor,
        d0: torch.Tensor,
        d1: torch.Tensor,
        base0: torch.Tensor,
        base1: torch.Tensor,
        resid: torch.Tensor | None,
    ) -> torch.Tensor:
        G = self.num_groups
        grp = self.group
        B = self.block_size

        x_cur = x.reshape(1, B, G, grp)
        x_prev = torch.cat([self.zero_pad.to(dtype=x.dtype), x[:, : B - 1, :]], dim=1).reshape(
            1, B, G, grp
        )

        w0 = base0 + d0.unsqueeze(-1)
        w1 = base1 + d1.unsqueeze(-1)
        acc = (w0 * x_cur + w1 * x_prev).reshape(1, B, self.hidden_size)
        if resid is not None:
            return resid + acc
        return acc

    def compute_dyn(self, xn: torch.Tensor) -> torch.Tensor:
        return self.kernel_projection(xn)

    def forward_pre(self, xn: torch.Tensor, dyn: torch.Tensor) -> torch.Tensor:
        G = self.num_groups
        grp = self.group
        d0 = dyn[:, :, 0:G]
        d1 = dyn[:, :, G : 2 * G]
        base0 = self.base_kernel[0].reshape(1, 1, G, grp)
        base1 = self.base_kernel[1].reshape(1, 1, G, grp)
        return self._apply_2tap(xn, d0, d1, base0, base1, resid=None)

    def forward_post(
        self,
        x: torch.Tensor,
        dyn: torch.Tensor,
        resid: torch.Tensor,
    ) -> torch.Tensor:
        G = self.num_groups
        grp = self.group
        d0 = dyn[:, :, 2 * G : 3 * G]
        d1 = dyn[:, :, 3 * G : 4 * G]
        base0 = self.base_kernel[2].reshape(1, 1, G, grp)
        base1 = self.base_kernel[3].reshape(1, 1, G, grp)
        return self._apply_2tap(x, d0, d1, base0, base1, resid=resid)


class DFlash2Layer(nn.Module):
    """Single DF2P v1 dense Qwen3 + dynamic 2-tap grouped conv layer."""

    def __init__(self, cfg: DFlash2Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.scale = 1.0 / math.sqrt(float(cfg.head_dim))

        self.input_layernorm = HtpRMSNorm(cfg.hidden_size, cfg.rms_eps)
        self.post_attention_layernorm = HtpRMSNorm(cfg.hidden_size, cfg.rms_eps)

        self.attention_conv = DynamicGroupedConv2(cfg)
        self.q_proj = nn.Linear(cfg.hidden_size, cfg.q_dim, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, cfg.kv_dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, cfg.kv_dim, bias=False)
        self.o_proj = nn.Linear(cfg.q_dim, cfg.hidden_size, bias=False)
        self.q_norm = HtpRMSNorm(cfg.head_dim, cfg.rms_eps)
        self.k_norm = HtpRMSNorm(cfg.head_dim, cfg.rms_eps)

        self.mlp_conv = DynamicGroupedConv2(cfg)
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def _expand_kv_gqa(self, kv: torch.Tensor) -> torch.Tensor:
        """Expand [1, NKV, S, HD] -> [1, NH, S, HD] via pure static Concat.

        Avoids TorchScript `.expand()` which emits `ConstantOfShape + Equal + Where + Expand`.
        """
        gqa = self.cfg.gqa_ratio
        chunks = []
        for h_idx in range(self.cfg.num_kv_heads):
            head_slice = kv[:, h_idx : h_idx + 1, :, :]
            chunks.extend([head_slice] * gqa)
        return torch.cat(chunks, dim=1)

    def forward(
        self,
        h: torch.Tensor,
        xn: torch.Tensor,
        k_ring_l: torch.Tensor,
        v_ring_l: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        cfg = self.cfg
        B = cfg.block_size

        # 2a. Attention dynamic 2-tap conv (pre)
        dyn_a = self.attention_conv.compute_dyn(xn)
        xc = self.attention_conv.forward_pre(xn, dyn_a)

        # 2b. Q/K/V projections
        q = self.q_proj(xc).reshape(1, B, cfg.num_heads, cfg.head_dim).transpose(1, 2)
        k = self.k_proj(xc).reshape(1, B, cfg.num_kv_heads, cfg.head_dim).transpose(1, 2)
        v = self.v_proj(xc).reshape(1, B, cfg.num_kv_heads, cfg.head_dim).transpose(1, 2)

        # 2c. Per-head Q/K RMSNorm + NeoX RoPE
        q = apply_rope_neox_static(self.q_norm(q), rope_cos, rope_sin)
        k = apply_rope_neox_static(self.k_norm(k), rope_cos, rope_sin)

        # 2d. Static ring KV (2064) + bidirectional block KV (8) = 2072 total KV
        k_all = torch.cat([k_ring_l, k], dim=2)
        v_all = torch.cat([v_ring_l, v], dim=2)

        k_exp = self._expand_kv_gqa(k_all)
        v_exp = self._expand_kv_gqa(v_all)

        # Pure MatMul + additive float mask + Softmax
        scores = torch.matmul(q, k_exp.transpose(-2, -1)) * self.scale + attn_mask
        probs = F.softmax(scores, dim=-1)
        attn_out = torch.matmul(probs, v_exp)
        attn_out = attn_out.transpose(1, 2).reshape(1, B, cfg.q_dim)

        # 2e. O-proj + post attention conv + residual + post_attention_layernorm
        o = self.o_proj(attn_out)
        h = self.attention_conv.forward_post(o, dyn_a, resid=h)
        xn_mlp = self.post_attention_layernorm(h)

        # 2f. MLP dynamic 2-tap conv (pre)
        dyn_m = self.mlp_conv.compute_dyn(xn_mlp)
        xc_mlp = self.mlp_conv.forward_pre(xn_mlp, dyn_m)

        # 2g-2h. SwiGLU + down_proj + post MLP conv + residual
        gate = F.silu(self.gate_proj(xc_mlp)) * self.up_proj(xc_mlp)
        mlp_out = self.down_proj(gate)
        h = self.mlp_conv.forward_post(mlp_out, dyn_m, resid=h)
        return h, xn_mlp


class DFlash2DraftCore(nn.Module):
    """Static-shape DFlash2 draft forward graph for HTP v79."""

    def __init__(
        self,
        cfg: DFlash2Config,
        export_mode: ExportMode = "core_plus_selector",
    ) -> None:
        super().__init__()
        if export_mode not in ("core_only", "core_plus_selector"):
            raise ValueError(f"Unsupported export_mode: {export_mode}")
        self.cfg = cfg
        self.export_mode = export_mode

        self.layers = nn.ModuleList([DFlash2Layer(cfg) for _ in range(cfg.num_layers)])
        self.final_norm = HtpRMSNorm(cfg.hidden_size, cfg.rms_eps)
        self.selector_hidden_projection = nn.Linear(cfg.hidden_size, cfg.rank, bias=False)

    def forward(
        self,
        block_embeds: torch.Tensor,
        k_ring: torch.Tensor,
        v_ring: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        h = block_embeds
        xn = self.layers[0].input_layernorm(h)

        for l_idx, layer in enumerate(self.layers):
            k_l = k_ring[l_idx : l_idx + 1]
            v_l = v_ring[l_idx : l_idx + 1]
            h, _ = layer(h, xn, k_l, v_l, rope_cos, rope_sin, attn_mask)
            if l_idx + 1 < self.cfg.num_layers:
                xn = self.layers[l_idx + 1].input_layernorm(h)

        fn = self.final_norm(h)
        fn_draft = fn[:, 1:, :]  # [1, 7, 2048]

        if self.export_mode == "core_only":
            return fn_draft

        hsel = self.selector_hidden_projection(fn_draft)  # [1, 7, 256]
        return fn_draft, hsel


class DFlash2ContextUpdate(nn.Module):
    """Static-shape context-update graph mirroring `Qwen4Dflash2Drafter::update_context()`."""

    def __init__(self, cfg: DFlash2Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.fc = nn.Linear(cfg.n_taps * cfg.hidden_size, cfg.hidden_size, bias=False)
        self.hidden_norm = HtpRMSNorm(cfg.hidden_size, cfg.rms_eps)
        self.k_projs = nn.ModuleList(
            [nn.Linear(cfg.hidden_size, cfg.kv_dim, bias=False) for _ in range(cfg.num_layers)]
        )
        self.v_projs = nn.ModuleList(
            [nn.Linear(cfg.hidden_size, cfg.kv_dim, bias=False) for _ in range(cfg.num_layers)]
        )
        self.k_norms = nn.ModuleList(
            [HtpRMSNorm(cfg.head_dim, cfg.rms_eps) for _ in range(cfg.num_layers)]
        )

    def forward(
        self,
        taps: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        cfg = self.cfg
        C = cfg.context_chunk
        x = self.hidden_norm(self.fc(taps))

        ks = []
        vs = []
        for l_idx in range(cfg.num_layers):
            k = self.k_projs[l_idx](x).reshape(1, C, cfg.num_kv_heads, cfg.head_dim).transpose(1, 2)
            v = self.v_projs[l_idx](x).reshape(1, C, cfg.num_kv_heads, cfg.head_dim).transpose(1, 2)
            k = apply_rope_neox_static(self.k_norms[l_idx](k), rope_cos, rope_sin)
            ks.append(k)
            vs.append(v)

        k_new = torch.cat(ks, dim=0)
        v_new = torch.cat(vs, dim=0)
        return k_new, v_new


def build_rope_tables(
    positions: torch.Tensor,
    head_dim: int = 128,
    rope_theta: float = 10_000_000.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute NeoX RoPE cos/sin tables `[1, 1, seq_len, head_dim // 2]` matching C++."""
    half = head_dim // 2
    idx = torch.arange(half, dtype=torch.float64)
    inv_freq = 1.0 / (float(rope_theta) ** (2.0 * idx / float(head_dim)))
    angles = positions.to(torch.float64).unsqueeze(-1) * inv_freq.unsqueeze(0)
    cos = torch.cos(angles).to(torch.float32).reshape(1, 1, -1, half)
    sin = torch.sin(angles).to(torch.float32).reshape(1, 1, -1, half)
    return cos, sin


def build_static_ring_attn_mask(
    anchor_pos: int,
    ring_pos: torch.Tensor,
    cfg: DFlash2Config,
    mask_value: float = -1e4,
) -> torch.Tensor:
    """Build static additive float mask `[1, 1, B, kRing + B]` matching `run_block_attention()`."""
    B = cfg.block_size
    kRing = cfg.ring_size
    window = cfg.window_size
    mask = torch.full((1, 1, B, kRing + B), mask_value, dtype=torch.float32)

    lo = max(0, anchor_pos - (window - 1))
    valid_ring = (ring_pos >= lo) & (ring_pos < anchor_pos)
    for b in range(B):
        min_pos_b = anchor_pos + b - window + 1
        row_valid = valid_ring & (ring_pos >= min_pos_b)
        mask[0, 0, b, :kRing] = torch.where(
            row_valid,
            torch.zeros(kRing, dtype=torch.float32),
            torch.full((kRing,), mask_value, dtype=torch.float32),
        )

    mask[:, :, :, kRing:] = 0.0
    return mask

#!/usr/bin/env python3
"""Static ONNX export, checker, and ORT parity runner for DFlash2 (SM8750 HTP v79).

Exports fixed-shape ONNX graphs (opset >= 13, default 17) with ZERO dynamic dimensions:
  - `core_only`:          5-layer DFlash2 core -> `fn_draft [1, 7, 2048]`
  - `core_plus_selector`: 5-layer core + Rank-256 selector proj -> `(fn_draft, hsel)`
  - `context_update`:     5-tap projection -> 5-layer K/V `[5, 2, C, 128]`

Examples:
    python3 qairt_npu/export/export_onnx.py --mode core_only --out-dir /tmp/df2_onnx
    python3 qairt_npu/export/export_onnx.py --mode core_plus_selector --out-dir /tmp/df2_onnx
    python3 qairt_npu/export/export_onnx.py --mode context_update --out-dir /tmp/df2_onnx
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import onnx
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from dflash2_model import (  # noqa: E402
    DFlash2Config,
    DFlash2ContextUpdate,
    DFlash2DraftCore,
    build_rope_tables,
    build_static_ring_attn_mask,
)


def init_synthetic_weights(module: torch.nn.Module, seed: int = 42) -> None:
    """Initialize deterministic, well-conditioned synthetic weights for bring-up."""
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, param in module.named_parameters():
            if "weight" in name and param.ndim == 1:
                param.fill_(1.0)
            elif "base_kernel" in name:
                param.normal_(0.0, 0.02, generator=gen)
            else:
                std = 1.0 / max(1.0, float(param.shape[-1]) ** 0.5)
                param.normal_(0.0, std * 0.5, generator=gen)


def make_dummy_inputs(
    mode: str,
    cfg: DFlash2Config,
    seed: int = 123,
) -> Tuple[Tuple[torch.Tensor, ...], List[str], List[str]]:
    gen = torch.Generator().manual_seed(seed)
    if mode in ("core_only", "core_plus_selector"):
        anchor_pos = 64
        block_embeds = torch.randn(1, cfg.block_size, cfg.hidden_size, generator=gen) * 0.5
        k_ring = torch.randn(
            cfg.num_layers, cfg.num_kv_heads, cfg.ring_size, cfg.head_dim, generator=gen
        ) * 0.25
        v_ring = torch.randn(
            cfg.num_layers, cfg.num_kv_heads, cfg.ring_size, cfg.head_dim, generator=gen
        ) * 0.25
        positions = torch.arange(anchor_pos, anchor_pos + cfg.block_size, dtype=torch.int64)
        rope_cos, rope_sin = build_rope_tables(positions, cfg.head_dim, cfg.rope_theta)

        ring_pos = torch.full((cfg.ring_size,), -1, dtype=torch.int64)
        for p in range(anchor_pos):
            ring_pos[p % cfg.ring_size] = p
        attn_mask = build_static_ring_attn_mask(anchor_pos, ring_pos, cfg)

        inputs = (block_embeds, k_ring, v_ring, rope_cos, rope_sin, attn_mask)
        input_names = ["block_embeds", "k_ring", "v_ring", "rope_cos", "rope_sin", "attn_mask"]
        output_names = ["fn_draft"] if mode == "core_only" else ["fn_draft", "hsel"]
        return inputs, input_names, output_names

    if mode == "context_update":
        pos0 = 64
        taps = torch.randn(
            1, cfg.context_chunk, cfg.n_taps * cfg.hidden_size, generator=gen
        ) * 0.5
        positions = torch.arange(pos0, pos0 + cfg.context_chunk, dtype=torch.int64)
        rope_cos, rope_sin = build_rope_tables(positions, cfg.head_dim, cfg.rope_theta)
        inputs = (taps, rope_cos, rope_sin)
        input_names = ["taps", "rope_cos", "rope_sin"]
        output_names = ["k_new", "v_new"]
        return inputs, input_names, output_names

    raise ValueError(f"Unknown mode: {mode}")


def verify_zero_dynamic_dims(model_proto: onnx.ModelProto) -> Dict[str, List[int]]:
    """Verify every input, output, and value_info tensor has strictly static integer dims."""
    dynamic_violations: List[str] = []
    io_shapes: Dict[str, List[int]] = {}

    def _check_vi(vi: onnx.ValueInfoProto, record: bool = False) -> None:
        if not vi.type.HasField("tensor_type"):
            return
        shape = []
        for idx, dim in enumerate(vi.type.tensor_type.shape.dim):
            if dim.HasField("dim_param") and dim.dim_param:
                dynamic_violations.append(f"{vi.name}[{idx}]={dim.dim_param}")
            elif not dim.HasField("dim_value") or dim.dim_value <= 0:
                dynamic_violations.append(f"{vi.name}[{idx}]=<unset:{dim.dim_value}>")
            else:
                shape.append(int(dim.dim_value))
        if record:
            io_shapes[vi.name] = shape

    for vi in model_proto.graph.input:
        _check_vi(vi, record=True)
    for vi in model_proto.graph.output:
        _check_vi(vi, record=True)
    for vi in model_proto.graph.value_info:
        _check_vi(vi, record=False)

    if dynamic_violations:
        raise RuntimeError(
            f"Dynamic or unset dimensions found in ONNX graph: {dynamic_violations}"
        )
    return io_shapes


def dump_calibration_samples(
    calib_dir: Path,
    mode: str,
    cfg: DFlash2Config,
    num_samples: int,
) -> Path:
    """Dump multi-input float32 `.raw` files + `qairt-quantizer` calibration list (`name:=path`)."""
    calib_dir.mkdir(parents=True, exist_ok=True)
    list_path = calib_dir / f"calib_list_{mode}.txt"
    lines: List[str] = []
    for s_idx in range(num_samples):
        inputs, input_names, _ = make_dummy_inputs(mode, cfg, seed=1000 + s_idx)
        pairs: List[str] = []
        for name, tensor in zip(input_names, inputs):
            raw_path = calib_dir / f"s{s_idx:03d}_{name}.raw"
            tensor.detach().cpu().numpy().astype(np.float32).tofile(raw_path)
            pairs.append(f"{name}:={raw_path.resolve()}")
        lines.append(" ".join(pairs))
    list_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return list_path


def run_ort_parity(
    onnx_path: Path,
    torch_outputs: Tuple[torch.Tensor, ...],
    inputs: Tuple[torch.Tensor, ...],
    input_names: List[str],
    output_names: List[str],
) -> Dict[str, Dict[str, float | List[int]]]:
    """Run ONNX Runtime CPU forward pass and verify exact shape & numerical parity."""
    try:
        import onnxruntime as ort
    except ImportError:
        return {"_skipped": {"reason": "onnxruntime not installed"}}

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    feed = {
        name: t.detach().cpu().numpy().astype(np.float32)
        for name, t in zip(input_names, inputs)
    }
    ort_outs = sess.run(output_names, feed)

    report: Dict[str, Dict[str, float | List[int]]] = {}
    for name, ref_t, ort_arr in zip(output_names, torch_outputs, ort_outs):
        ref_arr = ref_t.detach().cpu().numpy().astype(np.float32)
        if list(ref_arr.shape) != list(ort_arr.shape):
            raise RuntimeError(
                f"Shape mismatch on {name}: torch={ref_arr.shape} vs ort={ort_arr.shape}"
            )
        if not np.all(np.isfinite(ort_arr)):
            raise RuntimeError(f"Non-finite values in ORT output {name}")
        diff = np.abs(ref_arr - ort_arr)
        dot = float(np.dot(ref_arr.ravel(), ort_arr.ravel()))
        denom = float(np.linalg.norm(ref_arr.ravel()) * np.linalg.norm(ort_arr.ravel()) + 1e-12)
        cos = dot / denom
        report[name] = {
            "shape": list(ort_arr.shape),
            "cosine": round(cos, 6),
            "max_abs_diff": float(diff.max()),
            "mean_abs_diff": float(diff.mean()),
        }
        if cos < 0.999:
            raise RuntimeError(f"ORT numerical parity failed on {name}: cosine={cos:.6f}")
    return report


def export_one(
    mode: str,
    out_dir: Path,
    cfg: DFlash2Config,
    opset: int = 17,
    external_data: bool = False,
    calib_samples: int = 0,
) -> Dict[str, object]:
    if opset < 13:
        raise ValueError(f"QAIRT HTP requires opset >= 13, got {opset}")

    out_dir.mkdir(parents=True, exist_ok=True)
    if mode in ("core_only", "core_plus_selector"):
        model: torch.nn.Module = DFlash2DraftCore(cfg, export_mode=mode)
    elif mode == "context_update":
        model = DFlash2ContextUpdate(cfg)
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    init_synthetic_weights(model)
    model.eval()

    inputs, input_names, output_names = make_dummy_inputs(mode, cfg)
    with torch.no_grad():
        raw_out = model(*inputs)
    torch_outputs = raw_out if isinstance(raw_out, tuple) else (raw_out,)

    onnx_path = out_dir / f"dflash2_{mode}_b{cfg.block_size}_ring{cfg.ring_size}.onnx"
    export_kwargs = dict(
        opset_version=opset,
        input_names=input_names,
        output_names=output_names,
        do_constant_folding=True,
    )
    try:
        torch.onnx.export(model, inputs, str(onnx_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(model, inputs, str(onnx_path), **export_kwargs)

    onnx.checker.check_model(str(onnx_path))

    model_proto = onnx.load(str(onnx_path), load_external_data=False)
    io_shapes = verify_zero_dynamic_dims(model_proto)
    op_counts: Dict[str, int] = {}
    for node in model_proto.graph.node:
        op_counts[node.op_type] = op_counts.get(node.op_type, 0) + 1

    ort_report = run_ort_parity(onnx_path, torch_outputs, inputs, input_names, output_names)

    calib_list_path = None
    if calib_samples > 0:
        calib_list_path = str(
            dump_calibration_samples(out_dir / f"calib_{mode}", mode, cfg, calib_samples)
        )

    summary = {
        "mode": mode,
        "onnx_path": str(onnx_path),
        "opset": opset,
        "target_soc": "SM8750",
        "dsp_arch": "v79",
        "soc_id": 69,
        "vtcm_mb": 8,
        "io_shapes": io_shapes,
        "unique_ops": sorted(op_counts.keys()),
        "total_nodes": sum(op_counts.values()),
        "ort_parity": ort_report,
        "calib_list": calib_list_path,
    }
    meta_path = out_dir / f"dflash2_{mode}_export_summary.json"
    meta_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Export static-shape DFlash2 (DF2P v1) ONNX graphs for SM8750 HTP v79."
    )
    parser.add_argument(
        "--mode",
        choices=["core_only", "core_plus_selector", "context_update", "all"],
        default="core_plus_selector",
        help="Export boundary mode.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("qairt_npu/artifacts/onnx"),
        help="Directory to write exported ONNX and summary JSON.",
    )
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset (>= 13).")
    parser.add_argument(
        "--hidden-size", type=int, default=2048, help="Override H for quick smoke testing."
    )
    parser.add_argument(
        "--num-layers", type=int, default=5, help="Override L (default 5 = DF2P v1)."
    )
    parser.add_argument(
        "--intermediate-size", type=int, default=6144, help="Override MLP I (default 6144)."
    )
    parser.add_argument(
        "--ring-size", type=int, default=2064, help="Static ring KV slots (default 2064)."
    )
    parser.add_argument(
        "--calib-samples",
        type=int,
        default=0,
        help="If >0, dump N synthetic float32 calibration .raw sets + qairt-quantizer list.",
    )
    args = parser.parse_args()

    cfg = DFlash2Config(
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        intermediate_size=args.intermediate_size,
        ring_size=args.ring_size,
    )

    modes = (
        ["core_only", "core_plus_selector", "context_update"]
        if args.mode == "all"
        else [args.mode]
    )
    for m in modes:
        res = export_one(
            mode=m,
            out_dir=args.out_dir,
            cfg=cfg,
            opset=args.opset,
            calib_samples=args.calib_samples,
        )
        print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

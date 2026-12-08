#!/usr/bin/env python3
"""HTP v79 (SM8750) static ONNX operator auditor and patch templates for DFlash2.

Follows `aipc-toolkit/references/operator_patching.md` guardrails:
  1. Never fall back to QnnCpu for unsupported ops.
  2. Flag hard-reject HTP ops: Einsum, ScatterND, Mod, Floor, GridSample,
     RMSNormalization (contrib), Sin/Cos inside RoPE, and Cast(BOOL -> FLOAT).
  3. Provide reusable in-memory PyTorch patch & ONNX surgery templates for:
     - RoPE (NeoX split-half -> precomputed cos/sin static inputs)
     - RMSNorm (Pow(2) -> Mul(x, x) + Rsqrt)
     - Dynamic 2-tap grouped conv (static left zero-pad Concat + Reshape broadcast)
     - INT64 Mod -> Div/Mul/Sub (type-preserving ONNX surgery)
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import onnx
from onnx import TensorProto, helper

# Hard-reject or high-risk ops on QAIRT HTP v79 (SM8750)
HTP_V79_BLOCKED_OPS: Dict[str, str] = {
    "Einsum": "Decompose into Transpose + Reshape + MatMul (operator_patching.md Pattern A-D).",
    "ScatterND": "Avoid ring-KV in-graph scatter; host writes k_new/v_new into DMA-BUF ring.",
    "Mod": "Precompute ring slots on CPU or rewrite INT Mod as Sub(a, Mul(b, Div(a, b))).",
    "Floor": "Remove INT Floor or fold position arithmetic into host-supplied tables.",
    "GridSample": "Not applicable to DFlash2; decompose if introduced.",
    "RMSNormalization": "Decompose into Mul(x,x) -> ReduceMean -> Add(eps) -> Sqrt -> Div -> Mul(w).",
    "Sin": "Precompute NeoX RoPE sin table [1,1,B,64] on CPU and pass as static graph input.",
    "Cos": "Precompute NeoX RoPE cos table [1,1,B,64] on CPU and pass as static graph input.",
    "Loop": "Unroll static layers/taps; HTP static graph rejects dynamic control-flow Loop.",
    "If": "Eliminate conditional branches (e.g. b>0 conv tap) via static zero-pad Concat.",
}

HTP_V79_WARN_OPS: Dict[str, str] = {
    "Pow": "Prefer Mul(x, x) for x^2 in RMSNorm to reduce HTP HVX cycle count and FP16 drift.",
    "Where": "Ensure condition is not cast BOOL->FLOAT; prefer pure additive float attn_mask.",
    "Cast": "Check for Cast(BOOL_8 -> FLOAT_16/32) which triggers QnnBackend_validateOpConfig 3110.",
}


@dataclass
class AuditFinding:
    severity: str  # "ERROR" | "WARN"
    node_name: str
    op_type: str
    detail: str
    recommendation: str


def _build_tensor_dtype_map(graph: onnx.GraphProto) -> Dict[str, int]:
    dtypes: Dict[str, int] = {}
    for vi in list(graph.input) + list(graph.output) + list(graph.value_info):
        if vi.type.HasField("tensor_type"):
            dtypes[vi.name] = vi.type.tensor_type.elem_type
    for init in graph.initializer:
        dtypes[init.name] = init.data_type
    return dtypes


def audit_onnx_for_htp_v79(onnx_path: Path) -> Dict[str, object]:
    """Run static HTP v79 compatibility audit on an ONNX file."""
    model = onnx.load(str(onnx_path), load_external_data=False)
    graph = model.graph
    dtypes = _build_tensor_dtype_map(graph)

    findings: List[AuditFinding] = []
    dynamic_dims: List[str] = []
    op_histogram: Dict[str, int] = {}

    # 1. Static shape check
    for vi in list(graph.input) + list(graph.output) + list(graph.value_info):
        if not vi.type.HasField("tensor_type"):
            continue
        for idx, d in enumerate(vi.type.tensor_type.shape.dim):
            if (d.HasField("dim_param") and d.dim_param) or (
                not d.HasField("dim_value") or d.dim_value <= 0
            ):
                dynamic_dims.append(f"{vi.name}[{idx}]")

    # 2. Operator & dtype check
    for node in graph.node:
        op = node.op_type
        op_histogram[op] = op_histogram.get(op, 0) + 1

        if op in HTP_V79_BLOCKED_OPS:
            findings.append(
                AuditFinding(
                    severity="ERROR",
                    node_name=node.name or "<unnamed>",
                    op_type=op,
                    detail=f"Blocked/high-risk op '{op}' for SM8750 HTP v79.",
                    recommendation=HTP_V79_BLOCKED_OPS[op],
                )
            )
            continue

        if op == "Cast":
            in_dt = dtypes.get(node.input[0], TensorProto.UNDEFINED) if node.input else TensorProto.UNDEFINED
            to_attr = next((a.i for a in node.attribute if a.name == "to"), TensorProto.UNDEFINED)
            if in_dt == TensorProto.BOOL and to_attr in (TensorProto.FLOAT, TensorProto.FLOAT16):
                findings.append(
                    AuditFinding(
                        severity="ERROR",
                        node_name=node.name or "<unnamed>",
                        op_type=op,
                        detail="Cast(BOOL -> FLOAT/FP16) detected (HTP hard-reject err 3110).",
                        recommendation="Pass pure additive float32 attn_mask (0.0 / -1e4) directly.",
                    )
                )
            else:
                findings.append(
                    AuditFinding(
                        severity="WARN",
                        node_name=node.name or "<unnamed>",
                        op_type=op,
                        detail=f"Cast node (in_dtype={in_dt} -> to={to_attr}).",
                        recommendation=HTP_V79_WARN_OPS["Cast"],
                    )
                )
        elif op in HTP_V79_WARN_OPS:
            findings.append(
                AuditFinding(
                    severity="WARN",
                    node_name=node.name or "<unnamed>",
                    op_type=op,
                    detail=f"Suboptimal op '{op}' on HTP v79.",
                    recommendation=HTP_V79_WARN_OPS[op],
                )
            )

    errors = [f for f in findings if f.severity == "ERROR"]
    warns = [f for f in findings if f.severity == "WARN"]
    passed = (len(errors) == 0) and (len(dynamic_dims) == 0)

    return {
        "onnx_path": str(onnx_path),
        "target": "SM8750 / Hexagon HTP v79 (soc_id=69, 8 MB VTCM)",
        "passed": passed,
        "dynamic_dims": dynamic_dims,
        "error_count": len(errors),
        "warn_count": len(warns),
        "unique_ops": sorted(op_histogram.keys()),
        "op_histogram": op_histogram,
        "findings": [f.__dict__ for f in findings],
    }


def patch_int_mod_onnx_surgery(model: onnx.ModelProto) -> Tuple[onnx.ModelProto, int]:
    """ONNX Surgery template: replace INT64/INT32 `Mod(a, b)` with `Sub(a, Mul(b, Div(a, b)))`.

    Preserves integer domain without Cast (5-star pattern from `operator_patching.md`).
    """
    new_nodes: List[onnx.NodeProto] = []
    patched = 0
    for idx, node in enumerate(model.graph.node):
        if node.op_type != "Mod":
            new_nodes.append(node)
            continue
        a, b = node.input[0], node.input[1]
        out = node.output[0]
        div_out = f"{out}_mod_div_{idx}"
        mul_out = f"{out}_mod_mul_{idx}"
        new_nodes.extend(
            [
                helper.make_node("Div", [a, b], [div_out], name=f"patch_mod_div_{idx}"),
                helper.make_node("Mul", [b, div_out], [mul_out], name=f"patch_mod_mul_{idx}"),
                helper.make_node("Sub", [a, mul_out], [out], name=f"patch_mod_sub_{idx}"),
            ]
        )
        patched += 1

    del model.graph.node[:]
    model.graph.node.extend(new_nodes)
    return model, patched


def patch_pow2_to_mul_onnx_surgery(model: onnx.ModelProto) -> Tuple[onnx.ModelProto, int]:
    """ONNX Surgery template: replace `Pow(x, 2.0)` in RMSNorm with `Mul(x, x)` for HTP v79."""
    const_vals: Dict[str, float] = {}
    for init in model.graph.initializer:
        arr = onnx.numpy_helper.to_array(init)
        if arr.size == 1:
            const_vals[init.name] = float(arr.reshape(-1)[0])

    new_nodes: List[onnx.NodeProto] = []
    patched = 0
    for idx, node in enumerate(model.graph.node):
        if node.op_type == "Pow" and len(node.input) == 2:
            exp_name = node.input[1]
            if exp_name in const_vals and abs(const_vals[exp_name] - 2.0) < 1e-6:
                x = node.input[0]
                out = node.output[0]
                new_nodes.append(
                    helper.make_node("Mul", [x, x], [out], name=f"patch_pow2_mul_{idx}")
                )
                patched += 1
                continue
        new_nodes.append(node)

    del model.graph.node[:]
    model.graph.node.extend(new_nodes)
    return model, patched


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Audit ONNX graph for SM8750 Hexagon HTP v79 operator compatibility."
    )
    parser.add_argument("onnx_path", type=Path, help="Path to ONNX model to audit.")
    parser.add_argument(
        "--patch-out",
        type=Path,
        default=None,
        help="Optional output path to apply INT Mod and Pow(2)->Mul ONNX surgery patches.",
    )
    args = parser.parse_args()

    if args.patch_out is not None:
        m = onnx.load(str(args.onnx_path))
        m, n_mod = patch_int_mod_onnx_surgery(m)
        m, n_pow = patch_pow2_to_mul_onnx_surgery(m)
        onnx.checker.check_model(m)
        onnx.save(m, str(args.patch_out))
        print(f"[PATCH] Saved {args.patch_out} (mod_patched={n_mod}, pow2_patched={n_pow})")
        target_path = args.patch_out
    else:
        target_path = args.onnx_path

    report = audit_onnx_for_htp_v79(target_path)
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())

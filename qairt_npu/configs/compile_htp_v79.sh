#!/usr/bin/env bash
# =============================================================================
# Host-side QAIRT QNN Compilation Pipeline for DFlash2 (SM8750 / Hexagon HTP v79)
#
# Target Hardware: OnePlus Ace 5 Pro (16 GB RAM, SM8750, soc_id=69, dsp_arch=v79,
#                  6x HVX + 1x HMX, 8 MB VTCM, native HMX FP8 activation.hf*weight.f8)
#
# Strictly follows aipc-toolkit guardrails:
#   - Requires QAIRT_SDK_ROOT and QAIRT_TMP_DIR (when /tmp is small tmpfs)
#   - Uses --preserve_io (both layout + datatype) for baseline bring-up
#   - Passes --model libQnnModelDlc.so alongside --dlc_path for offline context
#     binary generation targeting SM8750 (soc_id=69, dsp_arch=v79, vtcm_mb=8)
#   - Never falls back to QnnCpu for unsupported operators
# =============================================================================
set -euo pipefail

PRECISION="${1:-w4a16}"          # w4a16 | w4a8 | fp8_w8a16
ONNX_MODEL="${2:-qairt_npu/artifacts/onnx/dflash2_core_plus_selector_b8_ring2064.onnx}"
CALIB_LIST="${3:-qairt_npu/artifacts/onnx/calib_core_plus_selector/calib_list_core_plus_selector.txt}"
OUT_DIR="${4:-qairt_npu/artifacts/qnn_v79_${PRECISION}}"
HOST_ARCH="${HOST_ARCH:-x86_64-linux-clang}"

if [[ -z "${QAIRT_SDK_ROOT:-}" ]]; then
  echo "[ERROR] QAIRT_SDK_ROOT is not set. Run: source <QAIRT_SDK_ROOT>/bin/envsetup.sh" >&2
  exit 1
fi

if [[ ! -f "${ONNX_MODEL}" ]]; then
  echo "[ERROR] ONNX model not found: ${ONNX_MODEL}" >&2
  exit 1
fi

CONF_TEMPLATE="qairt_npu/configs/htp_v79_sm8750_${PRECISION}.conf"
if [[ ! -f "${CONF_TEMPLATE}" ]]; then
  echo "[ERROR] Unknown precision profile '${PRECISION}'. Expected: w4a16 | w4a8 | fp8_w8a16" >&2
  exit 1
fi

if [[ "${PRECISION}" != "fp8_w8a16" || -z "${FP8_OVERRIDES_JSON:-}" ]]; then
  if [[ ! -f "${CALIB_LIST}" ]]; then
    echo "[ERROR] Calibration list not found: ${CALIB_LIST}" >&2
    echo "        Generate real calibration samples or run export_onnx.py --calib-samples 16" >&2
    exit 1
  fi
fi

export QAIRT_TMP_DIR="${QAIRT_TMP_DIR:-${OUT_DIR}/tmp}"
mkdir -p "${OUT_DIR}" "${QAIRT_TMP_DIR}"

STEM="$(basename "${ONNX_MODEL}" .onnx)"

# Materialize a per-graph .conf with graph_names matching ${STEM} so core_only,
# core_plus_selector, and context_update all compile cleanly without graph-name mismatch.
RESOLVED_CONF="${OUT_DIR}/htp_v79_sm8750_${PRECISION}_${STEM}.resolved.conf"
python3 - "${CONF_TEMPLATE}" "${RESOLVED_CONF}" "${STEM}" << 'PYEOF'
import json, sys
src, dst, graph_name = sys.argv[1], sys.argv[2], sys.argv[3]
with open(src, encoding="utf-8") as f:
    cfg = json.load(f)
cfg["graphs"][0]["graph_names"] = [graph_name]
with open(dst, "w", encoding="utf-8") as f:
    json.dump(cfg, f, indent=2)
PYEOF

EXT_JSON="${OUT_DIR}/htp_v79_sm8750_${PRECISION}_${STEM}_ext.resolved.json"
cat > "${EXT_JSON}" <<EOF
{
  "backend_extensions": {
    "shared_library_path": "${QAIRT_SDK_ROOT}/lib/${HOST_ARCH}/libQnnHtpNetRunExtensions.so",
    "config_file_path": "$(realpath "${RESOLVED_CONF}")"
  }
}
EOF

echo "=== [1/5] Static HTP v79 ONNX Operator Audit ==="
python3 qairt_npu/export/htp_v79_op_checker.py "${ONNX_MODEL}"

echo "=== [2/5] QAIRT Converter Dry-Run (SM8750 / v79) ==="
"${QAIRT_SDK_ROOT}/bin/${HOST_ARCH}/qnn-onnx-converter" \
  --input_network "${ONNX_MODEL}" \
  --dry_run

echo "=== [3/5] Convert & Quantize (${PRECISION}) ==="
DLC_FP32="${OUT_DIR}/${STEM}_fp32.dlc"
DLC_QUANT="${OUT_DIR}/${STEM}_${PRECISION}.dlc"

"${QAIRT_SDK_ROOT}/bin/${HOST_ARCH}/qairt-converter" \
  --input_network "${ONNX_MODEL}" \
  --output_path "${DLC_FP32}" \
  --preserve_io

case "${PRECISION}" in
  w4a16)
    "${QAIRT_SDK_ROOT}/bin/${HOST_ARCH}/qairt-quantizer" \
      --input_dlc "${DLC_FP32}" \
      --output_dlc "${DLC_QUANT}" \
      --input_list "${CALIB_LIST}" \
      --param_quantizer tf \
      --act_quantizer tf \
      --act_bitwidth 16 \
      --weights_bitwidth 4 \
      --use_per_channel_quantization \
      --target_soc_model SM8750
    ;;
  w4a8)
    "${QAIRT_SDK_ROOT}/bin/${HOST_ARCH}/qairt-quantizer" \
      --input_dlc "${DLC_FP32}" \
      --output_dlc "${DLC_QUANT}" \
      --input_list "${CALIB_LIST}" \
      --param_quantizer tf \
      --act_quantizer tf \
      --act_bitwidth 8 \
      --weights_bitwidth 4 \
      --use_per_channel_quantization \
      --algorithms cle \
      --target_soc_model SM8750
    ;;
  fp8_w8a16)
    if [[ -n "${FP8_OVERRIDES_JSON:-}" && -f "${FP8_OVERRIDES_JSON}" ]]; then
      echo "[INFO] Applying v79 native FP8 encodings: ${FP8_OVERRIDES_JSON}"
      "${QAIRT_SDK_ROOT}/bin/${HOST_ARCH}/qairt-converter" \
        --input_network "${ONNX_MODEL}" \
        --quantization_overrides "${FP8_OVERRIDES_JSON}" \
        --float_bitwidth 16 \
        --preserve_io \
        --output_path "${DLC_QUANT}"
    else
      echo "[INFO] FP8_OVERRIDES_JSON not set -> building W8A16 high-acceptance profile for SM8750 v79"
      "${QAIRT_SDK_ROOT}/bin/${HOST_ARCH}/qairt-quantizer" \
        --input_dlc "${DLC_FP32}" \
        --output_dlc "${DLC_QUANT}" \
        --input_list "${CALIB_LIST}" \
        --param_quantizer tf \
        --act_quantizer tf \
        --act_bitwidth 16 \
        --weights_bitwidth 8 \
        --use_per_channel_quantization \
        --target_soc_model SM8750
    fi
    ;;
esac

echo "=== [4/5] Offline Context Binary Generation (SM8750 / soc_id=69 / v79 / 8 MB VTCM) ==="
BIN_STEM="${STEM}_${PRECISION}_sm8750_v79"
"${QAIRT_SDK_ROOT}/bin/${HOST_ARCH}/qnn-context-binary-generator" \
  --backend "${QAIRT_SDK_ROOT}/lib/${HOST_ARCH}/libQnnHtp.so" \
  --model "${QAIRT_SDK_ROOT}/lib/${HOST_ARCH}/libQnnModelDlc.so" \
  --dlc_path "${DLC_QUANT}" \
  --binary_file "${BIN_STEM}" \
  --output_dir "${OUT_DIR}" \
  --config_file "${EXT_JSON}"

echo "=== [5/5] Done ==="
echo "Context binary: ${OUT_DIR}/${BIN_STEM}.bin"
echo ""
echo "Deploy to OnePlus Ace 5 Pro (SM8750, Android ARM64) with:"
echo "  export ADSP_LIBRARY_PATH=\"/data/local/tmp/qairt_v79/hexagon-v79/unsigned\""
echo "  # Required device skel: libQnnHtpV79Skel.so (note: v79 ships no .cat file)"
echo "  # Required host/device stub: libQnnHtpV79Stub.so + libQnnHtp.so + libQnnSystem.so"

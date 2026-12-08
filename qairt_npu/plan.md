# AIPC Project Plan — Qwen4 DFlash2 on SM8750 Hexagon HTP v79

> Strictly adheres to `aipc-toolkit` QAIRT/QNN conventions for **OnePlus Ace 5 Pro**
> (`SM8750`, `soc_id = 69`, `dsp_arch = v79`, `6×HVX + 1×HMX`, `8 MB VTCM`, native HMX FP8).
> Legacy `v75` (Snapdragon 8 Gen 3 / `SM8650`) configurations are explicitly prohibited.

---

## Config

```text
PROJECT_NAME      = tarkh-dflash2-htp-v79
MODEL_NAME        = dflash2_core_plus_selector_b8_ring2064
QAIRT_ENV_SETUP   = ${QAIRT_SDK_ROOT}/bin/envsetup.sh
FLOW              = QNN
OPTIMIZE_LAYOUT   = NO   # Baseline preserve-io=datatype first; opt-in Phase 9 after gates pass
SRC_FRAMEWORK     = PyTorch
TARGET_DEVICE     = Android ARM64 (OnePlus Ace 5 Pro, SM8750, 16 GB RAM)
TARGET_SOC_MODEL  = SM8750
SOC_ID            = 69
DSP_ARCH          = v79
VTCM_MB           = 8
PRECISION         = FP8 / W8A16 (primary for acceptance) | W4A16 (balanced) | W4A8 (max bandwidth)
QUANT_TOOL        = QAIRT (default) / AIMET (for FP8 / AdaRound / SeqMSE overrides)
HOST_DEVICE       = X86 LINUX
HOST_ARCH         = x86_64-linux-clang
TARGET_ARCH       = x86_64-linux-clang (offline host context binary gen -> platform-independent .bin)
CONTEXT_BINARY_GEN= YES
REMOTE_DEVICE_INFO= adb (OnePlus Ace 5 Pro, SM8750)
OPSET             = 17 (>= 13)
```

---

## Pre-Implementation Source Verification Checklist (`quanta_core/qwen4_dflash2.hpp`)

- [x] **Model Family & Layer Count**: DF2P v1, `L_ = 5` dense Qwen3 layers (`H_ = 2048`, `NH_ = 16`, `NKV_ = 2`, `HD_ = 128`, `I_ = 6144`, `eps_ = 1e-6`, `rope_theta_ = 1e7`).
- [x] **Target Model Multi-Layer Taps**: `taps_` parsed dynamically from DF2P index `cfg taps ...`; default `fc.weight` is `[2048 x 10240]` (`n_taps = 5`), followed by `hidden_norm.weight [2048]` and per-layer `k_proj` / `v_proj` + `k_norm` + NeoX RoPE in `update_context()`.
- [x] **Dynamic 2-Tap Grouped Conv**: `group_ = 16`, `G = 128`, `dyn_cols = 4 * G = 512`; per layer has `attention_conv` (`akp [512, 2048]`, `base_a [4, 2048]`) and `mlp_conv` (`mkp [512, 2048]`, `base_m [4, 2048]`), each invoked twice (pre without residual, post with residual).
- [x] **2048 Sliding Ring KV Cache** with logical `window_ = 2048` and `kRing = 2064` physical slots. The two FP16 rings in the CPU drafter use ~10.08 MiB. The ONNX graph uses ~20.16 MiB for its two FP32 ring inputs, concatenates `2064` ring positions with `B = 8` bidirectional block positions, and applies an additive float mask (`0.0` / `-1e4`).
- [x] **Rank-256 Selector & LM Head Connection**: `final_norm` -> `fn_d = fn[1..7]` (`[7, 2048]`); CPU shares main-model `output.weight` (`vocab_ = 248320`) streaming Hot-32K + Qwen4 specials `[248040..248076)` for Top-16; `hidden_projection [256, 2048]` produces `hsel [7, 256]`, then CPU performs 2.3 KB sequential walk over `predecessor_codebook` / `successor_codebook`.

---

## Operator Patching Status

```text
PATCH_NEEDED      = No (all HTP-incompatible ops eliminated by static-graph construction)
PATCH_OPS         = Eliminated at export: Einsum, ScatterND, Mod, Floor, Sin/Cos, Pow(2), Expand/Where, Cast(BOOL->FLOAT)
PATCH_APPROACH    = Approach 1 (In-memory PyTorch static construction) + ONNX Surgery fallback templates in htp_v79_op_checker.py
PATCH_ITERATIONS  = 1 (eliminated TorchScript .expand() -> Where via static Concat in _expand_kv_gqa)
```

---

## Phase Checklist & Mandatory Acceptance Gates

### Local Sandbox Verification (Completed)
- [x] Static PyTorch reconstruction (`qairt_npu/export/dflash2_model.py`)
- [x] Static ONNX export (`core_only`, `core_plus_selector`, `context_update`, opset 17)
- [x] `onnx.checker.check_model()` passed on all 3 graphs
- [x] Zero dynamic dimensions verified across all inputs, outputs, and `value_info`
- [x] `onnxruntime` CPU forward shape & numerical parity (`Cosine = 1.000000`, `MaxAbsDiff <= 3e-6`)
- [x] `htp_v79_op_checker.py` audit: `error_count = 0`, `warn_count = 0`

### QAIRT SDK Host Verification (Execute on Linux x86_64 Host with `QAIRT_SDK_ROOT`)
- [ ] Replace synthetic weights with real `qwen4-dflash2-q4.pack` dequantized FP32 weights
- [ ] Dump >= 128 real multi-turn calibration samples from `quanta_core` (`name:=path` format)
- [ ] Run `qnn-onnx-converter --dry_run` (confirm 0 unsupported ops, 0 CPU fallback)
- [ ] Compile all 3 offline context binaries for `SM8750` (`soc_id=69`, `dsp_arch=v79`, `vtcm_mb=8`):
  - `qairt_npu/configs/compile_htp_v79.sh w4a16 ...`
  - `qairt_npu/configs/compile_htp_v79.sh w4a8 ...`
  - `qairt_npu/configs/compile_htp_v79.sh fp8_w8a16 ...`
- [ ] Perform VTCM sweep (`vtcm_mb=0,2,4,8`) on device if 8 MB triggers `err 0x138d` and record max passing value

### OnePlus Ace 5 Pro (`SM8750`) Real-Device Acceptance Gates
> **Hard Policy**: `Cosine >= 0.95` alone is **NOT** sufficient for speculative decoding acceptance. All 4 gates below must pass simultaneously on Ace 5 Pro:

| Gate | Metric | Pass Threshold | Measurement Method |
|---|---|---|
| G1 | Tensor Fidelity | `Cosine >= 0.99` (FP8/W8A16) / `>= 0.97` (W4A16) | `fn_draft` & `hsel` vs FP32 ONNX CPU baseline |
| G2 | **Draft Top-1 Token Agreement** | **`>= 92%`** | Greedy Top-1 token match across 500 real draft rounds (CPU Hot-32K LM Head + Rank-256 Selector) |
| G3 | **Expected Acceptance Length (AL) Drop** | **`< 5%` relative drop** | Target-model verification simulation vs FP32/CPU Q4_0 baseline (`(AL_base - AL_htp) / AL_base < 0.05`) |
| G4 | **End-to-End Single-Round Draft Latency** | **`< 7.0 ms`** | Wall-clock median over 100 warm rounds on Ace 5 Pro (pack + FastRPC/DMA-BUF + HTP v79 + CPU LM Head) |

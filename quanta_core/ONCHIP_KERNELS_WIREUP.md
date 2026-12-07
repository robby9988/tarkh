# On-Chip DeltaNet & Long-Context Kernels — Single-Point Wireup Guide

This document describes how to wire the three standalone headers added in `feat/onchip-deltanet-longctx` into `quanta_core/qwen4exp.hpp` with minimal, surgical edits after parallel PRs land on `main`.

## 0. Includes (`quanta_core/qwen4exp.hpp`, top of file)

```cpp
#include "deltanet_fused_l2.hpp"
#include "qsa_indexer.hpp"
#include "nvfp4_kv.hpp"
```

All symbols live inside `namespace qc::onchip` and introduce zero naming collisions with existing `qc::` kernels.

---

## 1. DeltaNet 1 MiB L2 Single-Pass Head-Tiled Fused Recurrence (`deltanet_fused_l2.hpp`)

### Target anchors in `quanta_core/qwen4exp.hpp`
- **Single-token decode**: `run_deltanet_step(...)` (around lines 2325–2341)
- **Batched / Speculative verify**: `run_deltanet_batch(...)` (around lines 2450–2479)

### Wireup snippet (`run_deltanet_step` & `run_deltanet_batch`)
1. Precompute `beta_b[t * nv + hv] = sigmoid_f(ba[hv])` and `decay_b[t * nv + hv] = std::exp(ssm_a[hv] * softplus_f(ba[nv + hv] + ssm_dt[hv]))` into stack arrays (`float beta_tmp[8 * 32], decay_tmp[8 * 32]`).
2. Inside `pool_.parallel_steal(nv, 2, [&](int h0, int h1) { ... })`, replace the inner `deltanet_head_fused` loop with:

```cpp
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
qc::onchip::DeltaNetConfig dn_cfg{dk, nk, nv, cfg_.rms_eps};
auto * s_u16 = reinterpret_cast<uint16_t *>(ssm_state_[l].data());
// For B > 1 in run_deltanet_batch, pass qkvz_dim as all 4 token strides for zero-copy ba_.qkvz_b!
const size_t stride = (B > 1) ? static_cast<size_t>(qkvz_dim) : 0u;
qc::onchip::deltanet_head_range_fused_fp16(
    dn_cfg, h0, h1, B, s_u16,
    q_base, k_base, v_base, z_base,
    beta_tmp, decay_tmp, ssm_nw,
    y_out,
    /*write_back_state=*/!spec_recording_,
    /*stats=*/nullptr,
    stride, stride, stride, stride);
#endif
```

- When `B = 1`, each 32 KiB head state is loaded from FP16 **once** into L1D/registers with `prfm pldl1keep`/`pstl1keep` and stored **once**.
- When `B = 4..8` (speculative verification), each 32 KiB head state is promoted into a 64 KiB stack L1D FP32 tile **once**, advances all `B` tokens completely on-chip, and skips write-back when `spec_recording_ == true` (eliminating `ba_.spec_s_tmp` copies).

---

## 2. Qwen4 Native Sparse Attention (QSA) Block Indexer (`qsa_indexer.hpp`)

### Target anchors in `quanta_core/qwen4exp.hpp`
- **Member state** (next to `kv_caches_`, around line 623):
  ```cpp
  std::vector<qc::onchip::QsaBlockIndexer> qsa_indexers_; // [10] full-attn layers
  ```
- **Init** (around line 1118):
  ```cpp
  qsa_indexers_.resize(n_full);
  qc::onchip::QsaConfig qsa_cfg{cfg_.n_head_kv, cfg_.n_head_dim, 4, 2048, 512, 16, 64, opts_.max_ctx};
  for (int i = 0; i < n_full; ++i) qsa_indexers_[i].init(qsa_cfg);
  ```
- **Reset** (`clear_kv_cache`, around line 281): call `idx.reset()` for each indexer.
- **Key ingestion** (`run_full_attn_step` line 2554 / `run_full_attn_batch` line 2715): right after RoPE on `kh`:
  ```cpp
  qsa_indexers_[kv_idx].append_key(hk, pos_, kh);
  ```
- **Sparse token loop** (`run_full_attn_step` line 2590): before scanning `t = 0..seq_len-1` per 4Q group:
  ```cpp
  thread_local qc::onchip::QsaWorkspace qsa_ws;
  thread_local qc::onchip::QsaSelection qsa_sel;
  // Pass q_stride = 2 * dh to read directly from interleaved attn_q_full_ [q|gate] with zero copy:
  qsa_indexers_[kv_idx].select_blocks(hk, seq_len, attn_q_full_.data() + hbase * (2 * dh), 4, qsa_ws, qsa_sel, 2 * dh);
  if (qsa_sel.is_dense_passthrough) {
      // existing dense loop for t = 0..seq_len-1
  } else {
      for (int32_t blk : qsa_sel.selected_blocks) {
          const int t0 = blk * qsa_sel.block_size;
          const int t1 = std::min(t0 + qsa_sel.block_size, seq_len);
          for (int t = t0; t < t1; ++t) { /* existing online FlashAttention step */ }
      }
  }
  ```

---

## 3. Native QAT NVFP4 KV Cache (`nvfp4_kv.hpp`)

### Target anchors in `quanta_core/qwen4exp.hpp`
- **Member state** (next to `kv_caches_`, around line 623):
  ```cpp
  std::vector<qc::onchip::NvFp4KvCache> kv_caches_nvfp4_; // enabled via --kv-nvfp4
  ```
- **KV write** (`run_full_attn_step` line 2554 / `run_full_attn_batch` line 2715):
  ```cpp
  kv_caches_nvfp4_[kv_idx].write_kv(pos_, hk, kh, attn_v_.data() + hk * dh);
  ```
- **GQA-4x attention inner loop** (`run_full_attn_step` lines 2592 & 2609):
  - Replace `dot_q8_0_q8_0_nb_4q(...)` with:
    ```cpp
    qc::onchip::dot_q_k_nvfp4_4q(qh_ptr[0], qh_ptr[1], qh_ptr[2], qh_ptr[3],
                                 kv4.k_ptr(t, hk), dh, scale * kv4.k_tensor_scale, sc);
    ```
  - Replace `accum_q4_0_v_4q(...)` with:
    ```cpp
    qc::onchip::axpy_v_nvfp4_4q(acc[0], acc[1], acc[2], acc[3],
                                kv4.v_ptr(t, hk), dh, w, kv4.v_tensor_scale);
    ```
- **Prefix Cache persistence** (`save_slot` / `restore_slot`, lines 296–297):
  - Call `kv_caches_nvfp4_[i].serialize(pos_, blob)` for `i = 0..9` to write each layer's checksummed NVFP4 KV prefix (288 B/head/token = **30.77% smaller** than K8V4's 416 B/head/token), and `deserialize(...)` in `restore_slot`.

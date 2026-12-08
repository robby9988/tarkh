# On-Chip DeltaNet & Long-Context Kernels — Single-Point Wireup Guide

Use these `quanta_core/qwen4exp.hpp` anchors from `main` after PR #4 (`edf6d4b`, unchanged by PR #5) when integrating the standalone kernels.

Prioritize the two distinct additions. `deltanet_fused_l2.hpp` targets DeltaNet, which accounts for an estimated 39.8% of B=1 decode memory traffic in the [optimization roadmap](../docs/OPTIMIZATION-ROADMAP.md). `nvfp4_kv.hpp` reduces the K8V4 payload by 30.77% at a head dimension of 256.

## 0. Includes (`quanta_core/qwen4exp.hpp`, top of file)

```cpp
#include "deltanet_fused_l2.hpp"
#include "nvfp4_kv.hpp"
```

The headers use `namespace qc::onchip`. Consider `qsa_indexer.hpp` separately using the upstream comparison below.

---

## 1. DeltaNet 1 MiB L2 Single-Pass Head-Tiled Fused Recurrence (`deltanet_fused_l2.hpp`)

### Target anchors in `quanta_core/qwen4exp.hpp`

- **Single-token decode** at `run_deltanet_step()` (line 3770), with `deltanet_head_fused()` inside `pool_.parallel_steal()` (lines 3858–3868).
- **Batched decode and linear speculative verify** at `run_deltanet_batch()` (line 3874), with the linear recurrence and scratch copy at lines 4076–4092. The `ro_tree` branch keeps separate state for each tree path at lines 4032–4074.

### Wireup snippet (`run_deltanet_step` & `run_deltanet_batch`)

1. Precompute `beta_tmp[t * nv + hv] = sigmoid_f(ba[hv])` and `decay_tmp[t * nv + hv] = std::exp(ssm_a[hv] * softplus_f(ba[nv + hv] + ssm_dt[hv]))`. For batch token `t`, `ba` is `ba_b + t * 2 * nv` (line 4083). Size both arrays for the selected `B * nv` path.
2. Call the fused kernel once per head range inside `pool_.parallel_steal(nv, 2, ...)` for the supported FP16 path (`dk <= 128`). For a linear batch, use the Q/K/V/Z bases of `qkvz_b` and `y_b` for `y_out`:

```cpp
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
qc::onchip::DeltaNetConfig dn_cfg{dk, nk, nv, cfg_.rms_eps};
auto * s_u16 = reinterpret_cast<uint16_t *>(ssm_state_[l].data());
// For a batch, all four token strides are qkvz_dim (line 3882).
const size_t stride = static_cast<size_t>(qkvz_dim);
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

- For a single token, pass `B = 1`, zero for all four strides, the existing single-token Q/K/V/Z pointers, and `ssm_y_all_.data()` for `y_out`.
- At `dk = 128`, `B = 1` reads one 32 KiB FP16 state per head and writes it back once when enabled.
- The linear batch advances all `B` tokens through one 64 KiB FP32 stack tile per worker. Speculative verify skips the final write-back and the `ba_.spec_s_tmp` copy. Keep tree verification on the existing path and preserve accepted-path replay in `commit_spec_verify_path()` (line 866).

---

## 2. Standalone QSA Block Indexer (`qsa_indexer.hpp`)

The local `track/upstream-v1.3-rd` branch already contains upstream PR #5 (`c716690e`), which integrates the **Qwen4 Native 40-Tensor QSA Indexer** directly in `qwen4exp.hpp`. During the v1.3.0 sync, benchmark Native QSA against this standalone block-summary indexer on the same models and context workloads, then choose one. Never enable both sparse indexers in the same attention path.

### Target anchors in `quanta_core/qwen4exp.hpp`

- **Member state** next to `kv_caches_` (line 1813):
  ```cpp
  std::vector<qc::onchip::QsaBlockIndexer> qsa_indexers_; // [10] full-attn layers
  ```
- **Init** next to `kv_caches_.resize(n_full)` in `load_tensors()` (lines 2472–2473):
  ```cpp
  qsa_indexers_.resize(n_full);
  qc::onchip::QsaConfig qsa_cfg{cfg_.n_head_kv, cfg_.n_head_dim, 4, 2048, 512, 16, 64, opts_.max_ctx};
  for (int i = 0; i < n_full; ++i) qsa_indexers_[i].init(qsa_cfg);
  ```
- **Reset** in `reset_state()` (line 975). Call `idx.reset()` for each indexer.
- **Key ingestion** after RoPE in `run_full_attn_step()` (lines 4162–4172) and `run_full_attn_batch()` (lines 4419–4430). Use `pos_` in the step and `kv_slot` for each committed linear batch token. Keep index updates consistent with speculative acceptance and prefix restoration.
  ```cpp
  qsa_indexers_[kv_idx].append_key(hk, pos_, kh);
  ```
- **Sparse token loop** in `run_full_attn_step()`, after Q normalization and RoPE and before the unsplit 4Q scan (lines 4285–4299). The split scan starts at line 4224. Preserve its range when selecting sparse blocks.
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

- **Member state** next to `kv_caches_` (line 1813). Initialize each layer with its context/head dimensions and tensor scales near lines 2472–2473.
  ```cpp
  std::vector<qc::onchip::NvFp4KvCache> kv_caches_nvfp4_; // enabled via --kv-nvfp4
  ```
- **KV write** after RoPE at lines 4170–4172 (single token) and 4427–4430 (batch, using `kv_slot` and `vh`).
  ```cpp
  kv_caches_nvfp4_[kv_idx].write_kv(pos_, hk, kh, attn_v_.data() + hk * dh);
  ```
- **GQA-4x attention inner loop** in the split step (lines 4226 and 4245), unsplit step (lines 4301 and 4318), and batch (lines 4466 and 4483).
  - For an NVFP4 cache, use `dot_q_k_nvfp4_4q()` with the four FP32 query heads after normalization and RoPE:
    ```cpp
    qc::onchip::dot_q_k_nvfp4_4q(qh_ptr[0], qh_ptr[1], qh_ptr[2], qh_ptr[3],
                                 kv4.k_ptr(t, hk), dh, scale * kv4.k_tensor_scale, sc);
    ```
  - Use `axpy_v_nvfp4_4q()` on the same cache, with the existing softmax weights:
    ```cpp
    qc::onchip::axpy_v_nvfp4_4q(acc[0], acc[1], acc[2], acc[3],
                                kv4.v_ptr(t, hk), dh, w, kv4.v_tensor_scale);
    ```
- **Accepted-path KV compaction** in `commit_spec_verify_path()` (lines 881–891). Compact NVFP4 rows with the same accepted slot mapping for tree verification.
- **Prefix cache persistence** in `save_slot()` (line 1135), `restore_slot()` (line 1161), and the in-memory counterparts (lines 1078 and 1111). PR #4 writes `Q4SLOT02` via `make_slot_header()` (lines 1507–1509) and rejects trailing data on disk (line 1181). Integrate a versioned NVFP4 representation in the slot layout and validation, including `slot_trunk_flags()`, `valid_slot_header()`, `visit_slot_vectors()` and `read_slot_vectors()`. Keep existing `Q4SLOT01`/`Q4SLOT02` readable with their original layout.
  - `serialize(pos_, blob)` writes a checksummed prefix for each layer. `deserialize(blob.data(), blob.size(), restored_len)` restores it. Validate `restored_len` against the slot position before installing the snapshot. The NVFP4 payload is 288 B/head/token against 416 B/head/token for K8V4 at `dh = 256`.

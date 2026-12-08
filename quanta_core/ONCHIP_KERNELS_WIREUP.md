# On-Chip DeltaNet & Long-Context Kernels — Single-Point Wireup Guide

`quanta_core/qwen4exp.hpp` now integrates the DeltaNet L2 recurrence and the optional NVFP4 KV cache. The standalone QSA indexer remains unwired.

---

## 1. DeltaNet 1 MiB L2 Single-Pass Head-Tiled Fused Recurrence (`deltanet_fused_l2.hpp`)

- `run_deltanet_step()` and `run_deltanet_batch()` share `run_deltanet_l2()`. It precomputes the beta and decay gates, then calls `deltanet_head_range_fused_fp16()` per head range. The batch passes `qkvz_dim` as the stride for all four inputs.
- `--deltanet-fused-l2` enables the fused path on ARM64 builds with FP16 vector arithmetic for `dk <= 128`. The reference recurrence is the default. `--no-deltanet-fused-l2` explicitly selects it, and other builds and larger `dk` always use it.
- At `dk = 128`, a single token reads one 32 KiB FP16 state per head and writes it back once. A linear batch advances all tokens in one 64 KiB FP32 tile per worker and rounds to FP16 on final write-back. Linear speculative verification skips write-back. Tree verification uses its per-path state pool, and `commit_spec_verify_path()` replays accepted nodes.

---

## 2. Standalone QSA Block Indexer (`qsa_indexer.hpp`)

The local `track/upstream-v1.3-rd` branch already contains upstream PR #5 (`c716690e`), which integrates the **Qwen4 Native 40-Tensor QSA Indexer** directly in `qwen4exp.hpp`. During the v1.3.0 sync, benchmark Native QSA against this standalone block-summary indexer on the same models and context workloads, then choose one. Never enable both sparse indexers in the same attention path.

### Target anchors in `quanta_core/qwen4exp.hpp`

- **Member state** next to `kv_caches_`.
  ```cpp
  std::vector<qc::onchip::QsaBlockIndexer> qsa_indexers_; // [10] full-attn layers
  ```
- **Init** alongside the KV cache in `load_tensors()`.
  ```cpp
  qsa_indexers_.resize(n_full);
  qc::onchip::QsaConfig qsa_cfg{cfg_.n_head_kv, cfg_.n_head_dim, 4, 2048, 512, 16, 64, opts_.max_ctx};
  for (int i = 0; i < n_full; ++i) qsa_indexers_[i].init(qsa_cfg);
  ```
- **Reset** in `reset_state()`. Call `idx.reset()` for each indexer.
- **Key ingestion** after RoPE in `run_full_attn_step()` and `run_full_attn_batch()`. Use `pos_` in the step and `kv_slot` for each committed linear batch token. Keep index updates consistent with speculative acceptance and prefix restoration.
  ```cpp
  qsa_indexers_[kv_idx].append_key(hk, pos_, kh);
  ```
- **Sparse token loop** in `run_full_attn_step()`, after Q normalization and RoPE and before the unsplit 4Q scan. Preserve the bounds of each split when selecting sparse blocks.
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

## 3. NVFP4 KV Cache (`nvfp4_kv.hpp`)

- `--kv-nvfp4` selects NVFP4 for Qwen4 full attention and takes precedence over `--kv-k8v4`. It requires a head dimension divisible by 16. Each layer uses a fixed tensor scale of `1.0` for K and V, with an FP8 scale per 16-element block.
- `run_full_attn_step()` and `run_full_attn_batch()` store K after normalization and RoPE. The 4Q scans use `dot_q_k_nvfp4_4q()` and `axpy_v_nvfp4_4q()` for unsplit decode, split decode and batches. Other head groupings use the single-query kernels. `reset_state()` clears the active prefix, and `commit_spec_verify_path()` compacts accepted tree rows.
- `Q4SLOT02` uses flag `1 << 7` for NVFP4. Each full-attention layer writes the first `pos * n_head_kv * (dh / 16)` K blocks followed by the same number of V blocks. Disk and memory restores validate the format before installing state. K8V4 `Q4SLOT01` and `Q4SLOT02` retain their existing layout. At `dh = 256` the KV payload is 288 B/head/token for NVFP4 and 416 B/head/token for K8V4.

# Tarkh Proactive MoE Expert Prefetch & Repack Toolkit (`tools/expert_repack/`)

Target platform: **OnePlus Ace 5 Pro** (Qualcomm Snapdragon 8 Elite / **SM8750**, **16 GB LPDDR5X**, **UFS 4.0 ~4.0 GB/s**).

This directory contains a standalone, zero-conflict prototype for transforming passive on-demand MoE cold-expert paging into **active, precision-guarded lookahead supply** using SM8750's asymmetric dual-cluster CPU topology, alongside an exact 16 GB RAM budget ledger for 128E Dual-Precision and 256E SmallTide upgrades.

---

## 1. SM8750 Dual-Cluster Architecture Mapping

| CPU Cluster | Hardware Resource | Assigned Role in Tarkh Proactive MoE |
|---|---|---|
| **Compute Plane** | **6× Performance Cores** | DeltaNet / Full Attention + Hot/Cached MoE GEMV (`Q2_0`/`Q4_0` NEON/i8mm) |
| **Control & I/O Plane** | **2× 4.32 GHz Prime Cores** (dedicated **12 MB L2**) | Cross-layer Lookahead Router (`blk.<l+1>.ffn_gate_inp`) + Async `pread` / `io_uring` UFS 4.0 Prefetcher |
| **Storage Plane** | **UFS 4.0 (~4.0 GB/s)** | Contiguous 864 KiB `Q2_0` cold-expert slabs + `POSIX_FADV_DONTNEED` page-cache discipline |

### Anti-Bandwidth-Pollution Iron Law
Blindly prefetching all Top-8 experts for layer $l+1$ reads up to $8 \times 864\text{ KiB} \approx 6.75\text{ MiB/layer}$ (~270 MiB/token across 40 layers), saturating UFS 4.0 queues and polluting LPDDR5X bandwidth with tail false positives.

`proactive_expert_engine.hpp` enforces two hard guards:
1. **Top-K Guard (`prefetch_topk = 3`, clamped $\le 4$ under `strict_bandwidth_guard`)**: Only the highest-confidence uncached cold experts are enqueued.
2. **Confidence Gate (`prefetch_conf_thresh = 0.08`)**: Low-probability tail predictions are never prefetched; if truly routed at layer $l+1$ and uncached, they are handled by **SmallTide Adaptive Skip** (skipping uncached cold misses below `adaptive_skip_weight_thresh`, renormalizing remaining active weights while preserving a `min_active_experts` quality floor).

---

## 2. 16 GB RAM Budget & Upgrade Recipes

Aligned with `quanta_core/qwen4exp.hpp` and `quanta_core/gguf.hpp` (`Q2_0` = 18 B / 64 weights = **864 KiB/expert**; `Q4_0` = 18 B / 32 weights = **1,728 KiB/expert**):

- Total RAM: **16.00 GiB**
- ColorOS + System Overhead: **-5.50 GiB**
- LMKD Safety Cushion: **-2.50 GiB**
- KV Cache / SSM State / Scratch: **-0.50 GiB**
- **Resident Model Hard Ceiling**: **`<= 7.50 GiB`**

| Recipe | Architecture | Resident RAM | UFS Cold Slab | Strengths & Trade-offs |
|---|---|---:|---:|---|
| **Baseline 128E** | 128E Uniform `Q2_0` | **5.635 GiB** | 0.00 GiB | Fastest cold-start, zero UFS paging, higher low-bit quantization drift |
| **Recipe A (128E Dual-Precision)** | 128E RAM: Top-25% Hot (32E/L) `Q4_0` + Cold 75% `Q2_0`; HC & Shared Expert `Q8_0`; First/Last 2 DeltaNet & LM Head `Q6_K` | **6.981 GiB** | 0.00 GiB | Covers ~62.7% routing mass at `Q4_0`, eliminates sensitive-layer drift, zero UFS paging |
| **Recipe B (256E SmallTide + Proactive)** | 128E Hot RAM (`Q2_0`) + 128E Cold UFS (`Q2_0`) + 256 MiB fixed Cold Cache + Top-3 Lookahead + Adaptive Skip | **6.216 GiB** | 4.22 GiB | Unlocks 256E capacity under 7.5 GiB RAM; hides >70% cold I/O behind 6×Perf compute |

---

## 3. Quick Start & Verification

### Run C++20 Unit Tests & 40L 256E UFS 4.0 Simulation
```bash
g++ -std=c++20 -O3 -Wall -Wextra -Itools/expert_repack \
    tools/expert_repack/test_proactive_expert_engine.cpp \
    -o /tmp/test_proactive_expert_engine -lpthread
/tmp/test_proactive_expert_engine
```

### Run Expert Heat Profiler & RAM Ledger
```bash
python3 tools/expert_repack/profile_experts.py \
    --cold-cache-mib 256 \
    --output-manifest /tmp/expert_placement_manifest.json
```
To use real calibration traces instead of Zipfian simulation, pass `--trace-128 <trace.csv>` or `--trace-256 <trace.csv>` (CSV columns: `layer,expert_id,count`).

---

## 4. Offline Repacking Pipeline & Tarkh Integration Roadmap

### Offline Repack Workflow
1. **Collect Routing Calibration Trace**: Run 10k–50k representative Chinese/English/Code/Math tokens through Tarkh and log per-layer expert selection counts (`layer,expert_id,count`).
2. **Generate Placement Manifest**: Run `profile_experts.py --trace-256 ... --output-manifest manifest.json` to partition each layer into Hot vs Cold (or `Q4_0` vs `Q2_0` for Recipe A).
3. **Repack GGUF Storage**:
   - *Recipe A*: Requantize `blk.<l>.ffn_{gate,up,down}_exps.weight` hot expert slices to `Q4_0` (splitting into `ffn_*_exps_hot.weight` + `ffn_*_exps_cold.weight` with an index remap table) and upgrade sensitive tensors (`hc_*`, `*_shexp`, `blk.{0,1,38,39}.attn_qkv_gate/ssm_out`) to `Q8_0`/`Q6_K`.
   - *Recipe B*: Keep 128 hot experts per layer in the primary `mmap` GGUF and pack the 128 cold experts per layer into a contiguous 4.22 GiB UFS 4.0 slab (`[gate|up|down]` = 864 KiB aligned to 4 KiB pages for single-`pread` / single-`io_uring` SQE fetch).

### Integration Roadmap into `quanta_core/qwen4exp.hpp` (Future PR)
1. **Stage 1 (Control-Plane Hook)**: Instantiate `ProactiveExpertEngine` inside `Qwen4ExpEngine` pinned to SM8750 Prime core (`control_plane_cpu_core = 6` or `7`). Call `on_layer_attention_start(l, cur_.data())` right before `run_deltanet_step` / `run_full_attn_step`.
2. **Stage 2 (MoE Resolution)**: In `run_moe_step`, pass router top-8 `(top_e, top_w)` to `resolve_layer_experts(l, ...)` using RAII `ScopedExpertBatch`, feeding resolved pointers directly into the existing `pool_.parallel_steal` GEMV loop.
3. **Stage 3 (`io_uring` Upgrade)**: Enable `-DTARKH_HAS_LIBURING` on Android 14+ kernels to replace blocking `pread` syscalls inside `IoUringReaderHook` with batched `IORING_OP_READ` SQEs.

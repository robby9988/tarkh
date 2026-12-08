# Tarkh Proactive MoE Expert Prefetch & Repack Toolkit (`tools/expert_repack/`)

Target platform: **OnePlus Ace 5 Pro** (Qualcomm Snapdragon 8 Elite / **SM8750**, **16 GB LPDDR5X**, **UFS 4.0 ~4.0 GB/s**).

This directory contains the Qwen4Exp proactive cold-expert engine, its standalone tests, and a 16 GB RAM budget ledger for the 128E Dual-Precision and 256E SmallTide recipes. Qwen4Exp enables routing traces and proactive prefetch independently through CLI flags.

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

### Collect Routing Counts and Generate the Placement Manifest

```bash
quanta_core --model model-256e.gguf --prompt-ids 785,3974,13876 \
    --decode 32 --repeats 1 --no-spec --dump-expert-trace /tmp/qwen4-routes.csv

python3 tools/expert_repack/profile_experts.py \
    --trace-256 /tmp/qwen4-routes.csv \
    --cold-cache-mib 256 \
    --output-manifest /tmp/expert_placement_manifest.json
```

Replace the example token IDs with your calibration input and use `--trace-128` for a 128E model. The CSV contains `layer,expert_id,count` rows for prefill and decode, including speculative verification when enabled. The counts reflect the selected routes after regular MoE pruning and before SmallTide skips. Qwen4Exp writes cumulative counts when the engine is destroyed on clean exit. The profiler uses a Zipfian simulation for a recipe when its trace argument is omitted.

---

## 4. Offline Repacking and Runtime Integration

### Offline Repack Workflow

1. Collect representative Chinese, English, code and math routes with `--dump-expert-trace`.
2. Generate a placement manifest with `profile_experts.py`. Recipe A provides the IDs of the 32 `Q4_0` candidates per layer. Recipe B provides both the hot and cold expert IDs for each layer.
3. Assemble the Recipe B GGUF and slab from the same weights. Keep the F32 router rows and `expert_count` in global expert ID order. Store compact hot `blk.<l>.ffn_{gate,up,down}_exps.weight` Q2_0 slices in ascending ID order within each layer, with the tensors' third dimension set to the hot count. The runtime also accepts a full Q2_0 GGUF whose expert slices are indexed by global ID.

#### Recipe B slab format

| Region | Layout |
|---|---|
| Header | Eight magic bytes `TQ4SLAB1`, then four little-endian `uint32` values for `n_layer`, `n_expert`, `n_embd`, `n_ff_exp`, in that order |
| Cold expert bitmap | `ceil(n_layer * n_expert / 8)` bytes. Bit `(layer * n_expert + expert_id) % 8` within its byte is set for each cold expert in `recipe_b_256e_ufs_cold_experts`. |
| Header padding | Zero bytes to the next 4 KiB boundary |
| Expert records | In ascending `(layer, expert_id)` order for set bits, raw Q2_0 `[gate][up][down]` slices, each record zero-padded to 4 KiB. At 2048×512 this is 864 KiB per record. |

### Qwen4Exp Hooks

```bash
quanta_core --model model-256e-hot.gguf --proactive-moe-slab experts.slab \
    --proactive-moe-cache-mb 256 --proactive-moe-cpu -1 --proactive-moe-skip-thresh 0.06
```

1. **Stage 1 is wired.** Before attention or DeltaNet, `ProactiveExpertEngine` predicts the next layer's routing and queues reads for uncached cold experts. A batch uses its last token for lookahead. The default top-3 cap (hard maximum 4) and 0.08 confidence gate still apply. `--proactive-moe-cpu` selects a Linux/Android I/O worker core, with `-1` leaving placement to the OS.
2. **Stage 2 is wired.** Actual routing resolves hot GGUF and cold slab pointers held by `ScopedExpertBatch` during GEMV. The batched path keeps its routing decisions and leases cold weights one token at a time. Once four experts are ready for compute, SmallTide can skip low-weight uncached cold experts and renormalize the survivors. Set `--proactive-moe-skip-thresh 0` to disable skipping. The cold cache defaults to a 256 MiB cap and requires space for one token's cold experts plus one in-flight read. Use either this cache or the legacy `--expert-cache-mib`.
3. **Stage 3 remains planned.** The production reader uses `pread`. The `io_uring` upgrade is tracked separately.

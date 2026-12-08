<p align="center">
  <img src="docs/screenshots/app-icon.png" width="88" alt="Tarkh Monochrome App Icon" />
</p>

<h1 align="center">Tarkh — Private On-Device Mobile AI &amp; USB-C Compute Engine</h1>

<p align="center">
  <a href="https://github.com/robby9988/tarkh/releases"><img src="https://img.shields.io/badge/Android%20APK-Pending%20Device%20Validation-2D6A4F?style=for-the-badge&logo=android&logoColor=white" alt="Tarkh releases (independent Android APK pending device validation)"/></a>
  <a href="https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF"><img src="https://img.shields.io/badge/HF-Qwen4--35B--A3B-111111?style=for-the-badge" alt="Qwen4-35B-A3B Mobile Models"/></a>
  <a href="https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF"><img src="https://img.shields.io/badge/HF-MiniCPM5--15B%20(0%25%20Pruned)-111111?style=for-the-badge" alt="MiniCPM5-15B Mobile Models"/></a>
  <a href="https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile"><img src="https://img.shields.io/badge/HF-Inkling--2--Mini-111111?style=for-the-badge" alt="Inkling-2-Mini Mobile Models"/></a>
  <a href="docs/APP-GUIDE.md"><img src="https://img.shields.io/badge/App%20Guide-Install%20%26%20Setup-52525B?style=for-the-badge" alt="Tarkh App Guide"/></a>
</p>

## Independent Maintenance & Benchmark Status

`robby9988/tarkh` is independently developed and maintained from the [`RubenTorney/tarkh` v1.2.0 release](https://github.com/RubenTorney/tarkh/releases/tag/v1.2.0). Thanks to Ruben Torney for the original Tarkh engine, app, benchmark materials, and model weights. The model downloads below remain hosted by RTorney on Hugging Face.

Tarkh pairs a C++20 on-device LLM runtime (`quanta_core/`) with an offline-first Android app (`quanta_app/`) for Qwen4-35B-A3B, MiniCPM5-15B-A2.5B, and Inkling-2-Mini. `main` is the stable branch and `dev` is the integration branch. Short-lived topic branches such as `feat/*` merge into `dev` through pull requests. Verified milestones advance `main`.

**Independent device benchmarks are pending.** The Galaxy S24 Ultra figures and recordings on this page are the upstream `v1.2.0` historical baseline. The [SM8750 bandwidth model](scripts/bench_ceiling_qwen4.py) estimates theoretical ceilings separately. The independent APK will be published to [this repository's releases](https://github.com/robby9988/tarkh/releases) after device validation. The Dual-ISA Android engine is available via [Core CI artifacts](https://github.com/robby9988/tarkh/actions/workflows/ci-core.yml) or a source build.

## Independent Branch Optimizations & Module Status

| PR | Module | Status |
|---|---|---|
| [#1](https://github.com/robby9988/tarkh/pull/1) | SM8750 bandwidth model, ADB A/B/A harness, and MoE threshold sweep | Standalone evaluation tools for the 16 GB and 12 GB device tiers. |
| [#2](https://github.com/robby9988/tarkh/pull/2) | DFlash2 ONNX export and QAIRT/Hexagon v79 toolchain | Standalone tooling. QNN runtime integration and device validation are pending. |
| [#3](https://github.com/robby9988/tarkh/pull/3), [#12](https://github.com/robby9988/tarkh/pull/12) | Adreno AHB/Vulkan streaming buffers, async fences, and capability probe | Qwen4 Q4_0 prefill uses the streaming pool with `--vk-stream-prefill`. `--vk-pool-mb MiB` sets its memory cap (256 MiB by default). Core CI builds the Android capability probe. |
| [#4](https://github.com/robby9988/tarkh/pull/4) | ARM64 CPU and DFlash2 tuning, prefix slots, PLE cache, THP, and FP16 routing | Integrated into the runtime. THP and FP16 routing are opt-in. |
| [#5](https://github.com/robby9988/tarkh/pull/5), [#9](https://github.com/robby9988/tarkh/pull/9) | Phase-aware sampler, adaptive speculative depth, and loop control | `--phase-sampler` enables Qwen4 CLI decode and non-greedy HTTP chat sampling. `--think-budget N` controls the thinking budget. |
| [#6](https://github.com/robby9988/tarkh/pull/6), [#11](https://github.com/robby9988/tarkh/pull/11) | DeltaNet L2 kernel, NVFP4 KV cache, and QSA indexer | `--kv-nvfp4` selects NVFP4 KV over `--kv-k8v4`. `--deltanet-fused-l2` enables the fused path on ARM64 FP16 builds for `dk <= 128`. `--no-deltanet-fused-l2` selects the reference recurrence. Existing K8V4 `Q4SLOT01` and `Q4SLOT02` remain readable. `qsa_indexer.hpp` remains standalone so the runtime can adopt a single sparse indexer after comparison with Native QSA. |
| [#7](https://github.com/robby9988/tarkh/pull/7), [#13](https://github.com/robby9988/tarkh/pull/13) | 256E expert prefetch, SmallTide, and reasoning evaluation | `--dump-expert-trace CSV` records Qwen4 expert routing on clean exit. `--proactive-moe-slab PATH` enables cold-expert loading, with `--proactive-moe-cache-mb`, `--proactive-moe-cpu`, and `--proactive-moe-skip-thresh` as tuning options. |

The four Qwen4 integrations are opt-in and default off. The existing runtime paths pass the Host regression suite.

## Independent Branch On-Device Benchmarks (Re-benchmark Pending / 待真机重新实测)

Performance, power consumption, and model quality all require fresh on-device measurements on the Ace 5 Pro and Galaxy S24 Ultra. Measure throughput, time to first token (TTFT), peak memory, swap, and thermal decay alongside power and quality. Record the engine commit, model file, run flags, OS build, and thermal conditions for each result.

| Device tier | Qwen4 model | Prefill / decode throughput | TTFT | Peak memory / swap | Thermal decay |
|---|---|---|---|---|---|
| OnePlus Ace 5 Pro, 16 GB, SM8750 (primary) | `128E-Turbo` | Pending re-benchmark | Pending re-benchmark | Pending re-benchmark | Pending re-benchmark |
| Galaxy S24 Ultra, 12 GB (compatibility) | `96E-Turbo` | Pending re-benchmark | Pending re-benchmark | Pending re-benchmark | Pending re-benchmark |

On the host, select the connected phone and set `DEVICE_CORE` and `DEVICE_GGUF` to the device paths for the freshly built engine and matching model. For the 12 GB run, use `MODEL_VARIANT=96e` and a candidate configuration within its memory budget. Keep the model, prompt, and build fixed across the A/B/A samples.

```bash
# Example settings for the 16 GB tier
ADB_SERIAL=your-device-serial
DEVICE_CORE=/data/local/tmp/quanta_core
DEVICE_GGUF=/data/local/tmp/Qwen4-35B-A3B-128E-Turbo.gguf
MODEL_VARIANT=128e
CANDIDATE_ARGS='--no-pack-dense --ple-cache-mib 512'

# Device throughput, memory, and thermal telemetry
python3 scripts/adb_ab_benchmark.py --serial "$ADB_SERIAL" preflight
python3 scripts/adb_ab_benchmark.py --serial "$ADB_SERIAL" ab \
  --binary "$DEVICE_CORE" --model "$DEVICE_GGUF" --candidate-args="$CANDIDATE_ARGS" \
  --samples 6 --thermal-stress 10 --ledger "${MODEL_VARIANT}-device.jsonl"
python3 scripts/adb_ab_benchmark.py --serial "$ADB_SERIAL" quality \
  --binary "$DEVICE_CORE" --model "$DEVICE_GGUF" --candidate-args="$CANDIDATE_ARGS"

# Theoretical bandwidth ceiling (host-side model)
python3 scripts/bench_ceiling_qwen4.py --model "$MODEL_VARIANT" --ctx 512
```

After the A/B/A run, start the same build and model in server mode on the phone. For TTFT, record **First token** in the app's streaming response stats with a fixed prompt and fresh context.

```bash
# Keep this running in a separate terminal with the same settings as above
adb -s "$ADB_SERIAL" shell "'$DEVICE_CORE' --server --host 127.0.0.1 --port 8080 --model '$DEVICE_GGUF' --threads 6 $CANDIDATE_ARGS"

# From the host, forward the phone's loopback port and run the reasoning suite
adb -s "$ADB_SERIAL" forward tcp:8080 tcp:8080
python3 evals/reasoning_suite/eval_reasoning_loops.py --openai-url http://127.0.0.1:8080/v1 \
  --run-name "${MODEL_VARIANT}-device" --output-json "${MODEL_VARIANT}-reasoning.json"
```

## Upstream v1.2.0 Historical Baseline Reference (Galaxy S24 Ultra — Pre-Fork Baseline; Re-measurement Required)

The speed, quality, memory, and `1.0×` recordings below come from the [original `v1.2.0` release](https://github.com/RubenTorney/tarkh/releases/tag/v1.2.0). The mobile measurements refer to the 12 GB Galaxy S24 Ultra where indicated. RTX 3090 values are upstream desktop comparisons.

### Three native mobile engines

1. **`Qwen4-35B-A3B`** — 35B Hybrid MoE + Gated DeltaNet + Vision + Flash PLE (**`58.0 tok/s`** prefill, **`28.8 tok/s`** live HTTP + DFlash2, **`30.7 tok/s`** Zero-RAM Suffix Wide-32, **`0.06 s`** cold boot).
2. **`MiniCPM5-15B-A2.5B`** *(Introduced in `v1.2.0`)* — 15B Sparse MoE (**0% pruned, `160E`**) in `5.10 GiB` (**`27.5–29.5 tok/s`** pure `B=1`, **`23.9 tok/s` at `32K`**, highest 12 GB coding & C++ debugging quality in the upstream evaluation).
3. **`Inkling-2-Mini`** — Ultra-compact `3.17–3.27 GiB` looped MoE with **RAM-resident `Q4_0` KV up to `128K` context (`0 MiB` disk spill)** (**`28.5 tok/s`** `B=1`, **`37.1 tok/s`** Adreno hybrid prefill, **`19.3 tok/s` at `128K`** with `5.18 GiB` RAM still free).

<p align="center">
  <img src="reports/tarkh_v12_three_engines_speed.svg" width="100%" alt="Upstream v1.2.0 historical speed and memory on the Galaxy S24 Ultra" />
</p>

---

### Release highlights from upstream `v1.2.0`

- **Three Complete Native Engines (`Qwen4-35B-A3B` · `MiniCPM5-15B-A2.5B` · `Inkling-2-Mini`)**: Dedicated ARM64 NEON SDOT / `i8mm SMMLA` + T-MAC `Q2_0_SYM` kernels with zero external runtime dependencies.
- **Dual-ISA Android ARM64 APK**: Bundles both portable `libquanta_core.so` (`armv8.2-a+dotprod+fp16`) and flagship `libquanta_core_i8mm.so` (`armv8.6-a+i8mm`) with automatic `/proc/cpuinfo` dispatch at launch.
- **ADPF 6-Thread PowerHAL Hints**. Registers performance-core workers and reports work duration with a `10 ms` target.
- **RAM Reservation Slider (`--ram-reserve-mib`)**. Reserves anonymous RAM for the dense core and hot experts to reduce page eviction.
- **1-Tap Vision (`mmproj`) Toggle & Pictogram**: Automatically detects imported `mmproj-*.gguf` projectors and lets you toggle image input on demand directly in the chat bar.
- **Exact BPE Code Pre-Tokenizer (`19/19` C++ Tests)**: Full `llama-vocab.cpp` parity for `qwen4`, `minicpm5`, and `inkling2` (`size_t`, `std::vector<int>&`, indentation, single-digit splits, `ignore_merges`).
- **Monochrome Swiss Design System & Icon**: Clean obsidian/paper light & dark themes, pure monochrome icon, and unified visual hierarchy across app and documentation.
- **Apple Silicon iOS / iPadOS / macOS C-ABI (`QuantaCore.xcframework`)**: Verified green on `macos-15` CI across all 3 engines and `19/19` kernel tests ([docs/IOS-EXPERIMENTAL.md](docs/IOS-EXPERIMENTAL.md)).

---

### Historical Quality & Speed Matrix (Galaxy S24 Ultra, 12 GB RAM)

Beyond blind perplexity and KLD, the upstream evaluation collected on-device answers for five prompts (*French Tech*, *Python Binary Search*, *French Train Math*, *1789 History*, *C++ `size_t` Underflow Debug*).

<p align="center">
  <img src="reports/tarkh_v12_quality_vs_speed.svg" width="100%" alt="Upstream v1.2.0 historical quality evaluation versus mobile speed" />
</p>

> In the upstream evaluation, **0%-pruned models** (`MiniCPM5-15B 160E`, `Inkling Prism-Max 128E`, and `Qwen4 256E`) preserved C++ and Python reasoning better than heavily pruned (`56–62.5%`) variants, even when blind PPL was close. The `96E` and `48E` variants traded quality for throughput and long-context memory headroom.

---

### Model downloads & historical performance

Download the original weights from RTorney on Hugging Face. The device recommendations, quality scores, and performance figures alongside the links are the upstream `v1.2.0` reference.

<p align="center">
  <img src="reports/tarkh_v12_model_picker_card.svg" width="100%" alt="Upstream v1.2.0 historical model recommendations by device" />
</p>

#### 1. `Qwen4-35B-A3B` — [`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF)

35B Hybrid MoE + Gated DeltaNet + Flash-Streamed PLE (`0 MiB` RAM for the 160M-row n-gram table) + Optional Vision & Speculative Drafters:

| Model / Companion (Live on HF) | Disk / Active RAM | Pruning | Blind PPL / KLD | S24 Ultra (`4K` Decode / `pp256`) | RTX 3090 (`llama.cpp`) | Target Device |
|---|---:|---:|---:|---:|---:|---|
| [**`96E-Turbo-Q4Core-Q2-PV.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-96E-Turbo-Q4Core-Q2-PV.gguf) | `10.10` / **`4.74 GiB`** | `62.5%` (`96E`) | `12.78` / `0.850` | **`21.3`** `B=1` · **`28.8`** HTTP+DF2 · **`30.7`** Suf32 · **`58.0`** `pp256` | — | **12 GB Phones (Fastest 35B, `0.06 s` boot)** |
| [**`128E-Turbo-Q4Core-Q2-PV.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-128E-Turbo-Q4Core-Q2-PV.gguf) | `11.16` / **`5.80 GiB`** | `50.0%` (`128E`) | `11.25` / `0.689` | Fits 12–16 GB (`--ram-reserve-mib 5600`) | — | **12–16 GB Phones (Higher Quality)** |
| [**`128E-Q2-PV.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-128E-Q2-PV.gguf) | `11.92` / **`6.54 GiB`** | `50.0%` (`128E`) | **`10.91`** / `0.651` | 16 GB+ Phones / Tablets | **`132.6`** (`168.0` MTP) · **`4,546`** `pp2048` | **8 GB GPUs, 16 GB Phones & Macs** |
| [**`256E-Q2-PV.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-256E-Q2-PV.gguf) | `21.63` / **`10.90 GiB`** | **`0%` (`256E`)** | **`9.71`** / **`0.472`** | Desktop / 16–24 GB Devices | Fits 12–16 GB GPU | **Zero-Pruning Quality (12–16 GB VRAM / Macs)** |
| [**`qwen4-dflash2-q4.pack`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/qwen4-dflash2-q4.pack) | `212 MiB` | — | 100% lossless | **`2.02×` HTTP speedup** (`0.00 s` load) | — | Pre-packed `Q4PACK4R` drafter for Tarkh App |
| [**`mmproj-Qwen4-35B-A3B-Q8_0.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mmproj-Qwen4-35B-A3B-Q8_0.gguf) / [**`BF16`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mmproj-Qwen4-35B-A3B-BF16.gguf) | `586` / `861 MiB` | — | Vision | 1-tap Vision toggle in Tarkh App | Full Vision | On-device image understanding |
| [**`mtp-Qwen4-35B-A3B-Q4_0.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mtp-Qwen4-35B-A3B-Q4_0.gguf) / [**`Q8_0`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mtp-Qwen4-35B-A3B-Q8_0.gguf) | `1.12` / `1.87 GiB` | — | 100% lossless | Optional `--draft-model` | **`168.0 tok/s`** | Native MTP speculative drafter (`llama.cpp` / Tarkh) |

> **Upstream Wave 13 preview as documented in `v1.2.0`:** `96E-BF16-BalREAP-Q4Core-SymQ2-PerBlockPV` (`4.72 GiB` active, `EN PPL 12.29`, `ML-6Lang 15.31`, `18.8–20.9 tok/s` S24 Ultra, flat `15.0 tok/s` to `64K`) and a planned **0%-pruned `256E-Unpruned-IQ4XS-Q4Core-SymQ2-PerBlockPV`** for 12–16 GB devices.

---

#### 2. `Inkling-2-Mini` — [`RTorney/Inkling-2-Mini-Tarkh-Mobile`](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile)

Compact looped MoE with **RAM-resident `Q4_0` KV up to `128K` context (`0 MiB` disk spill)** and `27.3 MiB` paired EAGLE-3 + Hot-16k draft heads:

| Model / Companion (Live on HF) | Size | Pruning / `K` | Blind 100ch KLD / Top-1 | S24 Ultra `4K` (`B=1` / `EAGLE-3` / `pp256`) | S24 Ultra `128K` (`0` spill) | RTX 3090 (`pp426` / `tg128`) | Target Device |
|---|---:|---:|---:|---:|---:|---:|---|
| [**`Tarkh-v3-Turbo-48E-AllQ2Core-K4-PV2.gguf`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/Inkling-2-Mini-Tarkh-v3-Turbo-48E-AllQ2Core-K4-PV2.gguf) *(+ [`turbo-eagle3`](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/tarkh-v3-turbo-eagle3.q4_0.bin))* | **`3.17 GiB`** | `62.5%` (`48E`, `K=4`) | `0.597` / `70.9%` | **`28.5`** / `22.8` / **`36.1 tok/s`** | **`19.3 tok/s`** *(`5.18 GiB` free)* | `1,411` / **`69.9 tok/s`** | **6–12 GB Phones (Max Speed & `128K`)** |
| [**`Tarkh-v3-Mobile-48E-PureQ2-Q4-K4-PV2.gguf`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/Inkling-2-Mini-Tarkh-v3-Mobile-48E-PureQ2-Q4-K4-PV2.gguf) *(+ [`48e-eagle3`](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/tarkh-v3-eagle3-48e.q4_0.bin))* | **`3.27 GiB`** | `62.5%` (`48E`, `K=4`) | **`0.483`** / **`74.1%`** | **`24.3`** / `20.2` / **`37.1 tok/s`** | **`16.2 tok/s`** *(`4.97 GiB` free)* | `1,411` / **`67.8 tok/s`** | **8–12 GB Phones (Best Compact Quality)** |
| [**`Tarkh-Prism-Max-K6.gguf`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/Inkling-2-Mini-Tarkh-Prism-Max-K6.gguf) | **`7.26 GiB`** | **`0%`** (`128E`, `K=6`) | **`0.098`** / **`89.6%`** *(K=8: `0.081` / `90.5%`)* | *Exceeds 12 GB Android cliff (~6.0 GiB)* | *16 GB+ only* | **`1,207`** / **`61.7 tok/s`** | **16 GB+ Phones, Pi 5 (16 GB), Desktop GPU** |

---

#### 3. `MiniCPM5-15B-A2.5B` — [`RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF) *(Introduced in `v1.2.0`)*

Built natively into `quanta_core/minicpm5.hpp` (4-row NEON SDOT / `i8mm` `Q4_K`/`Q5_K`/`Q6_K` dense core + zero-padding Hybrid-4L slab + T-MAC `Q2_0_SYM` experts + Hot-32K `lm_head`):

| Model (Live on HF) | Size / Active RAM | Pruning / `K` | S24 Ultra `4K` / `16K` / `32K` (`B=1`, `majflt=0`) | S24 Ultra Prefill (`pp128` / `pp256` / `pp512`) | Live 5-Prompt Quality | Target Device |
|---|---:|---:|---:|---:|---:|---|
| [**`MiniCPM5-15B-A2.5B-Tarkh-Mobile-160E-Hybrid4L-Q4Core-Q2SymExp-PV.gguf`**](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF/resolve/main/MiniCPM5-15B-A2.5B-Tarkh-Mobile-160E-Hybrid4L-Q4Core-Q2SymExp-PV.gguf) | **`5.10 GiB`** | **`0%`** (`160E`, `K=16`) | **`27.5–29.5`** / **`25.5`** / **`23.9 tok/s`** | `24.3` / **`26.1`** / `24.0 tok/s` | **`8.1 / 10`** *(C++ Debug `9.5/10`, Math `8.5/10`, FR `8/10`)* | **12 GB Flagships — Best Unpruned Speed & Code Quality** |

---

### Historical Context Scaling (`4K → 128K`, Galaxy S24 Ultra)

<p align="center">
  <img src="reports/tarkh_v12_context_scaling.svg" width="100%" alt="Upstream v1.2.0 historical context scaling from 4K to 128K on the Galaxy S24 Ultra" />
</p>

| Engine & Model | Active RAM | `4K` Decode | `16K` Decode | `32K` Decode | `64K` Decode | `128K` Decode | Prefill (`pp256`) | KV Spill / RAM Free |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`Inkling-2-Mini v3-Turbo`** (`Q4 KV + Quest`) | `3.17 GiB` | **`28.5 tok/s`** | — | — | `16.4 tok/s` | **`19.3 tok/s`** | **`36.1 tok/s`** | `0 MiB` spill · `5.18 GiB` free |
| **`Inkling-2-Mini v3-Mobile`** (`Q4 KV + Quest`) | `3.27 GiB` | **`24.3 tok/s`** | — | — | `14.4 tok/s` | **`16.2 tok/s`** | **`37.1 tok/s`** | `0 MiB` spill · `4.97 GiB` free |
| **`MiniCPM5-15B 160E-Hybrid4L`** (`--ram-reserve-mib 5400`) | `5.10 GiB` | **`27.5–29.5 tok/s`** | **`25.5 tok/s`** | **`23.9 tok/s`** | — | — | **`26.1 tok/s`** | `majflt = 0` · `0 MB` I/O |
| **`Qwen4-35B 96E-BF16-Q4Core`** (`FP16 DeltaNet + K8V4`) | `4.72 GiB` | **`18.8 tok/s`** | — | **`15.4 tok/s`** | **`15.0 tok/s`** | — | **`39.4 tok/s`** | `0` swap · `0.47 s` load |
| **`Qwen4-35B 96E-Turbo-Q4Core`** (`Q4PACK4R + DF2`) | `4.74 GiB` | **`21.3–30.7 tok/s`** | — | — | — | — | **`58.0 tok/s`** | `0` swap · `0.06 s` load |

---

### Historical `1.0×` Real-Time Captures (Unedited, Galaxy S24 Ultra)

<table>
  <tr>
    <td align="center" width="68%">
      <a href="docs/screenshots/qwen4-opencode-live-1x.mp4"><img src="docs/screenshots/qwen4-opencode-live-preview.png" width="100%" alt="Qwen4-35B-A3B Live in OpenCode over USB-C (1.0x real time)" /></a><br/>
      <sub><b>Upstream v1.2.0 · OpenCode over USB-C (1.0×)</b> — <code>18.3 tok/s</code> avg (<code>35.7 tok/s</code> DFlash2 bursts, <code>0.16 s</code> boot, <code>0</code> swap) · <a href="docs/screenshots/qwen4-opencode-live-1x.mp4">Watch MP4</a></sub>
    </td>
    <td align="center" width="32%">
      <a href="docs/screenshots/qwen4-light-app-live-1x.mp4"><img src="docs/screenshots/07-qwen4-light-mode.png" width="100%" alt="Tarkh Light Mode Live (1.0x real time)" /></a><br/>
      <sub><b>Upstream v1.2.0 · Tarkh Light Mode (1.0×)</b> — <code>20.9 tok/s</code> live, <code>1.1 s</code> prefill, <code>0</code> swap · <a href="docs/screenshots/qwen4-light-app-live-1x.mp4">Watch MP4</a></sub>
    </td>
  </tr>
</table>

---

### Upstream `v1.2.0` evaluation protocol

1. **Blind perplexity and KL divergence** compared fixed multilingual and English corpora against the BF16/NVFP4 teacher weights. The evaluation used `llama-perplexity --kl-divergence` for Inkling-2-Mini and PyTorch/C++ parity checks for Qwen4-35B-A3B.
2. **Live answer evaluation** used `/v1/chat/completions` streaming on a Galaxy S24 Ultra (`11,084 MiB` physical RAM) across the five prompts listed above.
3. **Swap telemetry** recorded `/proc/meminfo`, `majflt`, `VmRSS`, and `VmSwap` after `am kill-all` and during the runs, including with larger models such as `Prism-Max-K6` (`7.26 GiB`).

## Install & Run

1. **Install the Android APK.** The independent APK will appear under [robby9988/tarkh Releases](https://github.com/robby9988/tarkh/releases) after device validation. For now, build the APK from source below or download just the Dual-ISA engine from [Core CI artifacts](https://github.com/robby9988/tarkh/actions/workflows/ci-core.yml). For comparison, the original `tarkh-v1.2.0-android-arm64.apk` is available from the [upstream `v1.2.0` release](https://github.com/RubenTorney/tarkh/releases/tag/v1.2.0).
2. **Import a model.** Download a compatible `.gguf` and any optional `.pack`, `eagle3*.bin`, or `mmproj-*.gguf` files and import them in **Tarkh → Models**.
3. **Calibrate and chat.** Tap **Auto-Calibrate**, adjust **RAM Reservation** as needed, and chat offline. Tap **USB Server** to connect tools such as OpenCode or VS Code over USB-C.

- **Full App User & Troubleshooting Guide**: [docs/APP-GUIDE.md](docs/APP-GUIDE.md)
- **USB-C Compute Server (VS Code / OpenCode / Claude Code)**: [docs/USB-COMPUTE-SERVER.md](docs/USB-COMPUTE-SERVER.md)
- **Raspberry Pi 5 / Linux ARM64**: [docs/RASPBERRY-PI.md](docs/RASPBERRY-PI.md)
- **Apple Silicon (iOS / iPadOS / macOS C-ABI)**: [docs/IOS-EXPERIMENTAL.md](docs/IOS-EXPERIMENTAL.md)

---

## Building from Source & Testing

Clone `https://github.com/robby9988/tarkh.git` and run these commands from the repository root. [Core CI](.github/workflows/ci-core.yml) also cross-compiles the on-chip test for Linux ARM64 and the Vulkan/AHardwareBuffer probe for Android.

```bash
# Host C++20 test suites
out=$(mktemp -d)
g++ -std=c++20 -O3 -Wall -Wextra -Iquanta_core quanta_core/test_kernels.cpp -o "$out/test_kernels" -pthread -ldl && "$out/test_kernels"
g++ -std=c++20 -O3 -Wall -Wextra -Iquanta_core quanta_core/test_phase_sampler.cpp -o "$out/test_phase_sampler" && "$out/test_phase_sampler"
g++ -std=c++20 -O3 -Wall -Wextra -Iquanta_core quanta_core/test_onchip_kernels.cpp -o "$out/test_onchip_kernels" && "$out/test_onchip_kernels"
g++ -std=c++20 -O3 -Wall -Wextra -Itools/expert_repack tools/expert_repack/test_proactive_expert_engine.cpp -o "$out/test_proactive_expert_engine" -pthread && "$out/test_proactive_expert_engine"

# Host CLI and C API
g++ -std=c++20 -O2 -Wall -Wextra -Iquanta_core quanta_core/main.cpp -o "$out/quanta_core" -pthread -ldl
g++ -std=c++20 -O2 -Wall -Wextra -Iquanta_core -c quanta_core/quanta_c_api.cpp -o "$out/quanta_c_api.o"

# Node tests and all tracked Python scripts
npm test
git ls-files -z -- '*.py' | PYTHONPYCACHEPREFIX="$out/python-cache" xargs -0 python3 -m py_compile
python3 evals/reasoning_suite/eval_reasoning_loops.py --dry-run
```

```bash
# Dual-ISA ARM64 Android engines (NDK 28)
./bin/build-quanta-core.sh

# Flutter static analysis, widget tests, and local release-mode APK
(cd quanta_app && flutter analyze && flutter test && flutter build apk --release --target-platform android-arm64)
```

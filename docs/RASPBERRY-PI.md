# Running Tarkh (`quanta_core`) on Raspberry Pi (Pi 5 & Pi 4 — Linux ARM64)

The [independently maintained Tarkh engine](https://github.com/robby9988/tarkh) inherits C++20 CPU inference for **`Qwen4-35B-A3B`**, **`MiniCPM5-15B-A2.5B`**, and **`Inkling-2-Mini`** from [Ruben Torney's `v1.2.0`](https://github.com/RubenTorney/tarkh/releases/tag/v1.2.0). The Raspberry Pi 5 build targets Cortex-A76 with DotProd and FP16.

> The model sizes, memory residency, page faults, and performance figures in the hardware notes are upstream `v1.2.0` references. Independent-branch Raspberry Pi measurements are **pending re-benchmarking on hardware**.

## Quick Start on Raspberry Pi 5 (8 GB or 16 GB)

```bash
git clone https://github.com/robby9988/tarkh.git
cd tarkh

# 1. Compile natively for Cortex-A76 (armv8.2-a+dotprod+fp16)
chmod +x bin/build-linux-arm64.sh
./bin/build-linux-arm64.sh

# 2. Auto-calibrate your Raspberry Pi's LPDDR4X bandwidth & threads
./quanta_core_arm64 --calibrate

# 3. Download mobile & edge GGUF models from Hugging Face:
#    - Inkling-2-Mini (128K): https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile
#    - Qwen4-35B-A3B (35B MoE): https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF

# 4a. Pi 5 (8 GB) — Compact Ultra-Fast Inkling-2-Mini v3-Mobile (3.27 GiB) + EAGLE-3 + 128K Q4 KV
./quanta_core_arm64 --server --host 127.0.0.1 --port 8080 \
  --model Inkling-2-Mini-Tarkh-v3-Mobile-48E-PureQ2-Q4-K4-PV2.gguf \
  --draft-model tarkh-v3-eagle3-48e.q4_0.bin --hot-head-tau 1.5 \
  --spec-k 2 --spec-min-p 0.60 \
  --threads 4 --ctx 131072 --kv-cold-q4 --kv-ram-hot 2048 --attn-quest 1024

# 4b. Pi 5 (16 GB) — Full Unpruned 128E Quality (Prism-Max-K6, 7.26 GiB) or Qwen4-35B-A3B (10.10 GiB)
./quanta_core_arm64 --server --host 127.0.0.1 --port 8080 \
  --model Inkling-2-Mini-Tarkh-Prism-Max-K6.gguf \
  --no-spec --mlock --threads 4 --ctx 131072 --kv-cold-q4 --kv-ram-hot 4096 --attn-quest 1024
```

## Hardware Notes from Upstream `v1.2.0`

- **Raspberry Pi 5 (8 GB RAM)**: Run **`Inkling-2-Mini-Tarkh-v3-Mobile`** (`3.27 GiB`) or **`v3-Turbo`** (`3.17 GiB`) — fits 100% RAM-resident with `128K` `Q4_0` KV (`1.27 GiB`, zero disk spill!) — or **`MiniCPM5-15B-A2.5B`** (`5.10 GiB`, 0% pruned) / **`Qwen4-35B-A3B 96E`** (`4.72 GiB` active RAM + Flash PLE) with `--ram-reserve-mib 4800`.
- **Raspberry Pi 5 (16 GB RAM)**: Entire **`Inkling-2-Mini-Tarkh-Prism-Max-K6`** (`7.26 GiB`, **0% pruned `128E`, KLD `0.0981`, Top-1 `89.62%`**) or **`Qwen4-35B-A3B 128E/256E`** + full `128K` KV cache stay **100% resident in LPDDR4X RAM** via `--mlock` + Linux `MADV_HUGEPAGE` with **zero page faults (`majflt = 0`)**!
- **Two-Stage Hot-Head + EAGLE-3**: Passing `--draft-model tarkh-v3-eagle3-48e.q4_0.bin --hot-head-tau 1.5` enables both EAGLE-3 speculative decoding and the Hot-16k `lm_head` shortlist (`-228 MiB` RAM, `3×–5.5×` faster vocabulary projection, lossless output).
- **Raspberry Pi 4 (Cortex-A72, no `dotprod`)**: Compiles cleanly via `./bin/build-linux-arm64.sh` using the portable fallback path (`-march=native`), though Pi 5's `vdotq_s32` + faster LPDDR4X is dramatically faster.
- **Zero Vulkan required**: On Linux ARM64 without Vulkan headers, `AdrenoVk` compiles out cleanly to CPU-only mode with zero dependencies.

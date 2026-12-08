# Tarkh Mobile App Guide — Installation, Setup & Daily Use

**Tarkh** is an offline-first Android workspace app (`quanta_app/`) with a C++20 ARM64 inference engine (`quanta_core`). It runs **`Qwen4-35B-A3B`**, **`MiniCPM5-15B-A2.5B`**, and **`Inkling-2-Mini`** on-device.

> [robby9988/tarkh](https://github.com/robby9988/tarkh) builds on [Ruben Torney's original `v1.2.0` release](https://github.com/RubenTorney/tarkh/releases/tag/v1.2.0). The speed, quality, memory, startup, and thermal figures in this guide are upstream historical references or sizing estimates. The independent build is **pending on-device re-benchmarking**.

---

## 1. System Requirements & Hardware Dispatch

| Tier | Recommended RAM | Model suggestions | Upstream decode reference |
|---|---:|---|---:|
| **6–8 GB Phones** *(e.g. Galaxy S20 FE, mid-range)* | 6–8 GB | `Inkling-2-Mini v3-Turbo` (`3.17 GiB`) or `v3-Mobile` (`3.27 GiB`) | `12–22 tok/s` |
| **12 GB Flagships** *(e.g. Galaxy S24 Ultra, SD8 Gen 2/3/Elite)* | 12 GB | **`MiniCPM5-15B-A2.5B 160E`** (`5.10 GiB`, 0% pruned), **`Qwen4-35B 96E`** (`4.72 GiB` active RAM), **`Inkling-2-Mini v3`** (`128K` ctx) | **`18–30+ tok/s`** |
| **16 GB+ Phones / Tablets / Pi 5 (16 GB) / Macs** | 16 GB+ | **`Inkling-2-Mini Prism-Max-K6`** (`7.26 GiB`, 0% pruned `128E`), **`Qwen4-35B 128E / 256E`** | `15–30+ tok/s` |

- **Automatic Dual-ISA Dispatch (`v1.2.0`)**: The Android ARM64 APK bundles **both** `libquanta_core.so` (portable ARMv8.2-A `dotprod+fp16` for Snapdragon 865/888/Exynos/Dimensity) and `libquanta_core_i8mm.so` (ARMv8.6-A `i8mm SMMLA` for Snapdragon 8 Gen 2/3/Elite & Tensor G3/G4). Tarkh inspects `/proc/cpuinfo` automatically on launch and picks the fastest safe binary for your chip.
- **ADPF PowerHAL hints (`v1.2.0`)**: Tarkh's worker pool registers thread IDs with Android's performance hint API and reports work duration with a `10 ms` target.

---

## 2. Step-by-Step Installation

### Step 1 — Install the Android APK
1. The independent APK will be published to [robby9988/tarkh Releases](https://github.com/robby9988/tarkh/releases) after device validation. For now, clone `https://github.com/robby9988/tarkh.git` and follow the [source build instructions](../README.md#building-from-source--testing). [Core CI](https://github.com/robby9988/tarkh/actions/workflows/ci-core.yml) provides the Dual-ISA engine artifact. For upstream comparison, `tarkh-v1.2.0-android-arm64.apk` is available from [RubenTorney/tarkh `v1.2.0`](https://github.com/RubenTorney/tarkh/releases/tag/v1.2.0).
2. If prompted by Android, allow **Install unknown apps** for your browser or file manager.
3. Open **Tarkh**.

### Step 2 — Download a Model (+ Optional Companions)
Download one `.gguf` file from Hugging Face onto your phone's `Downloads` folder:

The figures in parentheses are from the upstream `v1.2.0` model reference.

- **Best Coding & Reasoning Quality on 12 GB Phones (0% Pruned)**:
  - From [`RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF):
    - **`MiniCPM5-15B-A2.5B-Tarkh-Mobile-160E-Hybrid4L-Q4Core-Q2SymExp-PV.gguf`** (`5.10 GiB` — `27.5–29.5 tok/s` B=1, `23.9 tok/s` at `32K` context, zero pruning).
- **Flagship 35B Multimodal MoE (`Qwen4-35B-A3B`)**:
  - From [`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF):
    - **`Qwen4-35B-A3B-Tarkh-Mobile-96E-Turbo-Q4Core-Q2-PV.gguf`** (`10.10 GiB` disk / `4.74 GiB` active RAM — fastest 35B, `57.99 tok/s` prefill, `28.84 tok/s` HTTP + DFlash2).
    - Optional drafter: **`qwen4-dflash2-q4.pack`** (`212 MiB` — 2× faster live HTTP decode, `0.00 s` load).
    - Optional Vision projector: **`mmproj-Qwen4-35B-A3B-Q8_0.gguf`** (`586 MiB` — enables on-device image analysis).
- **Ultra-Compact 128K Long-Context (`Inkling-2-Mini`)**:
  - From [`RTorney/Inkling-2-Mini-Tarkh-Mobile`](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile):
    - **`Inkling-2-Mini-Tarkh-v3-Mobile-48E-PureQ2-Q4-K4-PV2.gguf`** (`3.27 GiB`, best compact quality) + **`tarkh-v3-eagle3-48e.q4_0.bin`** (`27.3 MiB`).
    - Or **`Inkling-2-Mini-Tarkh-v3-Turbo-48E-AllQ2Core-K4-PV2.gguf`** (`3.17 GiB`, max speed `28.5 tok/s` B=1, `19.3 tok/s` at `128K`) + **`tarkh-v3-turbo-eagle3.q4_0.bin`** (`27.3 MiB`).

### Step 3 — Import Models & Companions in Tarkh
1. Open the **Models** drawer (`≡` or top model pill) and tap **Import Model**.
2. Select your `.gguf` file.
3. To add a speculative drafter (`.pack` or `eagle3*.bin`) or Vision projector (`mmproj-*.gguf`), import it through the exact same **Import** flow — Tarkh automatically detects `.pack`, `eagle3`, and `mmproj` companions and pairs them with the matching model family!
   - *Tip for `Inkling-2-Mini`*: Keep `tarkh-v3-turbo-eagle3.q4_0.bin` alongside `v3-Turbo` and `tarkh-v3-eagle3-48e.q4_0.bin` alongside `v3-Mobile`; Tarkh `v1.2.0` matches them automatically.

### Step 4 — Auto-Calibrate (One-Time)
1. In **Models → Engine Calibration**, tap **Auto-Calibrate**.
2. Tarkh measures your phone's real CPU core topology, LPDDR bandwidth, and Vulkan GPU availability, then configures the optimal performance-core thread count and KV format.

---

## 3. Core Features & How to Use Them

### Chat Workspace & Thinking Control
- **Obsidian Dark / Apple Frost Light**: Toggle instantly via the **Sun/Moon** button in the top bar.
- **Collapsible Reasoning Blocks**: When using thinking-capable models (`Qwen4-35B-A3B`, `MiniCPM5-15B-A2.5B`), reasoning traces stream inside a clean collapsible `<think>` card so the final answer stays readable.
- **Code Cards & Exact Code Tokenization (`v1.2.0`)**: Tarkh's BPE pre-tokenizer matches upstream `llama.cpp` profiles (`qwen4`, `minicpm5`, `inkling2`) for exact C++, Python, TypeScript, and shell syntax tokenization (`size_t`, `std::vector<int>&`, indentation).

### RAM Reservation Slider (`--ram-reserve-mib`)
Background activity on Android can evict memory-mapped (`mmap`) pages. The upstream Galaxy S24 Ultra baseline reported page-fault stalls with decode falling from `25 tok/s` to `3 tok/s`.
- **Auto (Recommended)**: Automatically computes a zero-ZRAM-swap budget (`68% × TotalRAM − 1,600 MiB`, e.g. `~5.4–5.9 GiB` on a 12 GB S24 Ultra, `~2.2 GiB` on a 6 GB S20 FE) and pins dense core + hottest experts into protected `RssAnon` memory.
- **Manual Slider (`OFF` / `2–8 GiB`)**:
  - Set **`OFF`** for OS-managed `mmap` (upstream cold-boot reference `0.06–0.32 s`).
  - Set **`5–6 GiB`** on 12 GB phones to keep `MiniCPM5-160E` (`5.10 GiB`) or `Qwen4-256E` hot experts locked in RAM with zero background-app eviction.
  - A built-in safety cap (`72%` max on 12 GB, `48%` max on 6 GB) prevents Android's `lmkd` from killing the app or thrashing ZRAM.

### 1-Tap Vision (`mmproj`) Toggle & Pictogram (`v1.2.0`)
- When a compatible `mmproj-*.gguf` file is imported alongside a multimodal model (`Qwen4-35B-A3B`), a **Vision eye pictogram** appears in the composer toolbar.
- Tap the **Vision toggle** to enable/disable image encoding on demand — keeping Vision **OFF** during text-only coding saves `~600–900 MiB` RAM and runs directly on ultra-fast `quanta_core`!
- When **ON**, attach photos or screenshots from your gallery/camera to analyze diagrams, documents, or UI screenshots 100% offline.

### Multilingual Output Codec (`--codec`)
For `Qwen4-35B-A3B` (`248,320`-token vocabulary), **Settings → Output Language Codec** lets you slice unused cold scripts out of `lm_head` RAM with **100% bit-exact output** on your selected scripts:
- `full` (default, all languages)
- `latin` (English, French, Spanish, German, Italian, Portuguese + code — saves `~65 MiB` immediately, 48/48 bit-exact verified)
- `cyrillic`, `chinese`, `japanese`, `korean`, `arabic`, `indic`, `code`, or comma combinations (`latin,cyrillic`).

### Offline Document Workspace & Export
- **Attach Local Files**: Tap `+` in the composer to attach **PDF, `.docx`, `.pptx`, CSV, Markdown, or Source Code** files — parsed completely on-device.
- **Export Anywhere**: Long-press or tap the export menu on any response to export to **A4 PDF, 16:9 PPTX presentation, Markdown (`.md`), or raw Source Code** completely offline.

### Opt-In Zero-Key Web Search
- Toggle **Web** in the composer when you need fresh facts. Tarkh fetches results directly without any API key and renders collapsible cited source cards (`[1]`, `[2]`, …). Keep it **OFF** for 100% airplane-mode privacy.

### 1-Tap USB-C Compute Server
- Open **Models → USB Server** to expose your phone's local OpenAI-compatible endpoint (`http://127.0.0.1:8080/v1`) strictly over USB-C (`adb forward`) to power **VS Code + OpenCode**, **Claude Code**, **Continue.dev**, or **Aider** on your laptop. See [docs/USB-COMPUTE-SERVER.md](USB-COMPUTE-SERVER.md).

---

## 4. Troubleshooting & Pro Tips

- **Sudden slowdown mid-conversation (`majflt > 0`)**: Swipe away heavy background apps (games/browsers) or move the **RAM Reservation Slider** up by `+1 GiB` (up to `5–6 GiB` on 12 GB phones).
- **App killed while loading a `7+ GiB` model on a 12 GB phone**: Stock Android + OneUI + GPU reserve `~4.5–5.0 GiB` out of `11.1 GiB` physical RAM, leaving a hard `~5.8–6.2 GiB` sustained ceiling. Use `Inkling v3` (`3.2 GiB`), `Qwen4-96E` (`4.7 GiB` active), or `MiniCPM5-160E` (`5.1 GiB`) on 12 GB phones; reserve `Prism-Max-K6` (`7.26 GiB`) for 16 GB+ devices or Raspberry Pi 5 (16 GB).
- **Thermal throttling**. In the upstream reference, back-to-back runs warmed the SoC from `32°C` to `38°C` and reduced peak decode speed by about `10–15%`.
- **Qwen4 cold boot**. The upstream `0.06 s` result used pre-packed `Q4_0` dense tensors. To prepare the model, use `./quanta_core --repack-q4-inplace <model.gguf>`. `--unpack-q4-inplace` reverses the 32-byte footer change.

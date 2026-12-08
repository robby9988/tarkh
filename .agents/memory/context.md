# Tarkh 项目上下文

## 仓库和同步基线

| 引用 | 用途 |
| --- | --- |
| `origin` → `robby9988/tarkh` | 维护仓。功能分支、PR 和 `main` 更新都写到这里。 |
| `upstream` → `RubenTorney/tarkh` | 发布来源，仅读取。当前维护基线为上游 `v1.2.0`，叠加本仓七个 PR。 |
| `main` | 本地仍跟踪 `upstream/main`，`branch.main.pushRemote=origin`。同步维护仓时始终显式使用 `origin/main`。 |
| `backup/v1.1.0-pre-sync` | v1.2.0 同步之前的本地回滚标签，指向 `2648535`。 |
| `track/upstream-v1.3-rd` | 本地跟踪 `upstream/exp/v1.3-rd`，用于比较实现和评估下一次同步。初始化时为 `d52d5b5`。 |

## 已合入的七个模块

| 本仓 PR | 模块 | 接线状态 |
| --- | --- | --- |
| #1 `e417fb9` | `scripts/` 的 SM8750 带宽模型、ADB A/B/A 和 MoE 阈值扫描，配套 16 GB 路线图 | 独立评估入口。设备指标须用匹配的二进制、GGUF 和真机复测。 |
| #2 `cb1658f` | `qairt_npu/` 的 DFlash2 ONNX 导出、QAIRT HTP v79 配置和后端接口 | 独立移植工具链，QNN 运行时尚待接线和设备验证。 |
| #3 `692b014` | `adreno_vk.hpp` 的 AHB/Vulkan 流式缓冲池、异步 fence ring、共享内存 shader 和探针 | `gemm_packed_q4_stream_submit()`/`gemm_packed_q4_stream()` 已合入。Qwen4 prefill 仍需接入流式调度。 |
| #4 `edf6d4b` | ARM64 CPU 内核、DFlash2 调优、Qwen4 前缀 slot 和 CLI | 基线已接入。`--slot-save-path` 支持 CLI 文件和 HTTP slot 目录，当前持久化格式为 `Q4SLOT02`。 |
| #5 `818b61c` | `phase_sampler.hpp` 的相位采样、动态草稿深度、MoE 控制和循环打断 | 独立单测已合入。CLI/HTTP 待显式接线，默认关闭。见 [接线指南](../../quanta_core/PHASE_SAMPLER_WIREUP.md)。 |
| #6 `d154693` | DeltaNet L2 融合核、NVFP4 KV 和独立 QSA 索引器 | 独立单测已合入。优先接线 DeltaNet L2 与 NVFP4。QSA 与上游 Native QSA 对跑后只接一套。见 [接线指南](../../quanta_core/ONCHIP_KERNELS_WIREUP.md)。 |
| #7 `4ea13c1` | `tools/expert_repack/` 的专家预取、SmallTide、16 GB 账本及 `evals/reasoning_suite/` | 独立工具、仿真和评估入口。预取引擎尚待接入 Qwen4 主路径。 |

## 硬件目标

- 一加 Ace 5 Pro 是 16 GB SM8750（Snapdragon 8 Elite / Adreno 830）研发目标。`128E-Turbo` 常驻、热 PLE 和专家预取按 16 GB 容量评估，QAIRT v79 也面向这一档。
- 12 GB Galaxy S24 Ultra 仍是兼容基线。保留 `96E-Turbo`、冷专家按需分页及原有默认参数。16 GB 专用配置先按设备显式启用，并分别测量峰值内存、交换量、主缺页和长上下文性能。参考 [优化路线图](../../docs/OPTIMIZATION-ROADMAP.md)。

## 构建与测试入口

从仓库根目录执行。

```bash
g++ -std=c++20 -O3 -Wall -Wextra -Iquanta_core quanta_core/test_kernels.cpp -o /tmp/test_kernels -lpthread -ldl && /tmp/test_kernels
g++ -std=c++20 -O2 -Wall -Wextra -Iquanta_core quanta_core/main.cpp -o /tmp/quanta_core -lpthread -ldl
g++ -std=c++20 -O2 -Wall -Wextra -Iquanta_core -c quanta_core/quanta_c_api.cpp -o /tmp/quanta_c_api.o
g++ -std=c++20 -O3 -Wall -Wextra -Iquanta_core quanta_core/test_phase_sampler.cpp -o /tmp/test_phase_sampler && /tmp/test_phase_sampler
g++ -std=c++20 -O3 -Wall -Wextra -Iquanta_core quanta_core/test_onchip_kernels.cpp -o /tmp/test_onchip_kernels && /tmp/test_onchip_kernels
g++ -std=c++20 -O3 -Wall -Wextra -Itools/expert_repack tools/expert_repack/test_proactive_expert_engine.cpp -o /tmp/test_proactive -lpthread && /tmp/test_proactive
npm test
python3 evals/reasoning_suite/eval_reasoning_loops.py --dry-run
```

- Android 双 ISA ARM64 引擎用 `./bin/build-quanta-core.sh`，脚本默认查找 NDK `28.2.13676358`。Flutter 验证用 `cd quanta_app && flutter analyze && flutter test && flutter build apk --release --target-platform android-arm64`。
- Apple 原生引擎、CLI 和 XCFramework 用 `./bin/build-ios-experimental.sh`。Flutter iOS、macOS 和模拟器的构建步骤在 [Apple CI](../../.github/workflows/apple-build.yml)。
- Ace 5 Pro 真机门禁由 `python3 scripts/adb_ab_benchmark.py preflight`、`ab` 和 `quality` 子命令承担。模型、引擎、drafter 和设备参数见 `--help` 及 [优化路线图](../../docs/OPTIMIZATION-ROADMAP.md)。HTP 验证见 [QAIRT 文档](../../qairt_npu/README.md)。

## 日常追更

1. 确认工作树干净、`origin` 的推送地址正确，并保存同步前的可恢复引用。读取上游用 `git fetch upstream --prune --tags`，需要更新实验跟踪分支时显式快进到 `upstream/exp/v1.3-rd`。
2. 在本地 `main` 上用 `git fetch origin --prune && git merge --ff-only origin/main` 同步维护仓。从这个提交开同步分支，列出 release 与当前基线的差异。先核对 QSA、采样参数、Vulkan 内存预算和前缀状态的重叠，再决定逐项集成方式。
3. 运行宿主机回归并查看 Apple CI。涉及 Vulkan、NPU、生成质量或设备内存时，另跑两档硬件的相关用例。为独立模块接线时验证默认路径、现有前缀文件和多轮 HTTP。
4. 只向 `origin` 推送同步分支并通过维护仓 PR 合并。按第 2 步快进本地 `main`，清理已合并的功能分支，并更新本页的模块状态与 [维护经验](lessons.md)。

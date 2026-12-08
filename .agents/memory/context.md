# Tarkh 项目上下文

## 个人独立维护

| 引用 | 用途 |
| --- | --- |
| `origin` → `robby9988/tarkh` | 个人维护仓。分支、PR、里程碑标签与 Issues 都在这里管理。 |
| `main` → `origin/main` | 稳定分支。`dev` 通过核心 CI 后，用快进同步稳定里程碑。 |
| `dev` → `origin/dev` | 日常集成主线。从 `dev` 开 `feat/*` 等短生命周期专题分支，经 PR 合回 `dev`。 |
| `upstream` → `RubenTorney/tarkh` | 只读参考。推送地址设为 `DISABLED`。独立维护以其 `v1.2.0` 与本仓 PR #1–#7 为基线。 |
| `track/upstream-v1.3-rd` → `upstream/exp/v1.3-rd` | 本地只读参考分支，用于比较实现。初始参考提交 `d52d5b5`。 |
| `backup/v1.1.0-pre-sync` | v1.2.0 同步前的本地回滚标签，指向 `2648535`。 |

## 已合入的模块

| 本仓 PR | 模块 | 状态 |
| --- | --- | --- |
| #1 `e417fb9` | SM8750 带宽模型、ADB A/B/A 与 MoE 阈值扫描 | 独立评估入口。设备指标待真机复测。 |
| #2 `cb1658f` | DFlash2 ONNX 导出、QAIRT HTP v79 配置与后端接口 | 独立工具链，QNN 运行时接线和设备验证待排期。 |
| #3 `692b014`、#12 | Adreno AHB/Vulkan 流式缓冲池、异步 fence ring 与能力探针 | Qwen4 Q4_0 prefill 使用 `--vk-stream-prefill` 开启流式池，`--vk-pool-mb MiB` 设置内存上限（默认 256 MiB）。Android 探针由 Core CI 编译验证。 |
| #4 `edf6d4b` | ARM64 CPU、DFlash2、Qwen4 前缀 slot、PLE、THP、FP16 router | 已接入运行时。THP 和 FP16 router 按需开启。`--slot-save-path` 支持 CLI 文件与 HTTP slot 目录，格式为 `Q4SLOT02`。 |
| #5 `818b61c`、#9 | 相位采样、动态草稿深度、MoE 控制与循环打断 | `--phase-sampler` 接入 Qwen4 CLI 解码和非贪心 HTTP chat，`--think-budget N` 设置思考预算。见[接线指南](../../quanta_core/PHASE_SAMPLER_WIREUP.md)。 |
| #6 `d154693`、#11 | DeltaNet L2 融合核、NVFP4 KV 与独立 QSA 索引器 | `--kv-nvfp4` 优先于 `--kv-k8v4`。`--deltanet-fused-l2` 在 ARM64 FP16 且 `dk <= 128` 时启用融合核，`--no-deltanet-fused-l2` 选择原有路径。兼容 K8V4 `Q4SLOT01/02`。`qsa_indexer.hpp` 保持独立，与上游 Native QSA 对跑后择一接入，避免重复。见[接线指南](../../quanta_core/ONCHIP_KERNELS_WIREUP.md)。 |
| #7 `4ea13c1`、#13 | 256E 专家预取、SmallTide 与 reasoning suite | `--dump-expert-trace CSV` 记录 Qwen4 专家路由，`--proactive-moe-slab PATH` 启用冷专家加载。`--proactive-moe-cache-mb`、`--proactive-moe-cpu` 和 `--proactive-moe-skip-thresh` 用于调优。 |

四项 Qwen4 运行时接线均按需启用，默认关闭。Host 回归覆盖默认贪心解码、旧 slot 恢复及相关内核与缓存路径。

## CI 与设备验收

- [Core CI](../../.github/workflows/ci-core.yml) 是主要合并门禁，覆盖四套 Host C++20 单测、CLI/C API 编译、Node、Python、Linux ARM64、Android NDK 双 ISA 引擎和 Vulkan/AHB 探针。复现命令见 [README](../../README.md)。
- [Apple CI](../../.github/workflows/apple-build.yml) 在 `main` 跑原生引擎与 XCFramework。Flutter iOS/macOS 与模拟器打包可手动触发。
- 16 GB 主力档是一加 Ace 5 Pro（SM8750 / Adreno 830），以 `128E-Turbo` 验证常驻内存、热 PLE 和专家预取。12 GB Galaxy S24 Ultra 兼容档以 `96E-Turbo` 验证冷专家按需分页和默认参数。
- Ace 5 Pro 与 Galaxy S24 Ultra 的性能（吞吐、TTFT、内存、热衰减）、功耗和生成质量均待真机复测。用 [README](../../README.md) 的 ADB A/B/A、reasoning suite 命令记录设备结果，覆盖长上下文与 slot 恢复、Vulkan 内存预算和冷专家 I/O。理论账本及设备目标见[优化路线图](../../docs/OPTIMIZATION-ROADMAP.md)。

## 日常工作

1. 用 `git fetch origin --prune` 同步引用，确保本地 `dev` 快进至 `origin/dev`，从 `dev` 开专题分支。需要比较上游时，读取 `upstream` 与本地跟踪分支。
2. 把专题分支推到 `origin` 并发起指向 `dev` 的 PR。合入前核对 Core CI 两个 Job，涉及引擎接线时跑相应设备用例，记录模型、构建提交和运行参数。
3. 在里程碑将 `main` 快进至已验证的 `dev`，再推送至 `origin`。更新本页模块状态和 [维护经验](lessons.md)。

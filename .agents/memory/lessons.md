# Tarkh 维护经验

## PR #1 · 跟随实际日志和 GGUF 类型表

v1.2.0 的 Qwen4 日志存在普通和推测解码两种 run 行。`c7ae96e` 单独提取 `pp`/`tg` 主字段，再从余下文本搜索可选 `moe=…ms` 和 `k_avg=…`，修复旧正则提前匹配成功而漏抓字段的问题。`705293b` 则把 pp256 改为真正的 `--prefill-bench 256`。后续从实际引擎输出保留两种日志样本，同时检查 GGUF 字节账本中的块大小和 ID。`c7ae96e` 补齐了 `IQ2_XXS`、`IQ2_XS`、`IQ1_S`、`IQ1_M` 和 Tarkh 私有 `IQ1_XS`/`IQ1_XXS`。

## PR #2 · 按 ONNX I/O 类型分配

`987812c` 把 QAIRT 文档和 C++ 绑定对齐到导出的 `float32` I/O。内部量化配置与 host 缓冲区的元素类型分别核对。FP32 的 `k_ring`/`v_ring` 合计约 `20.16 MiB`，`core_plus_selector` 静态 slab 约 `20.35 MiB`（对齐前）。改图后从最终模型复核 dtype、shape、步长及缓冲区字节数。

## PR #3 · 同步 shader 源码和产物

引擎加载 `quanta_core/adreno_vk_spv.h` 里的嵌入 SPIR-V。只更新 `gemm_packed_q4_0.comp` 会让运行时继续加载旧内核。`8eed99b` 重新嵌入共享内存版 GEMM，维护时按头文件注明的 `glslangValidator -V --target-env vulkan1.1 -Os` 参数编译并同步产物。`aae19f5` 将 AHB 专用 `ext_ahb` 局限到 Android 条件编译，消除了启用 Vulkan 的 Linux 构建告警。跨平台分支用相应平台配置和 `-Wall -Wextra` 验证。

## PR #4 · 持久化已提交的前缀状态

`7b86089` 的 `Q4SLOT02` 先校验格式、模型签名、前缀 token 和长度，再安装 snapshot。磁盘恢复检查文件长度及结尾，DFlash2 按 drafter 签名和 KV 位置匹配，旧 `Q4SLOT01` 仍经过兼容校验。回归覆盖损坏或截断文件、非连续树路径、DFlash2 与 Suffix 状态，以及内存和磁盘往返。

上游 `c47b53cf` 已在基线内。后续修改 HTTP 复用、批量验证和采样时，保留 EAGLE-3 对前缀位置的同步检查，以及停止 token、树/线性提前结束分支对 EAGLE-3 和 DFlash2 KV 的提交更新。按同一组多轮请求验证冷前缀、复用前缀、恢复前缀及下一轮续写。

Apple CI 已覆盖这批 CPU 改动。`posix_fadvise` 调用用 `!defined(__APPLE__)` 守卫，`MADV_HUGEPAGE` 使用 `defined(__linux__) && defined(MADV_HUGEPAGE)`。改动 Linux/Android 页缓存和预取代码时，同时检查 Apple Clang 路径。

## PR #6 · 稀疏索引器择一接线

上游 `exp/v1.3-rd` 的 PR #5（`c716690e`）在 `qwen4exp.hpp` 内实现了 Qwen4 Native 40-Tensor QSA Indexer。本仓 PR #6 的 `qsa_indexer.hpp` 使用分块 K 摘要。同步 v1.3.0 时在同一模型、上下文和质量门禁下对比 Native QSA 与独立索引器，选定一套。先验证 DeltaNet L2 和 NVFP4 的独立收益，再决定是否启用稀疏路径。

## Vulkan · 合并时使用同一份显存预算

上游 `--vk-lock` 会为常驻的模型或专家 slab 分配 Vulkan 内存，本仓 PR #3 的 `--vk-pool-mb` 约束流式缓冲池。Adreno 与 CPU 共享物理内存。两条路径接在一起时，需要把常驻 slabs、在途流式槽、工作缓冲区和扩容期间新旧缓冲区并存的峰值计入同一份堆及设备 RAM 预算。同一个 AHB/Vulkan 共享分配按实际底层分配计一次，并用 Vulkan 内存需求的大小核算。以 12 GB 兼容档为先；在 16 GB 档实测余量后再放宽设备配置。

## 性能文档 · 标明来源和复测状态

上游 `v1.2.0` 的 Galaxy S24 Ultra 历史基线、`bench_ceiling_qwen4.py` 的理论模型和独立分支的真机结果都要署明来源。严禁将上游历史数字写成独立分支优化后的实测。合入优化或适配后，将吞吐、TTFT、内存、热衰减标为 **Pending Re-benchmark / 待真机复测**，附可执行命令。跑完后随结果记录构建提交、设备、模型、选项和温控条件。

## CI · Android/Linux 核心门禁放在 Ubuntu

Android/Linux 项目以 `ubuntu-latest` 为主要 CI，覆盖 Host C++20、Node、Python 和 ARM64 交叉编译，并用 Android NDK 真正构建、核验和上传两份 Dual-ISA 引擎，同时编译 Vulkan/AHB 探针。Apple 原生构建在 `main` 验证，Flutter iOS/macOS 打包按需手动触发，避免免费 macOS runner 排队取消干扰日常核心门禁。

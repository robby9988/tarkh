# OnePlus Ace 5 Pro (16 GB · SM8750-AB) — Qwen4-35B-A3B 二阶段深度压榨路线图

> **定位与硬件锚点**：本文面向 **一加 Ace 5 Pro（16 GB RAM, Snapdragon 8 Elite SM8750-AB, LPDDR5X/5T-9600 理论带宽 `76.8 GB/s` / SoC 总线 `84.8 GB/s`, Oryon v2 双丛集 2×Prime 12 MB L2 + 6×Perf 12 MB L2 + 8 MB SLC 无 L3, 9925 mm² VC + 旁路供电, ColorOS 15）**，将主力目标模型从 12 GB 兼容档 `96E-Turbo`（`4.74 GiB`）升级至 **`128E-Turbo`（`5.80 GiB`）全专家常驻**，同时严格保持 12 GB 机型的冷专家按需分页兼容能力。

---

## 0. 理论上限账本与 16 GB 内存预算

依据 `inference-optimisation` 理论上限建模规范（由 [`scripts/bench_ceiling_qwen4.py`](../scripts/bench_ceiling_qwen4.py) 自动生成），`Qwen4-35B-A3B` 的 `B=1` 解码完全受限于内存带宽，单 Token 流量构成如下：

| 组件 (`128E-Turbo`, `ctx=512`, `Hot-64K`) | 单 Token 流量 (MB) | 占比 | 瓶颈特征 |
|---|---:|---:|---|
| **DeltaNet 线性注意力 (30L, `Q4_0`)** | **585.91** *(纯 4-bit 载荷 ~496 MB)* | **39.7%** | **头号带宽大头**，占全部流量近四成 |
| 激活 MoE 专家 (40L, `K=8/128`, `Q2_0`) | 283.12 | 19.2% | 随 `spec-k` 按独立并集 $E[U]=E(1-(1-K/E)^{k+1})$ 膨胀 |
| Hyper-Connections (40L×2 + Head, `Q4_0`) | 195.20 | 13.2% | 细粒度小矩阵，易受线程屏障尾延迟影响 |
| Full GQA 注意力 (10L, `Q4_0`) | 153.37 | 10.4% | 仅 10 层，长上下文 KV 占比极低 |
| Hot-64K LM Head (`Q4_0`) | 75.82 | 5.1% | 已通过 Hot-64K 裁剪 `-200 MiB` 冷尾 |
| Shared Expert (40L, `Q4_0`) | 71.11 | 4.8% | 与 DeltaNet/GQA 同属稠密必读权重 |
| FP16 DeltaNet 状态读写 (30L, R+W) | 62.91 | 4.3% | 30 MiB 读 + 30 MiB 写，亟需原地融合 |
| Router 路由门控 (40L, `128E`, `F32`) | 41.94 | 2.8% | `128E` 比 `96E` 多 `10.5 MB` |
| Full GQA KV (`K8V4`, `ctx=512`) | 4.16 | 0.3% | `8.12 KiB/tok` |
| **合计 (`B=1` Plain Decode)** | **1473.54** | **100.0%** | **6t(`56 GB/s`) 上限 `38.0 tok/s` · 满频(`76.8 GB/s`) 上限 `52.1 tok/s`** |

**16 GB 内存常驻预算（ColorOS 15 关闭内存拓展后可用 ~10.2–11.0 GiB）**：
- `128E-Turbo` 活跃权重（`Q4PACK4R` 只读 `mmap`）：`5.80 GiB`
- `qwen4-dflash2-q4.pack` 并行草稿模型：`0.21 GiB`
- `quanta_core` 进程匿名堆 + FP16 状态 + K8V4 KV（32K ctx）：`~0.45 GiB`
- **新增 16 GB 专属空间**：`0.50 GiB` 热 PLE 统计缓存（`--ple-cache-mib 512`）+ `0.60–1.10 GiB` 热专家 `Q4/Q3` 混合精度升级，总计 `~7.6–8.1 GiB`，仍保留 **`2.5–3.4 GiB` 安全余量**（`VmSwap = 0`, `majflt = 0`）。

---

## 1. SM8750 无 L3 双丛集功能分工（6×Perf 算力面 + 2×Prime 控制/预取面）

### 1.1 现状问题与硬件根因
Snapdragon 8 Elite（SM8750-AB）取消了共享 L3 缓存，采用 **2×Prime（`cpu6–7`, 4.32 GHz, 共享 12 MB L2）+ 6×Perf（`cpu0–5`, 3.53 GHz, 共享 12 MB L2）+ 8 MB 系统级缓存（SLC）**。
- 实测发现 `quanta_core/pool.hpp` 的 `detect_fast_cpus(6)` 按最高主频降序排序，在 SM8750 上 `3.53×5 > 4.32×4`，导致默认 `-t 6` 绑定了 **`2×Prime + 4×Perf`**，跨越了无 L3 丛集边界：每次 `parallel_steal` 归约和激活向量同步都要绕行 SLC，引发显著的尾延迟抖动（`IQR%` 上升）与 L2 缓存行乒乓。
- 另一方面，若仅用 `taskset 0x3f` 锁死 6×Perf，2 颗 4.32 GHz Prime 核完全闲置，浪费了极强的单线程控制与 I/O 调度算力。

### 1.2 二阶段双丛集异构分工设计
| 丛集 | 绑定核心 | 共享缓存 | 职责定位 | 收益 |
|---|---|---|---|---|
| **计算面（Compute Plane）** | `cpu0–5`（6×Perf） | 独占 12 MB L2 | 专跑 `Q4PACK4R` / `Q2_0` / `i8mm SMMLA` 矩阵乘与 DeltaNet 状态更新 | 消除跨丛集 SLC 屏障抖动，激活向量 100% 留在同一 12 MB L2 |
| **控制与异步预取面（Control & Prefetch Plane）** | `cpu6–7`（2×Prime） | 独立 12 MB L2 | `cpu6`: 异步 Flash PLE `pread()` 预取 + TinyLFU 热缓存维护；`cpu7`: `SuffixDrafterV5` 哈希检索、DFlash2 采样调度与 HTTP/SSE 序列化 | 将 UFS 4.0 I/O 延迟与控制面开销完全隐藏在 GEMV 流水线之后 |

### 1.3 用户态无锁自旋屏障（Lock-Free Spin Barrier）
- 针对每层 40×(HC + Attn + MoE) 超过 200 次的细粒度线程同步，将当前 `std::mutex` / `condition_variable` 替换为 **ARM64 用户态无锁代际自旋屏障**（`std::atomic<uint32_t>` 结合 `sevl` / `wfe` / `yield` 混合自旋，仅在空闲超 `200 µs` 时退避至 `futex`），彻底消除 ColorOS 调度器介入与核间唤醒抖动。
- **验证门禁**：使用 `scripts/adb_ab_benchmark.py topology` 对比 `4t` / `6t (0x3f)` / `8t (0xff)`，再以 `ab` 子命令验证新屏障在 `A/B/A` 对照下 `IQR%` 下降与中位 `tg` 净提升。

---

## 2. DeltaNet 头号带宽大头攻关（单遍原地融合 + 非对称分层压缩）

DeltaNet（30 层）占 `B=1` 解码总内存流量的 **`~39.7%`**（`585.9 MB` 含 Q4_0 块缩放元数据 / `~496 MB` 纯 4-bit 载荷），叠加 `62.9 MB` FP16 状态读写后高达 **`44.0%`**，是突破 40+ tok/s 瓶颈的第一优先级杠杆。

### 2.1 单遍状态原地融合（Single-Pass In-Place State Fusion）
- **现状**：`run_deltanet_step` 当前分步执行 `wqkv_z` 投影 -> `conv1d + SiLU` 写回缓冲 -> `L2-norm` -> 按 head 读/改/写 FP16 状态 `S[32][128][128]`（单 head 仅 `32 KiB`，恰好装入单核 L1D/L2）-> 输出门控 `z` 相乘 -> `ssm_out`。
- **优化**：
  1. 按 `hv ∈ [0..31]` 将 `conv1d + SiLU + L2-norm + FP16 S_hv rank-1 update + RMSNorm + SiLU(z) gate` 融合为单个 L1D 驻留内核，确保每个 `32 KiB` 的 `S_hv` 矩阵在寄存器/L1D 中**仅加载一次、写回一次**，消除中间 `qkvz_buf_` 与 `ssm_y_all_` 的重复 DRAM/L2 往返。
  2. 在 `B = spec-k + 1` 验证阶段，保持线程局部 `S_tmp`（`32 KiB`）驻留 L1D，逐 token 推进并直接写入已确认的 `n_acc` 终态，避免 `commit_spec_verify` 二次遍历 DRAM 状态矩阵。

### 2.2 非对称分层压缩评估（Asymmetric Layer-Wise Compression）
- 历史实验已证明将全部稠密层暴力压至 `Q2_0` 会导致 PPL 崩塌（`184.9 PPL`），但 DeltaNet 内部各张量对量化敏感度高度不对称：
  - **高敏感（严格保留 `Q4_0`）**：首尾层（Layer 0–3, 36–39）、`Q/K/V` 状态更新支路、`ssm_beta_alpha`。
  - **中低敏感（候选降精度）**：中间层（Layer 8–28）的门控支路 `Z` 与部分 `ssm_out` 投影可评估 `Q3_K`（`3.44 bpw`，`-23.6%` 字节）或混合 `Q4_0/Q3_K` 方案，预计可削减 **`75–110 MB/tok`**（等效 `B=1` 理论上限再抬升 **`+5.5% ~ +8.0%`**）。
- **准入门禁**：任何 DeltaNet 压缩候选必须同时通过 `scripts/adb_ab_benchmark.py quality` 的 **英文 / 中文 / 代码三域 DFlash2 接受率门禁**（跌幅 ≤ `1.5%`）与盲测 PPL 增幅 ≤ `+0.15`。

---

## 3. 自信度自适应 `spec-k=2..7` 与 512 MiB 热 PLE 统计常驻

### 3.1 自信度自适应 `spec-k ∈ [2..7]`（应对 `128E` 并集膨胀）
根据 `scripts/bench_ceiling_qwen4.py` 的独立专家去重期望模型：
$$E[U(B)] = E \cdot \left(1 - \left(1 - \frac{K}{E}\right)^{k+1}\right)$$
- 当 `spec-k = 7`（`B = 8`）时，`96E` 期望加载 `47.88` 个唯一专家，而 **`128E` 升至 `51.17` 个**（碰撞率更低，验证步 MoE 流量达 `1.81 GB`）。若当前生成处于高熵/中文自由创作段（单步接受率 $\alpha < 0.65$），盲目打满 `spec-k=7` 会导致单步验证时间飙升且浪费大量无效专家读取。
- **自适应策略**：
  1. 在 `Qwen4Dflash2Drafter::draft()` 中结合 **单步 Top-1 置信度边际（`p1 - p2`）** 与 **滑动窗口 EWMA 接受长度**：
     - 高置信区（代码补全、结构化 JSON、高频中文固定搭配，$\alpha_{\text{ewma}} \ge 0.85$）：自动放开至 **`spec-k = 6..7`**，冲击 `55–65+ tok/s` 峰值；
     - 中置信区（常规对话，$\alpha_{\text{ewma}} \in [0.68, 0.85)$）：锁定甜点 **`spec-k = 3..4`**；
     - 低置信区（强随机/长尾专有名词，$\alpha_{\text{ewma}} < 0.68$）：收缩至 **`spec-k = 2`** 或单步回退，止损 MoE 并集带宽浪费。
  2. 同步配合 `scripts/sweep_moe_thresh.py` 标定的动态 `--moe-thresh` 帕累托甜点（如 `thresh=0.02, k_min=5..6`），进一步降低验证步实际唯一专家数。

### 3.2 512 MiB 热 PLE 统计常驻（16 GB 专属红利）
- `Qwen4-35B-A3B` 的 `5.36 GiB` Flash PLE 表在 12 GB 机型上被迫以 `--ple-cache-mib 0` 纯 `pread()` 按需读取。
- 在 16 GB Ace 5 Pro 上，将 `--ple-cache-mib` 提升至 **`512` MiB** 并引入 **频率加权（TinyLFU / 离线词频预热）热行常驻**：
  - 覆盖前 `~10%` 最高频英文、中文双字/三字 n-gram 与代码语法 token 行；
  - 由 `cpu6`（Prime 控制核）异步预取未命中行，将热路径 `pread()` 系统调用与 UFS 4.0 随机读抖动降至接近零，同时保留冷行 `POSIX_FADV_DONTNEED` 回收策略防 Page Cache 膨胀。

---

## 4. 三端统一 `DMA-BUF` + `AHardwareBuffer` 零拷贝底座与 Android ADPF 防降频

### 4.1 CPU / GPU / NPU 三端统一零拷贝内存底座
- **现状痛点**：异构卸载（如 Adreno Vulkan Prefill 或 Hexagon NPU 算子）若经由用户态 `malloc` 缓冲拷贝，每层激活与权重搬运会产生额外的 LPDDR5X 双倍带宽消耗。
- **统一底座方案**：
  - 通过 Android NDK `AHardwareBuffer_allocate` 分配共享张量缓冲（标志位 `AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN | CPU_WRITE_OFTEN | GPU_DATA_BUFFER`）；
  - **CPU（Oryon v2）**：直接 `AHardwareBuffer_lock` 获取虚拟地址零拷贝读写；
  - **GPU（Adreno 830 Vulkan）**：通过 `VK_ANDROID_external_memory_android_hardware_buffer` 直接导入为 `VkBuffer`；
  - **NPU（Hexagon v79 FastRPC）**：通过 `AHardwareBuffer_getNativeHandle` 提取底层 `DMA-BUF` 文件描述符，交由 `rpcmem` / `fastrpc_mmap` 零拷贝映射进 DSP 地址空间。

### 4.2 `quanta_app` 接入 Android ADPF（防 ColorOS 15 暗压频）
- **实测隐患**：ColorOS 15 对非白名单 CLI/后台进程常触发隐性 DDR/LLCC 总线压频与 CPU 升频迟滞（这也是 `scripts/adb_ab_benchmark.py preflight` 重点告警的核心指标）。
- **ADPF 接入路线（`quanta_app` 客户端 + `quanta_core` JNI 桥接）**：
  1. 在推理会话启动时通过 **`APerformanceHintManager_createSession`** 注册 6×Perf 计算线程 TID 列表，按每 Token 目标耗时（如 `targetDurationNanos = 25_000_000` 对应 `40 tok/s`）逐 Token 上报 `APerformanceHint_reportActualWorkDuration`；
  2. 向系统明确声明持续重负载工作集，触发 ColorOS/Qualcomm 调度器主动抬升 **LLCC/DDR devfreq 频点** 并禁用小核迁移；
  3. 同步监听 **`AThermalManager_registerThermalStatusListener`**：在触发 `THERMAL_STATUS_MODERATE` 前主动平滑收缩 `spec-k` 或线程上限，配合 Ace 5 Pro **9925 mm² VC + 旁路供电** 实现 10 轮以上零热衰减（`decay < 3%`）。

---

## 5. Hexagon v79 `FASTRPC_MAP_FD_DELAYED` 动态滑窗 + EStream 预取 + 16 GB 热专家混合精度

### 5.1 Hexagon v79 `FASTRPC_MAP_FD_DELAYED` 动态滑窗（主模型 Prefill 上 NPU）
- **瓶颈**：Oryon v2 CPU Prefill 受 `i8mm` 算力限制（`pp256` 实用上限 ~`100–120 tok/s`），而 SM8750 集成的 **Hexagon v79 HTP** 具备数十 TOPS INT8/W4A16 算力，但单次 FastRPC 映射受限于 32-bit/SMMU 地址空间上限，无法一次性全量映射 `5.80 GiB` 的 `128E` 权重。
- **动态滑窗方案**：
  - 将 40 层按 4–5 层切分为独立 QNN Context Binary 分片（每片 `< 700 MiB`），采用 **`FASTRPC_MAP_FD_DELAYED`** 延迟按需映射 + 双缓冲滑窗（执行第 `k` 组层时后台异步映射第 `k+1` 组并解绑第 `k-1` 组）；
  - 借助第 4 节 `DMA-BUF` 零拷贝底座，**Prefill 阶段上 Hexagon v79 NPU**（目标 `pp256/pp1024` 突破 **`250–400+ tok/s`**），Prefill 结束瞬间将 `30 MiB` FP16 DeltaNet 状态与 `K8V4` KV 零拷贝交还 **CPU Oryon 6×Perf** 执行极低延迟 `B=1`/DFlash2 解码。

### 5.2 EStream 跨阶段 MoE 预取（隐藏 `128E` 随机访问延迟）
- `128E-Turbo` 的 MoE 权重总计 `4.22 GiB`，单步仅随机访问 `8/128`（或验证步 `~25–51/128`），在无 L3 架构下极易触发 LPDDR5X 行缓冲未命中（Row-Buffer Miss）。
- **EStream 跨阶段预取**：
  - 在每一层内，Router 仅占 `1.05 MB/层`，可在 Attention/DeltaNet 残差归约完成前利用低秩预览或刚出炉的 `cur_` 提前触发 Top-K 路由计算；
  - 通过软件预取指令（`prfm pldl2strm` / `pldl1strm`）或 `cpu6` 辅助预取线程，在执行第 `i` 个激活专家 GEMV 时提前将第 `i+1` 个专家的 `Q2_0` 块流式拉入 12 MB L2 / 8 MB SLC，消除跨专家切换时的 DRAM 气泡。

### 5.3 16 GB 热专家 `Q4/Q3` 混合精度升级与 12 GB 兼容架构
- **16 GB 满血品质升级（`128E-Apex-16G`）**：
  - 基于英文、中文、代码三域校准语料统计每层 128 个专家的路由命中频次（典型 MoE 呈强幂律分布，Top-24~32 热专家承担 `> 55%` 激活次数）；
  - 将 Top-24~32 热专家从 `Q2_0`（`2.25 bpw`）升级至 **`Q3_K`（`3.44 bpw`）或 `Q4_0`（`4.50 bpw`）**，常驻体积从 `5.80 GiB` 仅增至 **`6.4–6.9 GiB`**，在 16 GB Ace 5 Pro 上仍保留 `> 2.5 GiB` 空闲内存，显著修复长尾中文知识与复杂代码推理的盲测 PPL 与 Top-1 准确率。
- **12 GB 机型无损兼容约束**：
  - 同一 GGUF/打包布局支持**冷热专家物理分区排序**（热专家连续前置、冷专家连续后置）；
  - 在 12 GB 设备（可用 RAM `~6.5 GiB`）上，运行时自动检测 `MemTotal <= 12 GiB`：保持热专家常驻内存，仅对冷专家尾部施加 `MADV_RANDOM` + 周期性 `POSIX_FADV_DONTNEED` 按需分页（或自动回退推荐 `96E-Turbo`），确保 12 GB 手机零 OOM / 零 Android LMK 强杀。

---

## 6. 分阶段验收里程碑与门禁清单

| 阶段 | 核心交付 | 验收门禁命令 | 达标判据 |
|---|---|---|---|
| **M0（已完成）** | 理论上限账本 + ADB A/B/A 门禁 + `--moe-thresh` 扫描 | `scripts/bench_ceiling_qwen4.py` / `scripts/adb_ab_benchmark.py` / `scripts/sweep_moe_thresh.py` | 跑前无 ZRAM/DDR 暗压频，A/B/A `drift <= 5%` |
| **M1（CPU/内存榨干）** | 6×Perf + 2×Prime 分工、无锁屏障、512M 热 PLE、自适应 `spec-k` | `adb_ab_benchmark.py ab --samples 6 --thermal-stress 10` | `128E` 达成 6t 理论上限 `>= 72%`，10 轮热衰减 `< 3%`，三域 `T=0` 100% 一致 |
| **M2（带宽与系统级）** | DeltaNet 单遍原地融合 + 非对称压缩评估 + `quanta_app` ADPF | `adb_ab_benchmark.py quality` + `ab` | `B=1` 带宽再降 `10–15%`，ColorOS 15 下 DDR/LLCC 稳定满频 |
| **M3（异构与满血品质）** | `DMA-BUF` 零拷贝 + Hexagon v79 滑窗 Prefill + EStream + `128E` 热专家 Q3/Q4 | 全量 A/B/A + 12 GB 兼容回归 | `pp256 >= 250 tok/s`，16 GB 盲测 PPL 明显改善，12 GB 零 OOM |

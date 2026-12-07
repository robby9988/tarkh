# Qwen4 DFlash2 — SM8750 Hexagon HTP v79 QNN 移植工具链与架构评估

本目录（`qairt_npu/`）面向 **一加 Ace 5 Pro（16 GB LPDDR5X，Snapdragon 8 Elite `SM8750`，Hexagon HTP `v79`，`6×HVX + 1×HMX`，`8 MB VTCM`，支持 HMX 原生 FP8 `activation.hf * weight.f8`）** 构建 DFlash2（DF2P v1）的零侵入 QAIRT/QNN 端到端移植工具链，所有配置严格锁定 **`target_soc_model=SM8750`、`soc_id=69`、`dsp_arch=v79`、`vtcm_mb=8`**（严禁沿用 `v75` / `SM8650`）。

---

## 1. `quanta_core/qwen4_dflash2.hpp`（DF2P v1）源码核对清单

| 结构模块 | 源码真实参数（`quanta_core/qwen4_dflash2.hpp`） | QNN 静态图对齐方式 |
|---|---|---|
| **层数与主干维度** | `L_ = 5` 层稠密 Qwen3 层，`H_ = 2048`，`NH_ = 16`，`NKV_ = 2`（GQA 8:1），`HD_ = 128`，`I_ = 6144`，`eps_ = 1e-6`，`rope_theta_ = 1e7` | 固定 `B = 8`（行 0 = `anchor_tok`，行 `1..7` = `mask_token_ 248077`），单轮输出 `kMaxDrafts = 7` |
| **主模型隐态注入** | `taps_` 由 DF2P 头 `cfg taps ...` 动态解析；`fc.weight` 为 `[2048, 10240]`（即 **`n_taps = 5`**）→ `hidden_norm [2048]` → 逐层 `k_proj/v_proj` + `k_norm` + NeoX RoPE | 独立静态图 `dflash2_context_update`（固定 chunk `C = 8`）输出 `k_new/v_new [5, 2, 8, 128]`，由 Host 写入共享环状槽位，图内无 `ScatterND` |
| **Dynamic 2-tap Grouped Conv** | 每层 2 组（`attention_conv` / `mlp_conv`）、共 4 次 `run_conv2`；`group_ = 16`，`G = 128`，`dyn_cols = 4 * G = 512`（`akp/mkp: [512, 2048]`），`base_a/base_m: [4, 2048]`；前置无残差，后置带残差加回 `h_buf_` | 用静态左零填充 `Concat([zeros(1,1,2048), x[:, :7, :]], dim=1)` + `Reshape [1, 8, 128, 16]` 广播乘加消除 `b > 0` 动态分支 |
| **2048 环状 KV Cache** | 逻辑滑窗 `window_ = 2048`，**物理环槽 `kRing = 2064`**，FP16 占用 `5×2×2×2064×128×2 B ≈ 10.5 MiB`；注意力由「滑窗历史环 + 当前块 `B=8` 双向自注意力」拼接而成 | 显式静态输入 `k_ring/v_ring [5, 2, 2064, 128]` + 拼接当前块 `2064 + 8 = 2072` + 纯浮点加法掩码 `attn_mask [1, 1, 8, 2072]`（`0.0 / -1e4`，彻底杜绝 `Cast(BOOL->FLOAT)` `err 3110`） |
| **Rank-256 Selector 与词表头** | `final_norm` 后跳过行 0 取 `fn_d [7, 2048]`；LM Head 共享主模型 `output.weight`（`vocab_ = 248320`）流式分块扫 Hot-32K + 特殊 token `[248040..248076)` 得 Top-16；`hidden_projection [256, 2048]` 产 `hsel [7, 256]`，CPU 查 mmap 码本（约 2.3 KB）做顺序游走重打分与早停 | 拆分两种边界：`core_only`（回传 `fn_draft [1, 7, 2048]`）与 `core_plus_selector`（在 HTP 内完成 `hidden_projection`，回传 `fn_draft` + `hsel [1, 7, 256]`） |

---

## 2. 目录结构与快速上手

```text
qairt_npu/
├── README.md                                  # 本说明 + 延迟预算表 + 双路线架构评估 + 验收门禁
├── plan.md                                    # AIPC 移植计划与检查清单（SM8750 / soc_id=69 / v79）
├── export/
│   ├── dflash2_model.py                       # DF2P v1 静态图 PyTorch 重建（零动态维、零禁用算子）
│   ├── export_onnx.py                         # 静态 ONNX 导出 + onnx.checker + ORT 精度/形状校验
│   └── htp_v79_op_checker.py                  # HTP v79 算子静态审计 + RoPE/RMSNorm/Mod ONNX Surgery 模板
├── configs/
│   ├── htp_v79_sm8750_w4a16.conf              # W4A16 常规均衡配置（soc_id=69, v79, 8 MB VTCM）
│   ├── htp_v79_sm8750_w4a16_ext.json          # W4A16 后端扩展包装
│   ├── htp_v79_sm8750_w4a8.conf               # W4A8 极限带宽配置（soc_id=69, v79, 8 MB VTCM）
│   ├── htp_v79_sm8750_w4a8_ext.json           # W4A8 后端扩展包装
│   ├── htp_v79_sm8750_fp8_w8a16.conf          # v79 原生 HMX FP8 / W8A16 高接受率配置
│   ├── htp_v79_sm8750_fp8_w8a16_ext.json      # FP8/W8A16 后端扩展包装
│   └── compile_htp_v79.sh                     # 宿主机 QAIRT 转换、量化与离线 .bin 生成脚本
└── include/
    └── dflash2_qnn_backend.hpp                # 零侵入 C++17 抽象接口与 DMA-BUF/AHB/RPCMEM 零拷贝结构
```

### 2.1 本地合成权重导出与静态图校验
```bash
# 导出 core_only、core_plus_selector、context_update 三张静态图并执行 onnx.checker + ORT 校验
python3 qairt_npu/export/export_onnx.py --mode all --out-dir /tmp/df2_onnx --opset 17

# 对导出的 ONNX 执行 HTP v79 算子兼容静态审计（要求 error_count=0, warn_count=0, dynamic_dims=[]）
python3 qairt_npu/export/htp_v79_op_checker.py /tmp/df2_onnx/dflash2_core_plus_selector_b8_ring2064.onnx
```

### 2.2 宿主机 QAIRT 量化与离线 Context Binary 编译（`SM8750` / `v79`）
```bash
source "${QAIRT_SDK_ROOT}/bin/envsetup.sh"
export QAIRT_TMP_DIR=/path/with/free_space   # 若 /tmp 为小容量 tmpfs，必设！

# 1. 常规均衡 W4A16
bash qairt_npu/configs/compile_htp_v79.sh w4a16

# 2. 极限带宽 W4A8（含 CLE）
bash qairt_npu/configs/compile_htp_v79.sh w4a8

# 3. 高接受率原生 FP8（配合 AIMET FP8 encodings）或 W8A16
FP8_OVERRIDES_JSON=/path/to/dflash2_fp8.encodings \
  bash qairt_npu/configs/compile_htp_v79.sh fp8_w8a16
```

---

## 3. DMA-BUF / `AHardwareBuffer` / Hexagon RPCMEM 零拷贝设计

`qairt_npu/include/dflash2_qnn_backend.hpp` 定义了 `Dflash2ZeroCopyBindings` 与 `IDflash2QnnBackend`：
- **一次注册、常驻共享**：在 `init()` 时将 10.6 MiB 持久共享区（含 `k_ring`/`v_ring` 共 10.56 MiB 与全部静态 I/O 张量）通过 `rpcmem_alloc` 或 `/dev/dma_heap/system` / `AHardwareBuffer` 分配，并一次性调用 `QnnMem_register()` 绑定为 `Qnn_MemHandle_t`，映射到 DSP SMMU。
- **每轮零 `memcpy`**：
  - `update_context()` 直接将新算出的 5 层 K/V 覆写进 `k_ring`/`v_ring` 的 `slot = pos % 2064`；
  - `draft_forward()` 仅在 CPU 侧原地更新 `block_embeds`（32 KB）、`rope_cos/sin`（2 KB）与 `attn_mask`（33 KB），共约 **67 KB 脏缓存行**，配合 `rpc_polling_time = 9999 us` 避免 DSP 睡眠唤醒抖动，直接触发 HTP 执行；
  - HTP 输出写回 `fn_draft`（28 KB）与 `hsel`（3.5 KB），CPU 直接原地读取进入共享 Hot-32K LM Head 与 2.3 KB 码本顺序游走。
- **三端零拷贝扩展性**：当主模型部分算子运行在 Adreno GPU（OpenCL/Vulkan）时，采用 `AHardwareBuffer` 作为统一底层句柄，可同时导入 Vulkan `VK_ANDROID_external_memory_android_hardware_buffer` 与 QNN `QnnMem_register`，消除 CPU 中转。

---

## 4. 端到端延迟预算表（CPU `10.8 ms` vs HTP v79 盈亏平衡点）

### 4.1 计算量与带宽基线（DF2P v1，5 层稠密，`B = 8`）
- **5 层精确参数量**：每层 **`49.28M`**（Q/K/V/O `9.44M` + SwiGLU MLP `37.75M` + 2×conv `akp/mkp` `2.10M`）；5 层合计 **`246.4M`**，加 `selector.hidden_projection`（`0.52M`）共 **`246.9M`** 参数（含 1D Norm 与 `base_kernel` 实计 `247.05M`）：
  - `W4` 权重量约 **`132.5 MiB`**（按 `Q4_0` `0.5625 B/param` 计，与 `qwen4-dflash2-q4.pack` 去除 71 MiB 码本与 10 MiB `fc` 后约 132 MiB 完全吻合）；
  - `FP8 / W8` 权重量约 **`235.5 MiB`**（`246.9 MB`）。
- **SM8750 内存带宽天花板**：LPDDR5X-4800 理论 `76.8 GB/s`，HTP 单端持续有效带宽实测通常在 **`42–55 GB/s`**（受 8 MB VTCM 激活驻留率与总线竞争影响）；由于 `B = 8` 算术强度较低（约 16 FLOP/weight，仍偏访存受限，但在 HMX 上远优于 `B = 1`），5 层主体延迟主要由**权重读取带宽 + 8 MB VTCM 切块效率**决定。

### 4.2 单轮草稿（`B = 8` → 最多 7 个草稿 token）延迟拆解对比

| 阶段 | CPU 现有基线（Oryon i8mm Q4_0） | HTP v79 `W4A8`（`core_plus_selector`） | HTP v79 `W4A16`（`core_plus_selector`） | HTP v79 `FP8 / W8A16`（`core_plus_selector`） | 说明 |
|---|---:|---:|---:|---:|---|
| 1. 隐态/嵌入/RoPE/掩码打包 | `0.25 ms` | `0.15 ms` | `0.15 ms` | `0.15 ms` | 零拷贝原地写入 67 KB（含 `anchor + 7×MASK` 与静态 `attn_mask`） |
| 2. FastRPC + DMA-BUF 往返同步 | `0.00 ms` | `0.45 ms` | `0.45 ms` | `0.45 ms` | 持久 `QnnMem_register` + `rpc_polling_time=9999us`；若无零拷贝会飙升至 `1.8–2.5 ms` |
| 3. 5 层稠密主体 + Selector 投影 | `8.95 ms` | **`2.70 ms`** | **`3.20 ms`** | **`4.70 ms`** | `W4` ~139 MB @ ~50 GB/s ≈ `2.7 ms`；`FP8/W8` ~247 MB @ ~52 GB/s ≈ `4.7 ms`（v79 HMX 原生 FP8 无反量化额外开销） |
| 4. CPU 共享 Hot-32K LM Head + 码本游走 | `1.60 ms` | `1.50 ms` | `1.50 ms` | `1.50 ms` | `core_plus_selector` 省去 CPU 侧 `p_sel_proj_`；`core_only` 约增加 `0.12 ms` |
| **端到端单轮草稿总耗时** | **`10.80 ms`** | **`4.80 ms`** | **`5.30 ms`** | **`6.80 ms`** | **验收红线：`< 7.0 ms`** |
| **相对 CPU 基线净加速** | `1.00×` | **`2.25×`（省 6.0 ms）** | **`2.04×`（省 5.5 ms）** | **`1.59×`（省 4.0 ms）** | — |

### 4.3 盈亏平衡点分析
1. **零拷贝是生死线**：若不做 `QnnMem_register` 持久共享环缓存，仅每轮拷贝 `10.56 MiB` KV Ring + 常规 FastRPC 唤醒（`~2.2 ms`）就会让 `FP8/W8A16` 总耗时突破 `8.5 ms`（**跌破 7.0 ms 验收线**），且 `W4A16` 净收益收缩近半。
2. **精度的真正成本是“期望接受长度（Expected AL）”**：
   - 假设主模型单次 `B=8` 验证耗时 `T_verify = 28 ms`，基线 `AL = 4.2` tokens/step：
     - CPU 基线有效吞吐：`(4.2 + 1) / (28 + 10.8) = 134.0 tok/s`；
     - 若 `W4A8` 虽快到 `4.8 ms`，但导致 `AL` 暴跌 15%（降至 `3.57`），则有效吞吐仅 `(3.57 + 1) / (28 + 4.8) = 139.3 tok/s`（仅 +4%，几乎白忙）；
     - 若 `W4A16` 或 v79 原生 `FP8` 将 `AL` 下降控制在 `< 3%`（`AL >= 4.08`）且耗时 `5.3–6.8 ms`，则有效吞吐跃升至 **`146–153 tok/s`（净提速 +9% ~ +14%）**，且大幅释放 Oryon 大核热功耗预算，降低长对话降频。
3. **`core_only` vs `core_plus_selector` 取舍**：
   - 二者回传带宽差距仅 `3.5 KB`（因 `fn_draft [7, 2048]` 仍需回 CPU 算共享 Hot-32K LM Head），但 `core_plus_selector` 能将 `selector.hidden_projection` 与 Layer 4 `final_norm` 融合在 HTP 8 MB VTCM 内一次完成，减少 CPU 一次激活量化与线程栅栏，**推荐默认采用 `core_plus_selector`**。

---

## 5. 双路线前沿架构深度评估（SM8750 / 一加 Ace 5 Pro 16 GB）

### 5.1 路线对比矩阵

| 评估维度 | 路线 1：DFlash2 跑 QNN 静态图（本 PR 工具链） | 路线 2：`ggml-hexagon` 模式（`dspqueue` + `FASTRPC_MAP_FD_DELAYED` + HVX/HMX 原生 `Q4_0/Q2_0` 2D 分块 + EStream MoE 专家预取）卸载主模型 Prefill |
|---|---|---|
| **目标瓶颈** | **Decode 阶段草稿延迟**（占推测解码步耗时 ~25–30%） | **Prefill 阶段 TTFT 与长上下文吞吐**（占首字延迟 90%+），以及大权重 MoE 访存气泡 |
| **关键硬件机制** | QAIRT 静态图离线编译（`v79`, `8 MB VTCM`）、HMX 原生 FP8、`QnnMem_register` DMA-BUF 零拷贝 | 绕过 QNN 静态图限制，用 `dspqueue` 异步队列 + **`FASTRPC_MAP_FD_DELAYED` 动态映射滑窗**突破 Hexagon DSP **4 GiB 虚拟地址空间上限**，在 HVX/HMX 上直跑 `Q4_0`/`Q2_0` 2D Tiled GEMM，并用 **EStream 跨阶段专家预取**将路由下一层所需的 MoE 专家权重在当前层计算期间异步预拉入 LLC/VTCM |
| **为什么 `FASTRPC_MAP_FD_DELAYED` 不可替代** | DFlash2 权重仅 ~133–236 MiB，远小于 4 GiB，常规 `QnnMem_register` 即可常驻 | Qwen4 主模型（尤其 MoE 量化权重常达 `4–10 GB`）超过 DSP 单次 32-bit VA 映射上限（4 GiB）；唯有 `FASTRPC_MAP_FD_DELAYED` 按层/按专家组建立滑窗按需映射，才可能把完整主模型 Prefill 卸载到 SM8750 HTP |
| **对 Qwen4 MoE + EStream 的协同效应** | 仅加速 5 层稠密草稿器，无法改善主模型长 Prompt Prefill | Prefill 阶段 token 批量大（`N = 128..4096`），算术强度高，极度契合 HTP v79 `6×HVX + 1×HMX` 峰值算力；结合 EStream 跨阶段 MoE 专家预取，可将稀疏专家权重按路由预测提前异步搬运，压低 Prefill 流水线气泡 **30%–50%** |
| **工程投入与风险** | **低–中（1–2 周）**：标准化 QAIRT 工具链、零侵入接口、回退 CPU 成本为零；主要风险在 W4 量化掉 AL | **高（6–10 周）**：需手写/移植 Hexagon C++ HVX/HMX `Q4_0`/`Q2_0` 2D 分块内核、维护 `dspqueue` 异步调度与 `FASTRPC_MAP_FD_DELAYED` 句柄生命周期、调试跨厂商 Android SELinux / unsigned skel 权限与热节流 |
| **预期收益（Ace 5 Pro）** | Decode 侧单轮草稿 `10.8 ms -> 4.8–6.8 ms`，整机 Decode 净提速 `+10% ~ +15%`，CPU 功耗显著下降 | 长上下文 Prefill（`1K–8K` tokens）有望从 CPU 侧提升 **`2.5× ~ 4.0×`**（TTFT 骤降），且完全复用现有 GGUF `Q4_0`/`Q2_0` 权重文件，**0 额外内存拷贝与转换** |

### 5.2 推荐演进顺序（ROI 优先）
1. **阶段 A（立即落地 — 路线 1，1–2 周）**：用本 PR 的 `qairt_npu/` 工具链在 Ace 5 Pro 上跑通 DFlash2 `core_plus_selector`（优先验证 `W4A16` 与 `FP8/W8A16`），以最低风险拿满 Decode 侧加速并验证 SM8750 `v79` DMA-BUF/RPCMEM 零拷贝基础设施。
2. **阶段 B（中期攻坚 — 路线 2 Prefill 原型，4–6 周）**：复用阶段 A 验证通过的 `libcdsprpc.so` / `hexagon-v79/unsigned` 环境，参考 `ggml-hexagon` 引入 `dspqueue` + `FASTRPC_MAP_FD_DELAYED` 滑窗管理，先只针对主模型 Prefill 的 Dense/Attention 投影落地 HVX/HMX `Q4_0` 2D 分块内核。
3. **阶段 C（终极形态 — EStream MoE 协同，+3–4 周）**：在路线 2 的 `dspqueue` 异步管线上叠加 **EStream 跨阶段 MoE 专家预取**（CPU 侧路由计算 + 异步 `FASTRPC_MAP_FD_DELAYED` 专家页预热 + HTP 侧当前层 HMX 计算三路重叠），实现 SM8750 上“**主模型 Prefill 走原生 HVX/HMX + Decode 草稿走 HTP v79 静态图 + 共享词表走 Oryon/Adreno**”的异构闭环。

---

## 6. 宿主机与一加 Ace 5 Pro 真机验收门禁

> **严禁仅以 `Cosine >= 0.95` 作为通过线！** 推测解码草稿器对 Top-1 分布漂移极度敏感，以下四项门禁必须**全部同时通过**方可合入主链路：

| 门禁编号 | 验收项 | 强制通过线 | 执行位置 |
|---|---|---|---|
| **Gate 0** | 静态图完整性与算子兼容 | `onnx.checker` 0 异常、0 动态维、`htp_v79_op_checker` 0 Error/0 Warn、`qnn-onnx-converter --dry_run` 0 不支持算子（禁止 CPU 回退） | 本地 / QAIRT 宿主机 |
| **Gate 1** | **量化后草稿 Top-1 词元一致率** | **`>= 92%`**（500 轮真实多轮对话样本，经共享 Hot-32K LM Head + Rank-256 Selector 后与 FP32/CPU 基线逐位比对） | QAIRT 宿主机 + Ace 5 Pro |
| **Gate 2** | **模拟期望接受长度（Expected AL）下降** | **`< 5%`**（`(AL_baseline - AL_htp_v79) / AL_baseline < 0.05`） | QAIRT 宿主机 + Ace 5 Pro |
| **Gate 3** | **端到端单轮草稿总耗时** | **`< 7.0 ms`**（Ace 5 Pro 实机 100 轮热态中位数，含隐态打包 + FastRPC/DMA-BUF + HTP v79 5 层 + CPU LM Head） | 一加 Ace 5 Pro（`SM8750`） |

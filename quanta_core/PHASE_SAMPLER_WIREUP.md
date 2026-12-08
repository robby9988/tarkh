# `PhaseAwareSampler` 接线指南

`quanta_core/phase_sampler.hpp` 是独立 C++20 模块。以下锚点基于 PR #4 合入后的 `main`（`edf6d4b`）。

## 1. `quanta_core/qwen4exp.hpp`

可在 `Qwen4ExpEngine` 公开区的 `logits()`（第 761 行）附近新增运行时阈值接口。单步路由的 `top_w`（第 4631–4644 行）和批处理路由的 `tw`（第 4993–5004 行）都先归一化，再按 `opts_.moe_drop_thresh` 剪枝，并保留 `moe_k_min` 下限。

```cpp
void set_moe_drop_thresh(float t) noexcept { opts_.moe_drop_thresh = t; }
```

`slot_signature()`（第 1478 行）也会纳入该阈值（第 1486 行）。将动态阈值限定在本次启用的解码内，确保前缀保存和恢复使用相同的路由配置。

## 2. `quanta_core/main.cpp`

在参数解析（第 150 行）加入显式开关，例如 `--phase-sampler`，并可映射 `--think-budget` 到 `PhaseSamplerConfig::think_budget_tokens`。功能默认关闭，沿用 `q4.argmax_logit()`、`q4.argmax_vec()` 和原有路由阈值。

1. 从 `qc::SuffixDrafterV5 suffix`（第 1188 行）进入 Qwen4 解码，在每次 `repeats` 迭代（第 1191 行）初始化采样器。启用时使用 `sampler.sample(q4.logits(), &dec)`（`dec` 为 `qc::StepDecision`）产出首 token（第 1218 行）。
2. 将 `suffix.propose(...)` 的 `mlen`（第 1251 行）传给 `sampler.observe_suffix_match(mlen)`。从 `dec.recommended_spec_k` 取得草稿深度上限，并保留各 drafter 的现有限制（从第 1247 行开始）。`dec.force_close_think` 时跳过草稿，逐 token 注入 `\n</think>\n`。在对应的引擎步进前应用 `dec.recommended_moe_thresh`。
3. 核对无草稿单步（第 1315、1435 行）、树形验证和 bonus（第 1336、1373 行）、线性验证和 bonus（第 1389、1401 行）。`sample(logits, &dec)` 默认调用 `on_token()`，每个实际选中的 token 只推进一次状态。仅对由外部选定并接受的 token 显式调用 `on_token()`，草稿中的未提交 token 不进入采样器历史。

## 3. `quanta_core/http_server.hpp`

从 `handle_chat_completions()` 的请求参数（第 781–801 行）读取将来的显式开关，采样状态按请求初始化，并限定在 `Qwen4ExpEngine`。采样入口是 `sample_from()`（第 577 行）及其 `sample_token()` 封装（第 643 行）。在 tokenizer 和 `in_thinking` 初始化处（第 910–915 行），复用实际 Qwen token ID：

```cpp
qc::PhaseSamplerConfig ps_cfg;
ps_cfg.enabled       = use_phase_sampler;  // 来自显式开关，默认 false
ps_cfg.greedy        = (temperature <= 1e-5f);
ps_cfg.think_start_id = id_q_think;
ps_cfg.think_end_id   = id_q_ethink;
ps_cfg.newline_id     = tok_.find_token("\n");
qc::PhaseAwareSampler sampler(ps_cfg);
sampler.set_initial_phase(in_thinking ? qc::GenPhase::IN_THINK : qc::GenPhase::PRE_THINK);
```

首 token 入口在第 923 行。Qwen4 草稿选择（第 1013–1050 行）、无草稿采样（第 1063 行）、树形验证（第 1081 行）、线性验证和 bonus（第 1169、1214 行）应共享同一个请求内的状态。`greedy` 下保留既有路由阈值和草稿限制。

同步本地跟踪的上游 `exp/v1.3-rd` 时，先保留 `e6d9eb1` 引入的 OpenAI sampling parity，包括请求传入的 `temperature`、`top_p`、`top_k`、`logit_bias` 和重复、频率、存在惩罚。即使 HTTP 请求使用非零温度，相位采样也须显式启用，默认仍走原有采样入口。`PhaseAwareSampler` 使用自己的阶段温度和固定 `kTopK`，接线时须明确启用后的参数映射。

## 独立自检命令

```bash
g++ -std=c++20 -O3 -Wall -Wextra -Iquanta_core quanta_core/test_phase_sampler.cpp -o /tmp/test_phase_sampler && /tmp/test_phase_sampler
```

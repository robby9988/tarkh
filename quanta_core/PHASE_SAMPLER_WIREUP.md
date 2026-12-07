# `PhaseAwareSampler` Wire-Up Guide (~30 Lines)

本模块（`quanta_core/phase_sampler.hpp`）为独立零冲突 C++20 头文件。待并行 PR 合入 `main` 后，按以下 3 处精确接线即可完成端到端启用。

## 1. `quanta_core/qwen4exp.hpp`（+1 行）
在 `Qwen4ExpEngine` 公开区暴露运行时路由剪枝阈值写入接口（对齐 `qwen4exp.hpp:2872, 3072` 的 `opts_.moe_drop_thresh` 归一化权重语义）：

```cpp
void set_moe_drop_thresh(float t) noexcept { opts_.moe_drop_thresh = t; }
```

## 2. `quanta_core/main.cpp`（~16 行）
1. 头部引入 `#include "phase_sampler.hpp"`，并按需解析可选 CLI 参数（如 `--phase-sampler`、`--think-budget <N>`；未启用时保持 `cfg.greedy = true` 以 100% 兼容比特精确贪心回归门禁）。
2. 在 `qwen4exp` 解码主循环（`main.cpp:381` `qc::SuffixDrafterV5 suffix;` 附近）初始化并联动三项控制：

```cpp
qc::PhaseSamplerConfig ps_cfg;
ps_cfg.greedy = !use_phase_sampler;  // 默认 true：100% 退化为确定性 Argmax
qc::PhaseAwareSampler sampler(ps_cfg);

// 1) 首 token 采样（替代 main.cpp:397 的 q4.argmax_logit()）
qc::StepDecision dec;
int32_t next_id = sampler.sample(q4.logits(), &dec);

// 2) 解码循环内（main.cpp:424-436）：Suffix 钩子 + 动态 spec-k + 分段 moe-thresh
//    force_close_think 激活时 dec.recommended_spec_k == 0，自动跳过草稿直接单步注入 \n</think>\n
const int s_n = suffix.propose(hist, next_id, max_lookup, cand + 1, &mlen, /*min_mlen=*/3);
sampler.observe_suffix_match(mlen);
const int eff_spec_k = dec.force_close_think ? 0 : std::min(spec_k, dec.recommended_spec_k);
const int k_try = std::min({df2.max_drafts(), eff_spec_k, rem - 1});
q4.set_moe_drop_thresh(dec.recommended_moe_thresh);

// 3) 校验/单步采样（替代 main.cpp:469, 483, 494 的 argmax_logit / argmax_vec）
//    验证接受时对每个接受的草稿 token 调 sampler.on_token(pred)，拒绝/bonus 时调 sampler.sample(..., &dec)
```

## 3. `quanta_core/http_server.hpp`（~12 行）
在 `http_server.hpp:800-804` 动态绑定 tokenizer 特殊 token ID 与初始阶段，并在 `sample_from` / `sample_token` 入口接入：

```cpp
qc::PhaseSamplerConfig ps_cfg;
ps_cfg.greedy         = (temperature <= 1e-5f);
ps_cfg.think_start_id = tok_.find_token("<think>");
ps_cfg.think_end_id   = tok_.find_token("</think>");
ps_cfg.newline_id     = tok_.find_token("\n");
qc::PhaseAwareSampler sampler(ps_cfg);
sampler.set_initial_phase(in_thinking ? qc::GenPhase::IN_THINK : qc::GenPhase::PRE_THINK);

// 采样替换 sample_token / sample_from：
qc::StepDecision dec;
int32_t next_id = sampler.sample(engine_.logits(), &dec);
engine_.set_moe_drop_thresh(dec.recommended_moe_thresh);
// DFlash2 / MTP 草稿深度上限使用 dec.force_close_think ? 0 : std::min(spec_k_, dec.recommended_spec_k)
```

## 独立自检命令
```bash
g++ -std=c++20 -O3 -Wall -Wextra -Iquanta_core quanta_core/test_phase_sampler.cpp -o /tmp/test_phase_sampler && /tmp/test_phase_sampler
```

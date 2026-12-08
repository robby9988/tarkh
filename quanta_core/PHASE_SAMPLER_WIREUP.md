# `PhaseAwareSampler` 接线指南

**已接入运行时（opt-in `--phase-sampler`）**。适用于 Qwen4Exp CLI 解码和 HTTP `/v1/chat/completions`，默认关闭。`--think-budget N` 默认 `1024`，`0` 表示禁用预算上限。

```bash
quanta_core --model model.gguf --decode 128 --phase-sampler --think-budget 64
quanta_core --model model.gguf --port 8080 --phase-sampler --think-budget 256
```

## 解码行为

- CLI 从 `--prompt-ids` 中最近的 `<think>` 或 `</think>` 初始化阶段，HTTP 从聊天模板的当前助手轮次初始化。两条路径都从 GGUF tokenizer 绑定标记 ID，并通过 tokenizer 编码取得单 token 换行的 ID。
- `qwen4_phase_sampler.hpp` 负责同步采样和引擎控制。每个实际选中的 token 只调用一次 `sample()`，覆盖首 token、单步、草稿接受、拒绝后选中的 token 和 bonus。草稿深度取 `--spec-k`、采样器建议值和现有模型或上下文限制中的最小值。Suffix match 长度会即时更新循环控制。DFlash2 的 `--spec-suffix-bypass-len 0` 继续跳过 lookup。
- 思考预算耗尽或循环触发关闭时，逐 token 注入 `\n</think>\n`。自然阶段切换和强制 token 进入下一轮作为根节点，由引擎用相应阶段的路由处理。验证批次使用该轮根节点的 MoE 阈值。
- CLI 仍在解码前保存提示词 slot，每次重复解码结束后恢复原 MoE 阈值。HTTP 继续按已提交路径同步 EAGLE-3 和 DFlash2 的 KV，包括停止 token 和提前结束。使用了不同 MoE 阈值的 KV 在下一次请求时重新预填充，`/slots` 也会拒绝将此 KV 保存成基准阈值的 slot。

## HTTP 参数

- 默认沿用现有采样器。启用 `--phase-sampler` 时，`temperature > 1e-5` 的聊天请求使用相位温度曲线、固定 Top-K 64 和 min-p。请求的 `top_p` 用作 nucleus 截断，`logit_bias` 在采样前应用。每次请求使用独立的随机状态。
- `temperature <= 1e-5` 继续使用原有的贪心采样、MoE 阈值和草稿限制，包含请求的 `logit_bias`。原始 `/completion` 继续使用原有采样参数。

## 本地自检

```bash
g++ -std=c++20 -O3 -Wall -Wextra -Iquanta_core quanta_core/test_phase_sampler.cpp -o /tmp/test_phase_sampler && /tmp/test_phase_sampler
g++ -std=c++20 -O3 -Wall -Wextra -Iquanta_core quanta_core/test_kernels.cpp -o /tmp/test_kernels -lpthread -ldl && /tmp/test_kernels
```

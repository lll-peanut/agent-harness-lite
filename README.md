# Agent Harness Lite

轻量级 Agent Harness，用于理解和复刻 Strands Harness 的核心执行链路。

包含模型适配、工具注册、Agent Loop、SQLite Session、上下文预算、结构化 Trace 和基础测试。项目只使用 Python 标准库，便于逐模块阅读和面试讲解。

`agent_harness.evals.run_evals` 提供最小评测入口，可用固定任务集统计成功率并记录失败样例。

## 运行

```bash
cd /home/peanut/info/agent-harness-lite
python3 -m unittest discover -s tests -v
python3 examples/demo.py
python3 examples/tool_recovery.py
```

真实模型接入时，实现 `ModelClient.generate()`，或使用 `OpenAICompatibleModel` 并通过构造参数传入 Chat Completions 完整 URL、模型名和 API Key。

## 执行链路

`user -> session -> context -> model -> tool validation -> tool execution -> tool result -> model ... -> final answer`

每一步都写入 `TraceEvent`。默认只把脱敏后的元数据写入 trace，避免把完整聊天正文当作日志。

## 工具调用练习

先运行 `python3 examples/tool_recovery.py`。示例使用脚本模型，不联网。第一轮城市类型错误，框架拒绝执行并回传错误。第二轮模型修正参数，工具首次超时，框架在同一轮内重试成功。第三轮模型回答。对照 Trace 能看到模型纠错和框架重试各自发生在哪一步。

| 阅读顺序 | 关注点 |
| --- | --- |
| `agent_harness/model.py` | Chat Completions 的 function.arguments 是 JSON 字符串。适配器负责与内部字典互转，保留错误原文供后续纠正。 |
| `agent_harness/tools.py` | 注册、导出 Schema、校验参数和函数签名。仅支持单一 type、properties、required、enum、items 和 additionalProperties=false，其他约束不会自动执行。 |
| `agent_harness/executor.py` | 每次执行独立计时，异常分类，按策略重试。可用 result_validator 检查业务结果，例如拒绝空查询结果。 |
| `agent_harness/agent.py` | 同轮多个调用串行执行，结果用 tool_call_id 对应请求。失败返回 error.code 和 error.message，Trace 记录每次尝试、错误和退避时间。 |
| `tests/test_tools.py` | 离线验证协议、异常恢复、调用次数和评测结果。 |

### 重试与超时边界

- 工具默认只执行一次。仅对确认可重复执行的工具设置 `idempotent=True`。默认最多尝试三次，间隔 1 秒、2 秒。只重试超时、连接错误和 HTTP 429、500、502、503、504。支持秒数形式的 Retry-After，等待超过 30 秒时直接返回失败。次数上限作用于单个调用，模型后续决策仍受 max_turns 限制。
- `timeout_seconds` 限制单次等待。同步工具运行在守护线程中，超时后线程可能继续执行，进程内最多同时占用 16 个工作线程。工具需自行设置网络超时，并在线程内创建有线程限制的资源。非幂等操作结果不明时，本次 run 内阻止再次调用同名工具。跨请求去重需要业务端幂等键或状态查询。
- 工具必须返回可编码为 JSON 的数据。权限由具体工具或服务检查，PermissionError 会反馈给模型，不自动重试。Session 会保存原始消息，避免在参数或结果中传递密钥。
- 对必须查询的任务，可使用 `EvalCase("天气", "北京多少度？", "25", required_tools=("weather",))`。只有答案符合预期且指定工具成功执行才通过。参数、调用顺序和真实业务状态仍需针对场景单独断言。

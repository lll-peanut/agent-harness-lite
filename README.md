# Agent Harness Lite

第一阶段的最小 Agent Harness，用于理解和复刻 Strands Harness 的核心执行链路。

包含模型适配、工具注册、Agent Loop、SQLite Session、上下文预算、结构化 Trace 和基础测试。项目只使用 Python 标准库，便于逐模块阅读和面试讲解。

`agent_harness.evals.run_evals` 提供最小评测入口，可用固定任务集统计成功率并记录失败样例。

## 运行

```bash
cd /home/peanut/info/agent-harness-lite
python3 -m unittest discover -s tests -v
python3 examples/demo.py
```

真实模型接入时，实现 `ModelClient.generate()`，或使用 `OpenAICompatibleModel` 并设置 `AGENT_MODEL_URL`、`AGENT_MODEL_NAME` 和 `AGENT_MODEL_KEY`。

## 执行链路

`user -> session -> context -> model -> tool validation -> tool execution -> tool result -> model ... -> final answer`

每一步都写入 `TraceEvent`。默认只把脱敏后的元数据写入 trace，避免把完整聊天正文当作日志。

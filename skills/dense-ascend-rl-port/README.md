# Dense 模型的昇腾 RL 迁移 Skill

面向使用 verl、MindSpeed/Megatron 与 vLLM-Ascend 的 Dense 模型迁移。Qwen3-8B 案例覆盖配置与权重核对、训练侧导出、推理侧重载和策略更新验收。

- [Skill 使用说明](SKILL.md)
- [昇腾组件与环境检查](references/ascend-stack.md)
- [Qwen3-8B 案例](examples/qwen3-8b/application.md)
- [后端补丁与实验复验](references/complex-ports.md)
- [CPU 导出实验的自动修复和重提记录](examples/qwen3-8b/backend_port/retry-export-results.json)

在安装了 PyTorch 的 Python 环境中，从本目录运行六类 CPU 故障用例：

```bash
python scripts/replay_adaptation.py --case all --mode replay
```

[真实 8B 权重的核对记录](examples/qwen3-8b/verification.json)与[缩小模型的 CPU 训练及推理结果](examples/qwen3-8b/backend_port/cpu-results.json)分别列明验证范围。

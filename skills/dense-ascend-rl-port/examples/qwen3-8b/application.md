# Qwen3-8B Dense 的昇腾 RL 迁移

任务从一个确定版本的 Qwen3-8B 权重和一条可重放的 GPU 参考输入开始。终点是同一组 token 在 NPU actor、冻结的 ref 和 rollout 上得到可解释的数值，且一次有效 GRPO 更新能在下一轮采样前传给每个 rollout 副本。Qwen3-8B 已有公开推理实现。把它作为定位目标分支缺口的参照，区分直接复用、配置适配、生产源码修复三种实际交付。[官方模型配置](https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json) · [昇腾推理参考](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/Qwen3-Dense.html)

## 从哪个信号开始查

| 最早观察到的信号 | 先做的判别实验 | 通过后才能下的结论 |
| --- | --- | --- |
| worker 在建模前即退出，或多 rank 卡在初始化 | 在 worker 对应环境依次测张量反向、两 rank HCCL，再看实际并行组 | 设备、运行库、集合通信分别可用。[昇腾组件与首次异常](../../references/ascend-stack.md) |
| 权重能加载，首层 Q/K 或第一个 response token 已偏离 | 同层同 rank 比较完整 KV 组，使用整块 Q/K/V 串接做负对照，再检查 Q/K norm 和 FC1 | 可区分转换器排错、分片错、归一化轴错。[权重布局与模型约定](model-contract.md) |
| 无 cache 时正常，仅长位置或第一次 decode 偏离 | 固定 token 和位置，比较 provider、旋转后 Q/K、整段与分段前向，再跨一个 cache block | 偏差可定位到配置传递、RoPE 数值或 cache 索引。[前反向与增量推理](numerics.md) |
| actor 能打分，rollout 概率不同 | 对同一 policy、同一 token 比较温度处理前的概率，随后对同一更新的离线导出与在线 reload 重做比较 | 可区分推理计算、采样分布和同步 loader。[后端源码修改](backend-patch.md) |
| 日志显示 step 完成，权重或下一轮策略表现不变 | 按 prompt 检查同组 reward 和有效 token 的 advantage，再查梯度、权重差异、各副本版本 | 有证据分别确认本步存在学习信号、参数改变、下一轮收到更新。[GRPO 与跨步验收](grpo-acceptance.md) |

## 建立同一输入下的基线

1. 确认输入是标准 Dense 架构。核对 36 层、hidden 4096、32 个 Q 头、8 个 KV 头、每头 128 维、FFN 12288，检查独立的 embedding 与 lm_head。记录权重 revision、tokenizer 和聊天模板版本。启用 YaRN 的变体要一并标记，其参数从输入 config 读取。
2. 固定两组数据。数值对齐使用相同的 token IDs、response 边界、position IDs、attention mask、padding 方向；RL 使用相同 prompt 分组、reward 定义和有效 response mask。把 thinking 模式、EOS、截断规则固定在生成 token 的上游。
3. 固定软件组合和实验变量。在实际作业中核对有效的 MindSpeed patch、Bridge、vLLM-Ascend 插件和 verl worker 实现。对外材料仅保留组件版本、并行度、符号、相对代码位置和必要的指标。
4. 给每个数值实验事先约定阈值。纯权重重排要求完全相等。对 BF16 的前向、梯度、token log-prob 则用同输入重复执行、GPU eager 与 GPU 加速路径的差异校准，分别记录 dtype、绝对误差与首次偏离的位置。有 CPU 参考时将其标为 CPU，保留 GPU 差异为单独验收项。

## 同一套脚本如何执行

以下命令使用 Bash。进入解压后的 Skill 根目录，先设置 MODEL_PATH 为待测 HF checkpoint，RUN_DIR 为本次独立输出目录。普通 Python 可完成清点和日志判读。权重计算需要 PyTorch 与 safetensors。Bridge 探针在配套的 MindSpeed/Megatron Python 中运行。NPU 探针在带 CANN 与 torch_npu 的 worker 环境运行。

```bash
set -euo pipefail
export SKILL_DIR="$PWD"
: "${MODEL_PATH:?set HF checkpoint}" "${RUN_DIR:?set an independent result directory}"
mkdir -p "$RUN_DIR"
python3 scripts/inspect_release.py "$MODEL_PATH" --qwen3-8b > "$RUN_DIR/inventory.json"
python3 scripts/qwen3_8b_check_provider.py "$MODEL_PATH" > "$RUN_DIR/provider.json"
OMP_NUM_THREADS=2 python3 scripts/qwen3_8b_check_qkv.py "$MODEL_PATH" --tp 4 > "$RUN_DIR/qkv.json"
```

启动 GRPO 之前设置 TRAIN_FILE、TEST_FILE 和 DEVICES。TP、PP、ROLLOUT_TP 指单个训练副本的张量并行、流水并行和推理副本的张量并行。先用 `bash scripts/qwen3_8b_run_grpo.sh --show-config` 检查有效配置。单步和跨步命令、脚本输入格式及结果判读见 [GRPO 与跨步验收](grpo-acceptance.md)。如设备只够做分层实验，交付该层证据并记录下一层所需资源。

## 如何从异常走到源码补丁

在相同 checkpoint、同一输入和同一计算模式下复现。定位首个出现差异的角色、全局层号、TP rank、token 或 head。查目标 worker 实际导入的类及其分派入口，修改第一个破坏模型语义的转换器、算子、cache 或权重 loader。在独立 checkout 做最小改动，给原版和候选版运行同一个回归用例。纯部署问题直接修部署配置；某一分支已经正确时记录已验证的行为。

在被修正的真实分支调用 [worker_hit.py](../../scripts/worker_hit.py)，记录 role、rank、符号和源码 SHA-256。算子修复还需对照 kernel 与其实际加载的二进制。运行新 worker，确认命中哈希对应候选补丁，再重测固定输入。对 TP/PP、图模式和长上下文仅声明实际覆盖的组合。回退使用基线 checkout 或镜像。定位方法和按问题分类的修改位置见 [源码修改手册](backend-patch.md)。

## 评审时交付什么

- **权重转换**给出输入布局、目标布局、哪个错误布局在相同 shape 下会漏检，并给出逐层切片结果。区分逻辑 CPU 切片与 NPU rank 实际持有的参数。
- **后端源码**给出基线版本、修改符号、错误输入、最早偏差、候选版复测及真实 worker 命中记录。写出所支持的运行模式。
- **RL 更新**给出完整组的 reward 与有效 advantage、梯度、optimizer step、同名权重差异，以及 rollout 每个副本对更新后离线策略的固定 token 对照。
- **实施耗时**若使用两天排期，第一天安排权重和算子定位、修改与人工单测，第二天安排 actor/rollout 联调、GRPO 和跨步复核。实际人工调试工时与作业运行、资源等待分别登记。

## 无设备时先验证检查工具

在安装 CPU 版 PyTorch 的 Python 中运行 `python3 scripts/qwen3_8b_selfcheck.py`。它用固定输入测试 Q/K 跨头归一化、不同题之间的奖励差异、仅 padding 有 advantage，以及在线概率仍等于旧策略的可识别反例。退出码为零表示这些检查能区分相应样本。生产后端的准确性和训练效果使用上面的真实 worker 和 GRPO 验收。

[8B 权重与配置核验摘要](verification.json)保留真实权重对照的计数、provider 的期望与观测值，以及尚待上机的验收项。
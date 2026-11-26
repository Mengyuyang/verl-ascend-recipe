---
name: dense-ascend-rl-port
description: 把 Dense 自回归语言模型从 GPU 参考实现接入昇腾 A3 的 verl RL 链路。定位并修改 MindSpeed/Megatron、Bridge 或 vLLM-Ascend 源码，核验模型权重、算子、增量推理、策略更新和在线权重同步。内含 Qwen3-8B 应用实例。
---

# Dense 模型从 GPU 到昇腾的 RL 迁移

适用于以稠密前馈层为主体、用于自回归文本生成的 decoder-only 模型。训练侧采用 verl 与 MindSpeed/Megatron，推理侧采用 vLLM-Ascend。共用的是定位首个语义差异的方法；模型结构、算子、分片格式、并行度和上下文能力从目标实现读取。应用实例为 [Qwen3-8B](examples/qwen3-8b/application.md)。

**完整开箱案例**见 [从旧版 verl 到 Qwen3 rollout 的源码适配](references/complex-ports.md)。包含按固定基线可应用的补丁、社区原始代码复测、跨 TP/PP 权重往返和下一轮策略验收。

## 先确定输入和成功条件

1. 从 checkpoint 读取配置、tokenizer、模板、EOS、分片索引及张量形状，查看 GPU 模型的真实 forward 和权重加载函数。对每层记录 attention 类型、头数与每头维度、norm 所在位置、位置编码、FFN 类型、输入输出权重是否共享。混合 attention 或滑窗模型按层记录。配置中缺少一个字段时，查看构造函数和权重是否真的使用它。
2. 在目标的 actor、ref、rollout 内确认各自的 provider、layer spec、attention backend、权重加载器以及对应代码版本。区分静态 HF 加载与训练后的在线加载。只把当前角色实际执行的接口作为补丁入口。
3. 冻结一组有辨识力的 GPU 参考输入。模型对齐用固定 token、position、mask、响应边界和同一初始权重。GRPO 对齐还要固定 prompt UID、每题候选集合、reward、优势值和采样版本。准备单请求、两个不等长请求、一次 prefill 接多次 decode 的用例。对于滑窗或分块 cache，把输入放在相应边界两侧。
4. 预先区分验收标准。纯重排逐元素完全相等。数值计算记录 dtype、参考误差、允许的绝对/相对误差、最坏位置；阈值从可信基线和重复运行得到。GRPO 分别验证组内信号、参数更新、冻结 ref、下一轮 rollout 权重生效。

```bash
# 在解压后的 Skill 根目录执行。MODEL_PATH 是待测 Hugging Face safetensors 目录。
export SKILL_DIR="$PWD"
python3 scripts/inspect_release.py "$MODEL_PATH"
# 在装有 CPU 版 PyTorch 的 Python 中核对六个错误实现及对应修改。
python3 scripts/replay_adaptation.py
```

默认的清点命令适用于标准 HF safetensors 的分片或单文件。Qwen3-8B 实例另有 `--qwen3-8b` 严格校验、Bridge 对照和启动脚本。对 GGUF、量化封装或其他发布格式，先定位实际解包和反量化器，再按相同逻辑参数比对。不能在此阶段机械地把存储位宽、scale 或零点当成普通浮点权重。

## 遇错后自动修复、复验并重新拉起实验

接到迁移任务后，在获配资源内提交约定的实验并持续跟踪。记录可复用的启动参数、模型与输入版本、作业 ID、资源分配 ID、补丁版本和成功条件。进程启动成功后，仍须观察约定的训练步、参数更新及新策略采样。先运行实际实验，由首个失败决定针对性的复验。

1. **跟踪本轮实验。** 以调度器作业状态为准，关联 actor、ref 和 rollout 日志。遇到明确的致命错误、超过约定的无进展时限或数值验收失败，保留首个有因果意义的异常、当前进度、配置与必要日志。若可在剩余健康进程内采集必要快照，先限时采集。
2. **把资源归还给调度器。** 对本次实验的作业 ID 执行平台提供的取消或释放操作，确认作业终态和所属 worker / allocation 已退出。提交作业会单独申请机器的平台上，应从不占训练卡的控制进程调度后续实验。共享或长期预占节点要区别“进程退出”“卡空闲”和“配额归还”，分别记录。若释放状态不明，先查原作业，避免重叠申请。控制器重启时先按已记录 ID 接管原作业。
3. **自动修改并做最小复验。** 从首个异常归类，定位真实执行的源码入口。在独立版本上修改，保留差异。参数名或分片布局问题用同一输入在 CPU 验证；设备算子问题用足够复现的最小设备组；集合通信问题保留能触发原错误的拓扑。复验未过就继续诊断这一差异，保留每次修改和输出。
4. **自动重新提交同一实验。** 在修复通过最小复验、上次资源已释放后，用同一配置、样本、并行策略和新代码版本重新申请资源。确认新 worker 实际加载了新版本。若出现新的首错，重复以上步骤；若出现相同错误指纹且无新证据，或达到任务定义的重试或资源上限，归还资源并交出日志、补丁与最后一次复验。业务验收通过后正常结清作业。调度接口按当前平台选择，提交响应丢失时先按请求标识查询，防止重复投递。
5. **核算收益。** 分别记录故障出现、控制器发现、完成清理、最小复验通过、重新提交和验收通过的时间。人工收益可看需要工程师接手的轮数和等待人接手的时长；空占卡时按调度器实际分配量乘以无有效计算的占用时段统计。机器已释放后的排队时间单列。

Qwen3 的 CPU 可执行示例依次触发历史 verl 的注册缺失和 Q/K norm 导出缺键，复用已知补丁，对每个实际首错误应用对应文件的改动。每轮局部复验通过后自动拉起同一导出实验；未知错误或相同错误再次出现时停止。输入目录为受信任的历史 verl 基线 c9787146，脚本只修改临时工作副本。

```bash
python examples/qwen3-8b/backend_port/retry_export.py "$VERL_BASELINE" --out retry-export-results.json
```

该示例验证 CPU 导出进程的修复和重启，分布式配置构造由测试替身提供。A3 上的提交、取消及实际卡时以所用调度器的作业记录为准。

## 六个容易把迁移结果判错的环节

| 真实现象 | 第一个判别实验 | 改哪一侧，依据是什么 |
| --- | --- | --- |
| checkpoint 能加载，首层 attention 输出就偏 | 固定层号、TP rank、头号和投影方向，在 norm 之前比较 Q/K/V；再查输出投影、FFN 的 gate/up | 输入张量正确、目标参数错位，改 Bridge 映射或目标 loader。训练正确但热更新后的 rollout 错，改权重传输/推理 loader。 |
| 首个设备算子报不支持，或前向正常但梯度异常 | 查真实算子分派、dtype、归一化维度和残差位置，固定不均匀上游梯度同时测输出、输入梯度、权重梯度 | 证明目标融合路径失败、等价基元通过后，修改后端 layer spec、dispatch、kernel 或 backward。 |
| 能建模，长位置逐渐偏离 | 比较配置→provider→实际位置模块的字段。若使用旋转编码，比对多个位置的频率、旋转后 Q/K | 字段丢失改转换器；字段正确而数值偏离改计算。保留普通、缺省、显式零和扩展路径的回归覆盖。 |
| 单请求正常，混合长度 batch 的首个 decode token 偏离 | 同一固定串的无 cache 整段前向与增量推理比较。记录请求长度、绝对位置、写入 slot、block 表 | 核对 vLLM-Ascend attention 元数据构造与 cache 更新。滑窗及环形缓存分别计算模型位置与物理槽位。 |
| loss 有值、checkpoint 已写出，策略梯度为零 | 回查 gather / shuffle / padding 后的样本 UID，逐组检查 reward 和有效 response token 上的 advantage | 错分组就改数据重排、UID 透传或优势计算。若每组真的同分，先查评分器、采样和截断，再重新取样。 |
| 更新已完成，部分 rollout 副本仍复现 v0 | 针对每个副本，对比离线 v1 和在线加载后的同一 token 的原始 log-prob，必要时比对 rank 本地权重 | 首个不同的参数能区分漏传、分片错位和提前发布版本。改传输/加载/确认次序，复核下一批采样及旧 cache 生命周期。 |

逐项可重放的故障、源码改法与修复后结果在 [成果预览](references/outcome-preview.md)。适配其他 Dense 模型前先阅读 [模型差异和补丁归属](references/model-differences.md)。

## 从首个报错走到生产源码

1. 先验证真实执行环境。宿主驱动、CANN 运行库、torch_npu、HCCL、MindSpeed/Megatron、vLLM 插件、Ray worker 分层检查。设备张量和集合通信先于模型加载。具体的探针及各类首次异常见 [昇腾组件说明](references/ascend-stack.md)。
2. 在同一输入和相同初始权重上定位第一个错误，而非追最后一条 Ray 汇总错误。记录旧版的异常或具名数值偏差，例如“全局层 0、rank 0、本地行 512”。用最短独立用例重放，保留未改动时的结果。
3. 在目标版本的独立 checkout 修改实际失效的映射、算子、索引或同步逻辑。给生产修改配同一回归用例，输出补丁及其基线版本。参考 GPU 路径、冻结 ref 和目标版本原本支持的其他模型也应通过其原有路径。
4. 在真实执行分支中用 [worker_hit.py](scripts/worker_hit.py) 记录角色、rank、函数及源码摘要。对于编译扩展，同时记录实际加载的构建产物和调度命中。重启本作业 worker，验证其加载的是候选版本。验收记录使用版本和相对模块名。
5. 复测同一失败输入后，再扩大到最后一层、真实 TP/PP rank、两种序列长度、eager 与实际部署的图模式。先从正确模式获得参考，再恢复优化。确认修复与优化路径相容后再测最终性能。

## 从单层正确走到 RL 验收

先在同一 policy v0 上，让 actor、ref、rollout 对固定序列打分。response 首 token 使用 prompt 末位的 logits，剔除 padding，比较采样截断和温度之前的原始分布。随后设置至少两个同 prompt 候选进入 GRPO，检查实际奖励、有效优势值、梯度、溢出跳步和有梯度的同名权重变化。最后保持 ref 在 v0，对每个 rollout 副本比较其在线 v1 和离线导出的 v1。需要覆盖版本变更后的下一批采样。采用异步流水时，将分配给请求的 policy 版本同允许的滞后范围关联。[verl GRPO](https://verl.readthedocs.io/en/latest/algo/grpo.html)

| 可直接复用的脚本 | 输入 | 输出 |
| --- | --- | --- |
| [hccl_probe.py](scripts/hccl_probe.py) | 获配设备或 torchrun 通信组 | 单设备反向、各 rank 归约结果 |
| [check_trace.py](scripts/check_trace.py) | 同 fixture、同策略版本的两个真实 worker trace 和预定容差 | 逐 response token 比较和最差位置 |
| [group_signal.py](scripts/group_signal.py) | 同一批完整候选组的 JSONL、每组样本数 | 有效组数、同分组数、完全被掩码的样本数 |
| [compare_update.py](scripts/compare_update.py) | 两个同格式 HF 导出目录、目标模型的 `--key` | 改变的元素数、最大变化量 |
| [read_step.py](scripts/read_step.py) | verl 对应格式的控制台日志、目标 step | loss、梯度和截断指标，缺失字段保留为空 |

命令与样本格式见 [GRPO 输入与验收示例](examples/qwen3-8b/grpo-acceptance.md) 和 [固定 token 的 trace 格式](examples/qwen3-8b/numerics.md)。其他模型使用本模型自己的启动 recipe，按实际层数和显存确定并行度，再执行同一套验收。完整交付应同时指明模型配置、适用分支、复现输入、最小源码差异、真实 worker 命中和通过的验收阶段。

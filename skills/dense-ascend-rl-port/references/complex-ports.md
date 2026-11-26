# Dense 模型开箱适配案例：训练权重如何进入下一轮 rollout

应用模型为 Qwen3 Dense。案例从旧版 verl 的真实不支持入口开始，交付可应用的 7 文件源码补丁，再用一个缩小的 Transformers Qwen3 策略验证训练更新、跨布局导出、在线热加载和增量推理。此前的六个单故障用例适合定位局部错误，本页用于评审跨模块接入工作。

## 社区在首次支持时改了什么

| 一手材料 | 核对到的具体工程改动 | 本案例如何采用 |
| --- | --- | --- |
| [vLLM-Ascend #903 的代码](https://github.com/vllm-project/vllm-ascend/pull/903/files) | 为 v0.7.3 分支回迁 Qwen3，注册入口和模型文件共新增 478 行。涉及 decoder、按头归一化、分片 QKV、PP 中间张量、融合参数加载。 | 对照该分支的模型构造和 loader。另取原始 Qwen3Model.load_weights，在 CPU 上用可观测的参数存储验证分片分派和 PP 归属。 |
| [verl #1337 的代码](https://github.com/verl-project/verl/pull/1337/files) | 完整 PR 跨 8 个文件，新增 142 行、删除 19 行，同时含 Dense、MoE 和其他调整。Dense 路径关联配置、模型注册、Q/K norm 加载及导出。 | 取首个提交的父版本做独立 Dense 回迁，同时补全分片权重的导入与导出，并保留 KV 复制一致性检查。 |
| [Megatron Bridge 的 Qwen3 实现](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/main/src/megatron/bridge/models/qwen/qwen3_bridge.py) · [verl 的 rollout 权重更新](https://github.com/verl-project/verl/blob/main/verl/workers/rollout/vllm_rollout/vllm_rollout.py) | 当前代码中模型转换和 rollout 权重传输分属不同模块。 | 先明确实际 checkout 使用哪条路径。较新分支已有上游支持，优先根据现有 Bridge/loader 扩展具体缺口。历史补丁针对下列固定基线。 |

## 成果一　让旧版 verl 的训练、保存和在线导出识别同一个 Dense 模型

**适配前。** 执行历史 verl 原文件中的 McoreToHFWeightConverterDense.convert_param。收到第 3 层 q_layernorm.weight 或 k_layernorm.weight 时均抛出 NotImplementedError，异常给出未识别的完整参数名。仅增加模型注册会把错误推迟到策略权重导出。旧 loader/saver 还按 hidden_size/num_heads 推断每头宽度，无法覆盖显式 head_dim 不同的 Dense 配置。

**源码修改。** 补丁针对 [verl 基线 c9787146](https://github.com/verl-project/verl/tree/c9787146e2e9746968eece43539b3d1000fbca88)，用 git apply --numstat 统计如下。修改范围是普通 RoPE、无 QKV bias、独立输出头的 Qwen3 Dense 路径。布局 helper 另测了 bias 向量，使轴方向可被独立验证。

| 实际补丁文件 | 增 / 删 | 负责的接口 |
| --- | ---: | --- |
| config_converter.py | +8 / 0 | 对 Qwen3 Dense 传递 Q/K norm、显式 head_dim、RMS epsilon。 |
| registry.py、weight_loader_registry.py | +6 / 0 | 接通配置、构造、前向、在线权重转换，以及 checkpoint 加载和保存注册。 |
| loader.py | +13 / −1 | HF 到训练分片按目标布局打包，PP 各 rank 以一致次序参加 Q/K norm 广播。 |
| saver.py | +10 / 0 | 导出时恢复全局 Q/K/V，把模型的 Q/K norm 一并写回。 |
| qwen3_qkv.py（新增） | +58 / 0 | 根据 Q 头、KV 头与 TP 的关系选择切分或复制，导出时检查各个 KV 副本是否一致。 |
| weight_converter.py | +5 / 0 | 将训练侧 q_layernorm/k_layernorm 转为正确的 HF 逻辑键并核对张量数。 |

**修复后。** 补丁在基线源文件上通过 git apply --check 并实际应用。旧转换器的两个异常在候选版均消失，层号、名字和值均正确；同输入也通过了社区 #1337 修复版的转换器。对补丁内新增的双向转换函数，TP1/2/4/8 × 权重矩阵/偏置向量共 8 组全部通过，每个 rank 另与逐头参考逐元素比对。注入一个错误 KV 副本，导出器准确报告 rank 1、group 0。此项验证了源码的转换逻辑，训练端 HCCL 广播仍需 A3 作业覆盖。[真实补丁](../examples/qwen3-8b/backend_port/verl-dense.patch) · [历史源码复测结果](../examples/qwen3-8b/backend_port/historical-results.json)

## 成果二　从训练分片重建推理参数，抓住“能启动、数值却错”的加载

**适配前。** 训练 rank 分别持有本地融合的 gate/up。若先拼所有 rank，再把整块矩阵对半切，形状与键名均正确，但 gate 和 up 来自不同逻辑通道。故意用该实现给独立 rollout 加载权重，相对 HF 同一输入的最大 logit 偏差为 0.082528。

**源码修改。** 转换端根据显式 PP 层映射恢复全局参数名，先在每个 TP rank 内拆 FC1，再分别合并 gate、up。行并行的输出投影和 down projection 沿输入维还原。推理端用目标 TP 重新打包 QKV/FC1；当 rollout TP=4 而 KV 头只有 2 时，为属于同一 KV 组的 query rank 复制对应 K/V。在独立解码器中执行按头 norm、RoPE、因果 attention、TP 局部投影求和、SwiGLU 和 KV cache 追加。

**修复后。** 小型 Qwen3 采用真实 Transformers 模型类与随机权重，特意令 hidden=96、Q 头数×head_dim=128，避免错误的等维假设悄然通过。训练 checkpoint 用逻辑 TP2、两组交错 PP 层模拟，rollout 改用逻辑 TP4、两个副本。两个策略版本每版 47 个 HF 张量全部精确往返。进一步执行社区 #903 原文件的 Python loader，在两个 PP 归属用例中核对了 10 次 packed shard 分派和 4 个直接加载的 norm 张量。该检查替换了底层 PP 判定与存储，不依赖设备 kernel。[训练侧转换](../examples/qwen3-8b/backend_port/training_bridge.py) · [推理侧实现](../examples/qwen3-8b/backend_port/rollout_backend.py) · [社区 loader 测试结果](../examples/qwen3-8b/backend_port/ascend-loader-results.json)

## 成果三　把一次策略更新真正送入下一轮推理，并处理不完整的传输

**适配前。** 分桶传输 v1 时故意漏掉最后一层 k_norm。一旦直接写入活动模型，部分权重可能已经是 v1，仍在解码的请求还持有 v0 的 KV。仅保存 step、检查文件数或观察服务存活都发现不了这种混用。

**源码修改。** 在独立 rollout 参考实现中对每个版本校验键集合、shape、dtype 和重复项，先把完整权重装入候选副本，完成后再切换可见版本。请求持有启动时的版本及对应缓存。传输缺项时保留原版本，允许以不同桶顺序重试。此例采用同进程锁和按代保留模型，便于核验一致性。在真实 A3 上还要按显存选择双缓冲或停采样更新，并在设备写入完成后收齐分布式 rank 确认。

**修复后。** 对固定的两组候选回答，在缩小的 HF Qwen3 上实际执行一次带组内优势值的裁剪策略梯度更新和 SGD step。47 个参数张量均变化，v0/v1 在相同输入上的最大 logit 差为 0.361145。漏传触发 `incomplete update: model.layers.3.self_attn.k_norm.weight`，活动版本仍为 v0。完整重传后，两个逻辑 rollout 副本均对齐离线 v1，整段前向和两次连续缓存解码的最大绝对误差为 2.46×10⁻⁷；仍使用 v0 缓存的旧请求对齐离线 v0，最大误差为 2.38×10⁻⁷。[端到端复测程序](../examples/qwen3-8b/backend_port/verify_port.py) · [运行数据](../examples/qwen3-8b/backend_port/cpu-results.json)

## 复现与 Agent 的交付边界

以下命令从 Skill 根目录运行，使用 Bash、Git、CPU 版 PyTorch 和包含 Qwen3 的 Transformers。本次使用 torch 2.8.0+cpu、Transformers 4.57.6。用户提供已有的 verl Git 仓库，包含指定历史 commit。两个目标目录应为新的独立工作树。脚本仅读取自行核对过的源码。

```bash
set -euo pipefail
PORT="$PWD/examples/qwen3-8b/backend_port"
: "${VERL_REPO:?existing verl repository}" "${BASE_TREE:?new absolute baseline path}" "${PATCH_TREE:?new absolute candidate path}"
BASE=c9787146e2e9746968eece43539b3d1000fbca88
git -C "$VERL_REPO" worktree add --detach "$BASE_TREE" "$BASE"
git -C "$VERL_REPO" worktree add --detach "$PATCH_TREE" "$BASE"
git -C "$PATCH_TREE" apply --check "$PORT/verl-dense.patch"
git -C "$PATCH_TREE" apply "$PORT/verl-dense.patch"
python "$PORT/check_historical.py" "$BASE_TREE" "$PATCH_TREE"
python "$PORT/verify_port.py" --verl-tree "$PATCH_TREE"
```

复测社区实现时，从 [#903 的完整 diff](https://github.com/vllm-project/vllm-ascend/pull/903.diff) 提取新增的 vllm_ascend/models/qwen3.py，交给 check_ascend_loader.py。程序校验 Git blob（059601892490d3b77a19092870236738b3194c25）再执行原 loader 方法。check_historical.py 的 --community-converter 参数接受 [#1337 分支的转换器源码](https://github.com/verl-project/verl/blob/1404c32b4c03a16dc3374e920336272e278aa841/verl/models/mcore/weight_converter.py)。

Agent 可以对照版本找出实际调用入口，审查加载与导出是否互逆，自动生成不同 TP 和 PP 归属的输入，执行错误注入，并把首次偏差定位到参数或副本。模型工程师主要判断新架构的语义和数值容差，确定上线同步方案，并在 A3 验收真实训练与推理 worker。若用于提效评审，记录同一未见过的模型分支从首次失败到通过同一组验收的工程师主动工时、返工次数和机器等待时间。本次没有采集人工对照工时。

## Qwen3 推理侧在启用 LoRA 时缺少模型类声明

vLLM-Ascend 0.7.3 的 Qwen3 实现在 LoRA 加载阶段读取 embedding_modules 时出现属性缺失。对使用该历史接口且启用 LoRA 的任务，先对照运行时真实选中的 Qwen3 类，执行 python scripts/check_qwen3_lora.py <qwen3.py>。该检查只读取源码中直接声明的属性。历史补丁补齐两个 embedding 声明，并列入 qkv_proj、o_proj、gate_up_proj、down_proj 四个目标。对更新版本按其实际继承及加载协议检查。命中后定向复验，再重提 rollout 作业，用固定输入验证适配器实际加载与生成。公开记录见 [上游修复 #1037](https://github.com/vllm-project/vllm-ascend/pull/1037)。

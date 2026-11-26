# 换一个 Dense 模型时，哪些地方必须重新判断

从模型发布的 config、forward、训练/推理权重 loader 三处填写下面的项目。每项都附一个能让错误实现失败的最小输入。遇到源实现与配置冲突时，先用权重和实际的 GPU forward 确认行为。按模型生成可复用的配置和映射，把新增架构注册限制在对应模型类型。

| 项目 | 怎样从源实现确认 | 在目标后端怎么测 |
| --- | --- | --- |
| Attention 投影 | Q、K、V 独立还是融合；Q/K/V 维度分别是多少；是否使用 bias、门控或压缩潜变量 | 按逻辑头标记原始行号；张量身份、轴和数值对齐后再重新打包。压缩 KV 架构需使用相应参考层。 |
| MHA / GQA / MQA | 确认 Q→KV 实际映射。常规 MHA 每个 Q 头对应自己的 KV，GQA 多个 Q 共享一个 KV，MQA 共享一个 KV | 确认目标的连续组、分片方向和 KV 复制策略。TP 超过 KV 头数时，查明确切的复制/分片行为和支持范围。 |
| 归一化 | 查 Q/K 是否单独归一化，使用 RMSNorm 或 LayerNorm，是否有 bias、权重偏移和残差融合 | 重放正确的归一化轴、eps、累加类型、cast 顺序及梯度。源模型未使用 Q/K norm 时跳过这项，检查该模型真正使用的 norm。 |
| 位置编码及 attention 范围 | 读取普通或缩放 RoPE、部分旋转维度、可学习位置表或相对偏置。逐层确认全注意力、滑窗或混合配置 | 有 RoPE 时核对维度配对、比例和位置。可学习位置表核对索引及权重；相对偏置核对距离与注意力分数。 |
| Dense FFN | 检查是否有 gate、激活种类、gate/up 顺序和中间宽度 | 固定非对称输入，比对激活前两路、门控乘积和 down projection。普通两层 MLP 直接对照第一层、激活与第二层。 |
| 词表与输出头 | 核实 input/output embedding 是否共享、词表 padding、额外 token、logit 缩放或裁剪 | 比较 embedding 和有效词表 logits；在全局词表上计算 log-softmax。共享权重做别名与导出验证，独立权重分别比对。 |
| 并行与反向转换 | 明确 TP、PP、虚拟流水、DP 复制与可选 CP；为每个局部参数标记全局层与逻辑覆盖范围 | 做 HF→目标 rank 与目标 rank→HF 双向检查。往返实现可能互相抵消同一个错误，同时保留独立的 GPU 前向或逐权重参考。 |

### 遇到新架构注册失败

核对 checkpoint 的 architectures 与 model_type，找出失败来自 HF、训练 Bridge/provider 还是 vLLM 模型注册表。分别测试三个入口。若现有类的 forward、参数名及缓存协议都相同，增加精确的架构注册和映射测试即可。若仅类名相似而内部结构不同，补相应 layer spec、映射或推理模块。修好加载后，继续在固定 token 上验证行为。记录实际分派命中的类，防止回退到另一个能启动但语义不同的实现。

### 如何把同一方法用于第二个模型

选一个使用 MHA、未使用 Q/K norm、共享 embedding 的 Dense checkpoint。把 Q/K 归一化一项标记为结构不适用；将同一梯度检查转给该模型使用的 block norm。按它的 Q/K/V head 映射与目标 loader 重新生成逐行参考，重新核对共享输出头导出。之后按同样顺序检查位置、cache、有效更新和 rollout 同步。此处给的是移植方法，新增模型的实测结果要以该模型的 worker 记录为准。

### Qwen3-8B 应用实例

Qwen3-8B 采用 36 层、32 个 Q 头、8 个 KV 头、每头 128 维和独立输出头。对该架构采用每 KV 组 4 个 Q 的参考排列，是由输入架构和实际目标 Bridge 的布局共同决定的。不同 loader 即便消费同一 checkpoint，也可能分别按 Q/K/V shard_id 加载。按各自的目标格式再还原比较。[Qwen3-8B 配置](https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json) · [Megatron Bridge 转换说明](https://docs.nvidia.com/nemo/megatron-bridge/latest/bridge-tech-details.html)

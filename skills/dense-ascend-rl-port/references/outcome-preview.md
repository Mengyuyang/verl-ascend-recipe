# Dense 模型在昇腾 RL 链路的四项适配成果

跨仓库开箱、真实补丁和策略更新后的推理结果见 [复杂适配案例](complex-ports.md)。以下六个控制用例用于拆分定位具体故障。

**应用模型为 Qwen3-8B。** 四项成果分别回答权重是否读对、模型能否正确计算、推理能否正确续写、策略更新能否传到下一轮。下面的适配前报错来自随包 CPU 故障用例，修改是用例中实际执行的代码分支。真实 8B 权重与 Bridge 的核验单列在对应条目下。[运行结果](../examples/qwen3-8b/cpu-replay.json) · [8B 核验记录](../examples/qwen3-8b/verification.json)

## 成果一　识别形状相同的错序权重，修正 QKV 转换

**适配前。** 新 loader 将独立的 Q/K/V 直接沿行拼接。源权重数量、元素数和融合后的行数全部正确。给每行赋一个能标识来源的编号，第一次比对即报 `QKV row 512: expected HF row id 4096, got 512`。目标第 512 行应当是 K0 首行，旧实现放入了 Q4 首行。

**修改。** 在训练侧 HF→Megatron 权重映射处，依目标布局先按 KV 头分组，再在组内放 Q、K、V。对本实例，顺序为 `Q0 Q1 Q2 Q3 K0 V0 | Q4 Q5 Q6 Q7 K1 V1 | …`。TP=4 时每个逻辑 rank 分到两个完整组。通用 Skill 先读取 Q→KV 映射和目标 loader 协议；对 MQA、KV 复制、已融合 QKV 或独立 shard loader 分别生成参考，避免把该顺序套到其他模型上。

**结果。** 用例的 6144 个行编号全部归位，4/4 个逻辑切片逐元素一致。独立的真实 Qwen3-8B 核验中，直接串接在 36 层均与目标 Bridge 不符，按组重排后 144/144 个逻辑切片相等。验证范围为真实权重的 CPU 转换。生产补丁还应比对 NPU worker 实际持有的 rank 局部参数。

## 成果二　补齐训练算子分派，验证前向与梯度

**适配前。** 在仅注册 CUDA 实现的后端样例中，选择 NPU 路径立即报 `NotImplementedError: no Q/K RMSNorm implementation registered for npu`。简单地展平头维再归一化能得到正确 shape，但会改变不同头的相对幅度。

**修改。** 在算子分派处注册等价的基元实现。对 Qwen3-8B，Q 和 K 分别沿每头最后 128 维求均方，使用 FP32 累加，加 eps 后取倒平方根，按参考顺序转回输入精度、乘各自的 scale，再进入 RoPE。训练回归使用同一个非均匀上游梯度，分别检查输出、输入梯度和 scale 梯度。迁移其他 Dense 模型时，选择其 GPU forward 真正调用的算子；若模型仅在 block 上应用 LayerNorm，则按该处的轴、均值、bias 和残差语义修复。

**结果。** CPU FP32 下，32/8 两种头数、1/7 两种长度、三类输出共 12 项全部通过，本次最大绝对差为 0。目标 MindSpeed kernel 的 BF16 前后向、真实 actor 命中及图模式仍需上机分别验证。

## 成果三　区分位置参数丢失与增量解码错位

**适配前有两种相似现象。** 在启用 YaRN 的配置样例中，转换器将合法零值当成缺省，报 `provider.mscale_all_dim: expected 0.0, got 1.0`。在另一个长度为 3 和 5 的混合请求中，decode 统一读取 padded width，短请求报 `decode position: expected 3, got 5 (padded width 5)`。前者发生在建模时，后者发生在构造每个请求的下一 token 位置时。

**修改。** 配置转换处把 `value or default` 改为仅在字段缺失或为 `None` 时使用缺省；这里的 1 是专门设置的测试哨兵。推理侧为每条请求保留已消费有效 token 数，以该请求的逻辑位置生成下一位置，再按真实 block table 查物理缓存。带滑窗或环形缓存的后端同时核验绝对位置和本地槽位。

**结果。** 普通、缺省、显式零和非零四组配置均通过。两条请求连续三次 decode 的逻辑位置分别为 `3,4,5` 和 `5,6,7`，覆盖小型分块用例的一次跨块。真实 8B 的显式 YaRN 配置另有 16 项 HF→Megatron provider 字段一致的记录。标准 Qwen3-8B 发布配置使用普通 RoPE。真实长上下文输出和 NPU KV cache 仍需同 token 的整段前向与增量推理对照。[公开配置](https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json)

## 成果四　修正 GRPO 错分组和 rollout 加载次序，验收到下一轮

**适配前 A。** 两个 prompt 各采两条回答，汇总顺序为 `A优、B优、A劣、B劣`。训练端按相邻两条分组，奖励变为 `[1,1]` 和 `[0,0]`。控制用例报 `GRPO step: active_groups=0, grad_norm=0, changed_parameters=0`。这时全局 reward 最小值为 0、最大值为 1，单看全批指标会误判。

**修改与结果 A。** 在采样时为每题保留 UID，重排之后按 UID 聚合。A 和 B 恢复为两个各含高低奖励的组，再计算优势值。在相同四条样本上执行一次两参数策略的裁剪策略梯度更新，有效组从 0 变为 2，梯度范数从 0 变为 0.707105，两个参数均发生变化。真实训练还需配对同一步的 response_mask、溢出跳步、优化器和 checkpoint 差异。

**适配前 B。** 两个 rollout 副本都标为 v1，第二个副本漏装新权重。用固定 token 比较其实际概率与离线 v1，报 `rollout[1]: published v1, max_logp_error=0.477953`。

**修改与结果 B。** 在受控 loader 中向两个副本逐一写入 v1，再提交各自版本。两个副本均与离线 v1 一致，最大 log-prob 差为 0。生产实现需在设备写入完成后确认各承载分片的 rank，再允许相应版本接收新请求。Qwen3-8B 已确认至 GRPO 作业配置展开；真实 8B 优化器更新和多副本同步尚待 NPU 验收。

### 复核方式

```bash
python3 scripts/replay_adaptation.py
python3 scripts/replay_adaptation.py --case qkv --mode before
python3 scripts/replay_adaptation.py --case qkv --mode after
```

第一条运行全部六个故障点，要求每个错误版本触发预设检查、每个修改版本通过。第二条预期以非零状态退出，第三条预期以零状态退出。可将 case 替换成 norm、rope、cache、grpo 或 sync。CPU 工具依赖 PyTorch。

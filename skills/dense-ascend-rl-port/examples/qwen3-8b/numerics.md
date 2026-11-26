# 从第一个异常张量定位 Q/K Norm、RoPE 与 KV cache

## 一次固定输入如何切开三类错误

取同一 checkpoint、固定提示与续写，先在 GPU eager 生成逐层参考。关闭 dropout，eval 模式下显式固定 attention 后端。记录同一个 batch 行号、全局层号、query head、KV group 和 token 位置。先看第 0 层，再检查首次偏差层。张量量大时只保留少量坐标与误差汇总，必要时针对该层重放。

| 对齐到哪里 | 下一个分界点 | 若首次在这里偏离 |
| --- | --- | --- |
| embedding 输出 | 线性投影后的 Q/K/V，避开 norm 和 RoPE | 查词表 padding、独立 head、投影方向、TP 分组以及 PP 局部层号。 |
| 原始 Q/K/V | Q/K 逐头归一化后的值和输入、scale 梯度 | 查 norm 轴、eps、权重、累加和 cast 顺序。V 直接进入 attention。 |
| 归一化后的 Q/K | 同位置的 cos/sin、旋转后的 Q/K | 查 rotary base、频率或幅度缩放、维度配对以及位置编号。 |
| 旋转后的 Q/K | attention 输出、输出投影和 residual | 固定 mask、softmax scale、GQA 的 Q→KV 归属和因果可见范围。 |
| 整段前向输出 | 使用 cache 的同一 token 输出 | 查 cache 写槽位、读长度、block table、padding 偏移、请求复用。 |

### Q/K RMSNorm 的三个回归条件

投影后把 Q 视作 [B,S,32,128]，K 视作 [B,S,8,128]。每个头沿最后 128 维求均方，用该层的 q_norm 或 k_norm scale；分别覆盖长度 1 和多 token。不同头刻意使用不同量级的输入，另用非均匀 scale 和非均匀上游梯度，才能暴露“跨头求均方”“忘记 scale”“前向近似但 backward 错误”。

当目标 fused op 报不支持的 dtype/布局时，从该训练 layer spec 找到实际调用，对同一输入跑 eager 基元。先看输出，再用同一上游梯度分开比较输入和 scale 的梯度。可在目标 checkout 放一个薄适配函数 `candidate(x, weight, eps)`，内部调用真正的实现并返回与输入同 shape、dtype 的张量。若接口接受 [S,B,H,D]，在适配层完成维度变换并逆变换，再比较。设置 `PYTHONPATH` 包含该模块所在目录。

```bash
: "${NORM_IMPL:?module:function}" "${NORM_ATOL:?absolute tolerance}" "${NORM_RTOL:?relative tolerance}"
python3 "$SKILL_DIR/scripts/qwen3_8b_qknorm_probe.py" --candidate "$NORM_IMPL" \
  --device npu --dtype bfloat16 --atol "$NORM_ATOL" --rtol "$NORM_RTOL"
```

参考采用 FP32 计算均方并将归一化结果转回输入精度，然后乘 scale。报告按 Q/K 头数、序列长度和输出/梯度列出最大绝对误差。若融合路径有偏差，用相同 adapter 切到 eager，验证精度恢复后，再改 fused op 的 dispatch、布局或 backward。通过后还需在真实 actor 的同一 layer spec 验证，rollout 单独核对其推理实现。

### 普通 RoPE 和 YaRN 分别看什么

标准发布配置使用普通 RoPE。扩展上下文时，先对照模型配置→Bridge provider→实际 rotary 模块→rollout 模块的解析值，尤其注意 `0.0` 被 `value or default` 替换。配置一致后取位置 0、1、原始窗口末位、跨越边界的下一位，比较 FP32 频率、cos/sin、旋转后的同一 Q 和 K。位置 0 的旋转信息有限，仅测它容易漏掉错误。若仅 scale 错，先查幅度计算。若随位置增长逐渐偏离，先查频率和位置构造。

### Prefill 正确，为什么第一个 decode 会错

让模型对固定 token 串 `P + [t0,t1]` 做一次无 cache 的整段前向。再单独 prefill P，使用返回的 cache 依次喂 t0、t1。两条路径中，P 最后一位的 logits 预测 t0，喂入 t0 后的 logits 预测 t1。每次只比较同一个预测位置。先使用单请求无 padding，再用两个长度不同的请求，最后让一个请求跨越后端配置的 cache block 边界；结束后用新请求复用已释放空间。

若仅双请求失败，记录两行各自的 position、sequence length 与 block 索引。若仅图模式失败，对相同的真实长度和捕获 bucket 做 eager/图对照，检查填充部分能否影响有效 token。修复位置一般在 vLLM-Ascend attention 元数据构造或 cache 更新处。验证修复覆盖 prefill、decode 和请求结束后的 cache 回收。

### 如何比较真实 worker

HF 双设备的起点用 `logprobs.py`。在 CUDA 与 NPU 分别设置相同 dtype，先输出 CUDA 参考，再以 `--reference` 和预定 `--atol` 运行 NPU。两个内置短样本仅用于 HF eager。验证真实 actor/ref 或 rollout 时，在它们的打分或模型输出位置采集同样的 token，绕开采样 top-k、top-p、温度和 repetition penalty。对张量并行的词表分片使用全局词表归一化。冻结 ref 只与初始版本比较。

把有效 response token 整理成下列 JSON。输入为去除 padding 的单条序列；每个 logp 对应其索引处真实 token，自回归预测使用前一位置的 logits。fixture_id 表示固定输入、mask、position、tokenizer、模板与采集约定；policy_version 来自加载完成的权重版本。两侧都要真实采集。示例数值仅说明格式。

```json
{"fixture_id":"short-fixed","policy_version":"v0","distribution":"raw_log_softmax","cases":[{"id":"case-A","input_ids":[10,11,12,13],"response_start":2,"logp":[-2.1,-1.4]}]}
```

```bash
python3 "$SKILL_DIR/scripts/check_trace.py" "$RUN_DIR/reference.json" \
  "$RUN_DIR/worker.json" --atol "$LOGP_ATOL"
```

脚本检查版本、用例集合、完整 token IDs 和 response 边界，输出最差用例、token 位置、差异和判定。首项错一位，先核对 prompt 最后一位产生首个 response 的 shift；仅左 padding 的混合 batch 出错，先核对位置和 mask；从第一个 token 起持续偏离，再向前追首层张量。

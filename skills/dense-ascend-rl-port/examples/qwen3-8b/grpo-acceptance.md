# GRPO 首步与在线权重同步

## 单机共置拓扑如何换算

角色为可训练 actor、冻结 ref、vLLM-Ascend rollout 和规则 reward。启动脚本针对提供 `ppo_megatron_trainer` 的 verl schema。输入 DEVICES 指本作业获配的逻辑设备数。训练副本大小为 TP×PP（脚本使用 CP=1 的配置），数据并行数 DP=DEVICES/(TP×PP)，每个 rollout 副本占 ROLLOUT_TP 个设备。脚本覆盖 KV 组均分、36 层均分、batch 可被 DP 整除的单机配置。内存可行性要在选定并行度上单独验证。

8B 的 BF16 权重约 16 GB（十进制）一份。actor 的参数、梯度、优化器状态及主权重，ref 的参数，rollout 的权重和 KV cache，以及激活和同步临时缓冲，具有不同的峰值时刻。加载时 OOM 先核对并发驻留和权重暂存，prefill 时调 token 预算与并发，反向时调 microbatch 或重计算，同步时核对是否同时持有整模型和分片。每次只改一项，复核有效 batch、上下文、精度与并行语义。

```bash
set -euo pipefail
: "${SKILL_DIR:?skill root}" "${RUN_DIR:?independent output directory}"
: "${MODEL_PATH:?HF checkpoint}" "${TRAIN_FILE:?train parquet}" "${TEST_FILE:?validation parquet}"
: "${DEVICES:?logical devices}" "${TP:?training TP}" "${PP:?training PP}" "${ROLLOUT_TP:?rollout TP}"
export SKILL_DIR RUN_DIR MODEL_PATH TRAIN_FILE TEST_FILE DEVICES TP PP ROLLOUT_TP
mkdir -p "$RUN_DIR"
cd "$RUN_DIR"
bash "$SKILL_DIR/scripts/qwen3_8b_run_grpo.sh" --show-config > job.yaml
export PORT_EVIDENCE_DIR="$RUN_DIR/hits"
STEPS=2 bash "$SKILL_DIR/scripts/qwen3_8b_run_grpo.sh" --train 2>&1 | tee train.log
python3 "$SKILL_DIR/scripts/read_step.py" train.log --step 1 > step1.json
python3 "$SKILL_DIR/scripts/read_step.py" train.log --step 2 > step2.json
```

示例默认每个 prompt 采样两条。训练数据提供消息列表 prompt、data_source 及当前评分器读取的 ground_truth。先用固定正确/错误回答验证 reward 的提取规则，特别是 thinking 输出、格式与截断。核对 job.yaml 的 actor/ref strategy、Bridge、vLLM 插件、token 预算、KL 位置、每步保存和实际 checkpoint 格式。后端字段随分支演变；配置展开报未知键时查对应 dataclass 和实际 recipe。补完迁移需要运行两轮时使用同一作业及连续的 policy 版本。

## 首步验收的四个问题

1. **同题的回答是否得到不同分数？** 全局 reward 最大/最小可以来自不同 prompt。按采样前分配的 prompt UID 聚合，必要时跨 rank 汇总，并去掉调度 padding 引入的重复样本。在送入 actor 前导出这一批的实际奖励、有效 response mask 和逐 token advantage。导出用于 advantage 计算的最终标量 reward，训练使用的 KL 若单独作 loss 则单独记录。
2. **学习信号是否作用于有效 token？** 导出 position 对应的 response_mask 和 advantage。至少一个有组内分差的完整组，在有效 token 上存在非零 advantage。全组同分先查评分器和截断。仅在 padding 上非零先查 mask 与切片。某些组合对称抵消会使平均 policy loss 接近零，因此还需看梯度。
3. **优化器是否实际更新？** 查看 finite loss/grad、unscale 后的梯度、溢出和 skipped step、学习率以及 optimizer step。对 v0 和 v1 用同一导出路径/精度还原 HF 权重，选择有梯度的参数、首末层和 lm_head 分别比较。相同初始权重单独做一次空导出，排除导出转置、量化或重铸带来的差异。BF16 权重无变化时还应查 FP32 master 更新幅度、累积步和学习率。
4. **ref 是否仍是 v0？** 更新前后给 ref 同一条固定序列。ref 应继续匹配初始参考。若 ref 随 actor 一起变，查共享存储、offload 恢复和角色分派。

group_signal 的输入为每条回答一行 JSONL。下例是一组两条已对齐的样本，数字仅说明格式。group_id、sample_id 使用匿名批内编号。

```jsonl
{"group_id":"p0","sample_id":"a","reward":1,"response_mask":[1,1,0],"advantage":[0.7,0.7,0]}
{"group_id":"p0","sample_id":"b","reward":0,"response_mask":[1,0,0],"advantage":[-0.7,0,0]}
```

```bash
python3 "$SKILL_DIR/scripts/group_signal.py" "$RUN_DIR/batch.jsonl" --n 2
python3 "$SKILL_DIR/scripts/compare_update.py" "$INITIAL_HF" "$UPDATED_HF" \
  --key model.layers.0.self_attn.q_proj.weight --require-change
```

组检查报告同分组、有效信号组与被完全 mask 的样本数。参数比较报告发生变化的元素数及最大差。二者需与同一步的 optimizer 日志配对。若只有 KL 或 weight decay 导致权重变化，仍需补充策略梯度证据。训练保存的是分布式 checkpoint 时，使用目标分支配套 exporter，将同一全局步的全部分片导成单一 HF 版本再做比较。

## 第二轮如何排除旧权重

| 时点 | 采集内容 | 要回答的问题 |
| --- | --- | --- |
| 更新前 v0 | 固定 token 上 actor、ref、每个 rollout 副本的原始 log-prob | 是否从相同策略起步？ |
| 更新完成 v1 | 从 actor 保存的 v1 离线加载，产出相同 probe 的 v1 参考 | 哪个 token 能区分 v0 和 v1？ |
| 同步时 | 导出端全局层号、张量名、版本；接收端每个副本的 loader 确认和版本屏障 | 是否遗漏副本、PP stage 或某个 TP shard？ |
| 下一轮采样前 | 对每个 rollout 副本定向打分，记录其真实已加载版本 | 每个副本是否与离线 v1 一致？ref 是否维持 v0？ |

版本号应在 loader 完成写入及必要设备同步后提交。复核同步窗口内有无旧请求继续使用旧 KV cache。相同 token 的 v0 与 v1 差异若落在数值噪声内，先换有辨识力的探针或补充 rank 本地参数比对。复测时把离线 v1 和在线 v1 的真实 trace 交给 check_trace.py。刻意把旧概率配成 v1 标签也应在可辨识 token 上触发失败。仅有版本字符串或参数时间戳无法证明传输正确。异步模式应另外核对采样时的策略版本与训练端允许的滞后策略。

## 评审用状态

配置可展开、首步有学习信号、参数已更新、跨步同步通过是四项独立结论。两天可作为包含人工调试的实施安排。实际耗时按开始、首次复现、补丁通过、首步通过与跨步通过分别登记。

# 把失败追到真实 worker 的代码

## 先留下补丁前的证据

在目标镜像内分别记录 `python3 -m pip freeze`、各 editable checkout 的 `git rev-parse HEAD` 和 `git status --short`。用 traceback、`inspect.getsourcefile(type(instance))` 和 worker rank 找到实际实现。跨机时逐节点核对。启动新容器或全新的 Ray 作业以避免旧进程继续持有旧 module；使用既有集群时只重启本作业的 worker。

```bash
rg -n 'Qwen3ForCausalLM|class Qwen3Bridge|QKVMapping|GatedMLPMapping' "$BRIDGE_SRC"
rg -n 'rope_scaling|rope_parameters|yarn_mscale|yarn_original' "$BRIDGE_SRC" "$MCORE_SRC" "$MINDSPEED_SRC"
rg -n 'class Qwen3ForCausalLM|load_weights|QKVParallelLinear' "$VLLM_SRC"
rg -n 'update_weights|load_weights|is_ipc_supported' "$VERL_SRC" "$VLLM_ASCEND_SRC"
```

对最小失败样例给出唯一判定，例如“actor 第 0 层 TP rank 1 的 K 投影与 HF 对应切片不一致”，或“序列前 N 项 prefill 对齐，但第 N+1 个 decode token 的 position ID 重复”。保留实际错误；代码中已有某个注册项只说明它可能被找到。

## 根据首次偏差修改所属模块

| 首次失败位置 | 如何缩小范围 | 源码修改与回归检查 |
| --- | --- | --- |
| actor 构建 / provider | 打印架构分派和解析后配置，对照 HF 36 层、32Q/8KV、QK norm、非共享 head | 找到实际 bridge 的注册或 provider。字段语义匹配时复用已有模型，缺失的行为写到相应 layer spec；同时检查 ref 的构建路径。检查老模型和默认 RoPE 路径 |
| 权重映射 | 在加载前后按全局层号截取同一权重，对照模型契约；TP=1 对齐后测 TP=4，PP=2 核对 stage 1 的层号偏移 | 改命名映射、QKV/gate 合并或分片边界。反向导出也需对齐。一个独立参考用于比较 HF→worker，另做 HF→worker→HF 往返，覆盖漏映射和重复映射 |
| 前向或反向算子 | 保存失败层输入、dtype、position、mask 与上游梯度；先用相同设备 eager 基元对照融合实现 | 在实际 MindSpeed/训练实现中提供可切换 fallback 或修正 dispatch。保留 CUDA 路径，核对 BF16 下 FP32 累加和梯度 dtype。记录实际命中的实现 |
| YaRN 参数丢失 | HF 对比 provider、最终 Megatron config、实际 embedding 实例和 rollout config；逐层检查 factor、原始长度和幅度尺度 | 修复首次丢失字段的转换器；区分字段缺省、显式 null、合法的零值。保留 Transformers 在当前版本的 schema。不全局改默认 RoPE，补 plain 和 YaRN 两组测试 |
| prefill 正常、decode 偏离 | 比较 full-forward 最后一位与 KV cache 续写，分别测单请求、跨 cache block、两个不同长度的请求 | 修改实际推理模型或 Ascend attention backend 的 position/cache slot 传递；同一组输入验证 eager、所用图模式以及并发请求 reset |
| 更新只对 actor 生效 | 冻结一次更新，记录训练导出的 key/shape/version 和各 rollout 副本收到的版本；使用同一组固定 token 重算 | 修复打包、TP gather/scatter、loader 的 packed key 映射或版本屏障。对 v+1 的离线导出权重和在线 reload 的 rollout 做交叉对比 |

**具体例子：QKV 不是简单串接。** 若首次失败确实是目标 MCore loader 的分组布局，参考实现可以写作 `cat([w.reshape(8,-1,128,4096) for w in (q,k,v)], dim=1).reshape(6144,4096)`。每组的行块顺序为四个 Q、一个 K、一个 V。仅在确认 loader 需要这种格式后编辑对应转换器；vLLM 的 packed linear 有自己的 shard loader，不能照搬这段代码。运行探针成功时应记录当前实现通过，转向真实的首次失败。

**具体例子：YaRN 的零值。** 若旧逻辑使用 `cfg.get("mscale_all_dim") or default`，合法的 0.0 会被替换。在对应转换位置用显式的缺省判断，保留 0.0；复测原始字段缺省以及显式零值两种输入。此例是一种定位方法，发现实际命中该逻辑后再提交补丁。

## 证明修复参与了真实训练

1. 固定 checkout，在独立 worktree 修改生产源码和回归用例。先用旧版运行同一用例，保存失败值；只替换候选补丁，再次运行。若输入或镜像也变了，单独列出这项差异。
2. 在实际执行分支内调用 `record_hit(__file__, "类.方法", role, ...)`。例如，权重转换记录全局层号与本地 shape；缓存修复记录 decode 长度与位置；同步修复记录 policy 版本。对在线同步，在加载完成的分支传入 policy_version；探针按进程、角色、rank、符号和版本去重。记录匿名副本编号，等待所有副本报告同一版本后再对照固定 token。facts 只传必要的数值或版本标识，不传机器名、绝对路径、提示词或模型权重。将 `PORT_EVIDENCE_DIR` 透传到 actor 或 vLLM 子进程的环境，使用作业独立的共享目录。
3. 比较 worker 记录的文件哈希与补丁后的实际文件。补丁若涉及原生 op，还需记录加载的 .so 名称、构建版本、调度命中及 kernel 正确性结果。只改 Python 源码不会重新构建本地二进制。
4. 异常退出后保留首次错误，停止当前作业并收集日志。提供基线 commit 和独立的候选 commit；回退通过切回基线 worktree 或镜像完成。验收时将缓存或调试开关恢复到要交付的运行模式，再核对相同 fixture。

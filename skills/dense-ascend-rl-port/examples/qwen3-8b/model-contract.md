# 用真实发布物确认 8B 模型约定

公开配置为 36 层、hidden=4096、FFN=12288、32 个 Q 头、8 个 KV 头、显式 head_dim=128、词表 151936。embedding 与 lm_head 独立，须分别加载并导出。[官方 config.json](https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json)

| HF 张量族 | 每层形状 | 目标端核对 |
| --- | --- | --- |
| q_proj / k_proj / v_proj | [4096,4096] / [1024,4096] / [1024,4096] | fused QKV 为 [6144,4096]。每组 4 个 Q 头加 K、V 各 1 个头；TP=4 时每个 rank 含两组，形状 [1536,4096] |
| q_norm / k_norm | 各 [128] | 按头的最后一维做 RMSNorm；核对 eps、FP32 累加和与 RoPE 的先后次序 |
| o_proj | [4096,4096] | 核对行并行的输入分片与归约；正方形权重需用数值测试识别误转置 |
| gate_proj / up_proj / down_proj | 前两者 [12288,4096]，后者 [4096,12288] | 对照目标 FC1 的 gate/up 顺序与分片轴；核对 SiLU 门控 |
| embedding / lm_head | 各 [151936,4096] | 比较 vocab padding、tokenizer 索引；恢复时逐项检查 missing/unexpected keys |

### 普通 RoPE 与显式启用的 YaRN

一个显式启用 YaRN 的配置示例为 max_position_embeddings=131072，rope_theta=1000000，YaRN factor=4，original_max_position_embeddings=32768，beta_fast=32、beta_slow=1、mscale=1、mscale_all_dim=0。公开基线 config 则为 max_position_embeddings=40960、rope_scaling=null。保留输入配置，在独立目录保存对照；以 checkpoint 配置、而非目录名决定验收对象。

在 actor、ref、rollout 各导出一行**实例化后的**位置编码类、inv_freq 或等价频率、尺度、cache 限制和位置偏移。从当前分支的 Qwen3Bridge 及其父类跟踪 YaRN 分派。逐字段复核值是否传到了实际模块，尤其留意值为 0.0 的字段被真值判断或默认值覆盖。用少量显式位置（0、1、32767、32768、接近目标上限）比较 cos/sin 与旋转后的 Q/K。频率向量对齐只验证位置编码；若评审声称 128K 端到端可用，还要在所需资源上执行完整长上下文 prefill/decode 与 RL。

可直接用 `python3 "$SKILL_DIR/scripts/qwen3_8b_check_provider.py" "$MODEL_PATH"` 对比源码构造出的 provider 字段。脚本设置 load_weights=False，在模型并行初始化前执行，结果覆盖配置转换阶段。

运行 inspect_release.py 的 --qwen3-8b 模式会核对标准 HF 的 399 个参数名及各自形状，额外键留在报告中。只读取文件头即可定位缺层、错名和转置形状；同形状错序需继续做数值对照。

### 复核分片

在配套镜像运行 `OMP_NUM_THREADS=2 python3 "$SKILL_DIR/scripts/qwen3_8b_check_qkv.py" "$MODEL_PATH" --tp 4`。脚本逐层从真实分片读取 Q/K/V，用独立分组表达式构造候选，再与镜像内 Megatron Bridge 的融合结果按逻辑 TP 切片逐元素比较。直接拼接作为同形状负对照。36 层的理论检查数为 144；该探针以 CPU 张量运行。补丁若位于实际 loader，还须验证 worker 完成设备分片后的本地张量。

### 同形状错误怎样定位到具体行

对标准权重，Q 共 4096 行，K 和 V 各 1024 行。目标 Bridge 的第 g 个 KV 组占 768 行。组内前 512 行依次放 Q 的第 4g 至 4g+3 个头，再放 K 的第 g 个头 128 行，最后放 V 的第 g 个头 128 行。TP=4、每 rank 两组时，rank r 对应全局组 2r 和 2r+1。比如 rank 0 的本地第 512 行应是 K0 的第一行，整块串接会放入 Q4 的第一行。两种实现的融合矩阵都是 [6144,4096]，这一个坐标就足以构造能抓住错序的用例。

若实际 rank 参数与逻辑切片不同，沿加载器标出“取 HF 张量→合并或按 shard 加载→写入目标参数”的顺序，并检查 TP group 的 rank（全局 rank 不能直接用作切片编号）。若仅 PP 后半段错，记录 stage 局部第 0 层实际对应的全局层号；均分 PP=2 的无虚拟流水示例中为第 18 层。虚拟流水或非均分时直接取框架提供的层号映射。若 vLLM 按 q/k/v shard_id 分别加载，保留其 loader 约定，按逻辑头还原后比较。

### Dense FFN 和输出层的两个交叉验证

固定一个非对称输入 x，在 HF 参考上保留 gate_proj(x)、up_proj(x) 和 SiLU(gate)×up。目标 FC1 若将 gate/up 合并，先按该实现的分片顺序找回两路，再比较逐元素乘积和 down_proj 后输出。交换 gate 与 up 仍能加载并通过 shape 检查，但 SiLU 落在了错误的一路。行并行的 down_proj 要在 TP 归约之后对齐完整输出。

独立加载 embedding 与 lm_head，检查 tokenizer 最大有效 ID 与真实词表边界。如果后端为 TP 对齐补了词表行，按原始 vocab 截断或屏蔽填充行后对照 logits，检查全局 log_softmax 的分母。在导回 HF 时按实际 tie_word_embeddings 配置分别验证两个权重，防止导出器错误复用同一块参数。

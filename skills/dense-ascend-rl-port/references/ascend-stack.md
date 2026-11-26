# 昇腾 RL 环境：组件、边界与检查顺序

在计划给 Ray worker 使用的容器、Python 和环境变量下检查一遍。记录宿主机驱动/固件版本、产品型号、镜像 ID、容器启动参数和每个 editable 仓库的 commit。镜像的 tag 可以移动。若现有镜像组合不匹配，按目标 verl checkout 的 Ascend 安装脚本成套选择 CANN、torch、torch_npu、训练与推理依赖。[verl Ascend 安装说明](https://verl.readthedocs.io/en/latest/ascend_tutorial/en/get_start/install_guidance.html)

| 层 | 实际提供什么 | 怎么检查，失败先查哪里 |
| --- | --- | --- |
| 固件、宿主驱动、设备映射 | 可见 die、HBM、硬件状态、用户态驱动接口 | 宿主及容器分别运行 `npu-smi info`，按 Chip/Phy-ID 数逻辑设备，看占用进程和 HBM。宿主可见而容器不可见时先检查资源分配和 Ascend 容器运行时或设备挂载。CLI、管理设备与驱动库分别核实 |
| CANN runtime、算子包与编译工具 | ACL 运行时、芯片对应的算子实现、图编译与执行 | 记录实际生效的 CANN 路径，加载镜像指定的环境脚本。出现找不到 so 或算子时，分别查动态链接器、算子包、SoC、dtype 和输入格式。图模式独有的问题用同一输入对比 eager |
| ATB、可选加速扩展 | 特定推理路径的加速库；Triton-Ascend、MindSpeed-Ops、TransformerEngineNPU 各自提供部分实现 | 从目标分支实际 import 和算子选择日志确定依赖，核对 ABI 和 commit。ATB 按镜像入口的 C++ ABI 参数加载。某个融合 op 失败时先用等价参考实现复核，保留原模型的计算语义 |
| torch、torch_npu | PyTorch 设备注册、调度、autograd 和 NPU 算子 | 在同一个 Python 中做小张量计算、backward、synchronize；只列出包版本无法证明运行时加载成功。缺 `libascend_hal.so` 时检查宿主 driver/lib64/driver 的映射和搜索路径 |
| HCCL | tensor/pipeline/data parallel 所需集合通信和点对点通信 | 最小两 rank all-reduce，再按训练拓扑验证；单卡成功、多卡挂起时查 rank 与可见设备映射、网络接口、HCCL 实际报错 rank 和端口冲突。单机通过后再扩多机 |
| Megatron-Core、MindSpeed、MegatronAdaptor | 训练模型构造、并行切分、NPU patch、前反向 kernel | 查 worker 实际创建的 provider、layer spec 和 patch 加载顺序；区分基础矩阵算子、融合 attention 与分布式优化器。用相同 token 在实际 actor 上对齐 |
| Megatron-Bridge、MindSpeed-Bridge | HF 架构分派、参数名/布局和模型构造的昇腾适配；具体实现随分支变化 | 核实注册项、实际命中类、QKV 与 gate/up 映射；独立 import 的初始化顺序要与 worker 一致。loader 成功后对比首层输出 |
| vLLM、vLLM-Ascend | vLLM 提供模型注册、调度和权重 loader；Ascend 插件接入 NPU worker、attention、cache 与图执行 | 根据插件选择日志检查平台、模型类、prefill、decode。分别用静态 HF 权重和同步后的 actor 权重验证。要运行 IPC 检测的分支需在 worker 的 PATH 中找到 `npu-smi` |
| Ray、verl | 角色放置、资源池、模型生命周期、rollout→reward→update 与权重传递 | 对照 Ray 资源与分配的逻辑设备。driver 能列出设备时，还应检查 worker 自己的设备、rank、Ray 调度和 /dev/shm。涉及 IPC 时检查容器权限、共享内存和传输方式 |

### 最小探针

首次上机按下面顺序准备环境。安装时优先读取同一份 checkout 中 `scripts/install_vllm_mcore_npu.sh`、镜像的 Dockerfile/entrypoint 和本地 wheel/patch 清单，记录它们选择的版本。宿主已装的另一版 CANN 不应覆盖镜像内的工具链。

1. 在宿主确认设备与驱动，记录 `docker image inspect --format '{{.Id}} {{json .Config.Entrypoint}}' "$IMAGE"`。按调度分配把设备交给容器；A3 的卡数和进程可见逻辑设备数分别填写。
2. 优先复用镜像 entrypoint。自行覆盖入口时，按镜像设置加载 CANN、所需 IR 工具链和 ATB。将模型和数据只读挂载、实验目录可写挂载。Ray 任务按工作集配置共享内存。单机作业确认 Ray 连接到本作业的资源池，逐角色核对逻辑设备编号。
3. 在该容器核实 `command -v npu-smi`、`ldd "$(command -v npu-smi)"`、`python3 -m pip check`。记录第一个缺失的共享库或版本冲突，再用实际 import 和小算子判断是否影响当前路径。为 Python 包查 `module.__file__`，对 editable 仓库查 `git -C <repo> rev-parse HEAD`。
4. 逐级验证设备张量、HCCL、真实训练 worker、独立 rollout，最后接 verl。将两 rank 通信测试绑定到分配的设备；某一层失败时先保留首个异常和输入，其上层结果标为待测。

```bash
npu-smi info
command -v npu-smi python3
python3 -m pip freeze | grep -Ei 'torch|mindspeed|megatron|vllm|ray|verl|triton'
python3 - <<'PY'
import torch, torch_npu
print(torch.__version__, torch_npu.__version__, torch.npu.device_count())
x = torch.tensor([2.0], device="npu:0", requires_grad=True)
x.square().sum().backward()
torch.npu.synchronize()
assert x.grad.item() == 4
PY
```

分配到两个逻辑设备后，在目标容器或对应的 worker 作业环境运行以下探针。单设备先验证 autograd，再启动两个进程。双 rank 分别输入 1 和 2，两个进程均应输出 3。若 torchrun 连进程组都未建立，先查 rendezvous；若进程组已建且仅某个集合通信挂起，收集第一个报错的 rank，比较每个 rank 的通信调用次序和 tensor 形状。DP 组通过后仍应分别核对作业实际 TP/PP 分组和流水点对点传输。

```bash
python3 "$SKILL_DIR/scripts/hccl_probe.py"
torchrun --standalone --nproc-per-node=2 "$SKILL_DIR/scripts/hccl_probe.py"
```

### 从错误出现的位置决定改动

| 现象 | 先核对的两个事实 | 修复与复验 |
| --- | --- | --- |
| 导入 torch_npu 时动态库缺失，尚未创建模型 | 实际 Python 使用哪个 wheel、缺失库属于宿主驱动还是 CANN 用户态 | 校正驱动库映射、镜像入口或动态链接路径；重新启动干净进程，复测张量与反向。 |
| eager 前向通过，融合算子仅在某种 dtype/shape 失败 | 实际 SoC、算子包、kernel 注册键；对同一输入的 eager 输出/梯度 | 修正 dispatch 条件或实现等价 fallback，并测试 prefill/decode 的不同长度。 |
| standalone vLLM 可以生成，verl rollout 创建失败 | Ray 分配的设备与子进程看到的设备；worker 中能否执行后端所需的管理查询或加载 IPC 传输模块 | 按分配修正容器/worker 的运行环境；用同一个 worker 重跑初始化和权重更新。 |
| 补丁单测通过，真实作业仍报旧错误 | trainer 与子进程的 Python 来源、实际加载符号及其代码哈希；原生扩展是否重新构建 | 在真实执行分支记录一次命中。重新创建本作业 worker；原生 op 同时核验构建产物与实际调度。 |

每次更换组件组合，先从同一版本的 verl Ascend 安装说明、训练与推理后端的兼容要求选取组合。分别记下驱动/固件、CANN runtime/ops、torch/torch_npu、MindSpeed/Megatron/Bridge、vLLM/插件、Ray/verl 的版本，再按上表做最小功能测试。可选 backend 或图编译工具仅在实际执行路径用到时列入前置依赖。[verl 昇腾组件说明](https://verl.readthedocs.io/en/latest/ascend_tutorial/en/feature_support/ascend_backend_features.html)

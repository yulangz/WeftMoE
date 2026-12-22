# 框架接入

先按[安装与自动编译说明](usage.md)准备依赖，确保每个 worker 都能 import `weftmoe`，
并使用一致的 tune 表和编译环境。默认在首次准备 runtime 时自动编译；`WEFTMOE_TENSOR_EXTENSION` 仅用于显式固定已有扩展。adapter 归 WeftMoE；
RL 启动、调度、权重同步及共卡生命周期 hook 归 AReaL，不需要把 CUDA 实现复制进框架。

Hopper 多机冷启动建议先在每个节点执行[无 process-group 的 JIT 预热](usage.md#多机启动前预热)，参数与实际 worker 一致；否则命中缓存的节点可能在 collective 中等到首次编译超出框架设置的 timeout。不同 native 库的 session 无法共用，runtime 会明确警告并重新创建通信资源。

SM103 的跨机 FP8 GIN 路径仍待物理多机验证。试验时在所有 EP rank 设置 `WEFTMOE_EXPERIMENTAL_SM103_FP8_GIN=1`，默认关闭。

## Megatron

```python
from weftmoe.megatron import MegatronAdapter

# models：本 rank 的 Megatron model chunks，已初始化 EP group。
adapter = MegatronAdapter(models, max_tokens=max_local_moe_tokens, batch_invariant=True)
# 在模型权重加载完成后调用。
adapter.prepare()
# 之后使用原有 model forward/backward、DDP 和 optimizer。
# 共卡 offload 前：adapter.suspend()
# 整个引擎退出时：adapter.close()
```

WeftMoE 替换 `MoELayer` 的 routed experts。Megatron 仍负责路由、DDP 同步和参数更新。
多层共享固定的 expert 参数拼接缓冲区和通信 runtime。
`max_tokens` 应是 TP/CP 切分后本 rank 实际进入 MoE 的最大行数，不是全局序列总长。

要求 ETP=1、BF16、无 bias 的 SwiGLU；关闭 `overlap_param_gather` 和 shared-expert overlap。
当前 adapter 不支持 latent MoE、input-probability placement、激活 clamp/offset 或部分 MoE 重算。
支持整层 checkpoint：首次 `no_grad` FWD 不保存 X/GU，BWD 中重算 FWD 时才保存。

### 单机 Blackwell 训练

`MegatronAdapter` 按层判断是否能使用下列优化。显式构造参数优先于环境变量。
可通过 `adapter.path_counts` 查看 `shared_kernel`、`shared_serial`、`direct` 和 `ordinary` 的调用次数。

| 功能 | 默认行为 | 关闭方式 |
| --- | --- | --- |
| BF16 共享专家 | 将共享 FC1 和 FC2 调度到路由专家的前向核中，保留门控与独立的反向梯度 | `fuse_shared=False` 或 `WEFTMOE_SHARED_EXPERT=0` |
| 路由专家梯度累加 | 直接向 Megatron DDP 的 BF16 或 FP32 `main_grad` 加入本微批的 BF16 权重梯度 | `fuse_grad_add=False` 或 `WEFTMOE_GRAD_ADD=0` |
| 训练 EPLB | 关闭。所有 EP rank 显式调用 `adapter.enable_eplb()` 后才分配交换缓冲区 | `adapter.disable_eplb()` |

共享分支要求标准 `SharedExpertMLP`、与路由专家匹配的中间维和 BF16 权重。TP 大于 1 时需要 sequence parallel。
自定义共享模块、单独重算共享专家或不支持的布局沿用 Megatron 共享分支。路由专家可使用 BF16、block FP8 或 NVFP4。

梯度直加要求普通 Megatron-Core DDP 管理的独占参数和连续、互不重叠、16 字节对齐的梯度矩阵。
每步照常调用 `ddp.zero_grad_buffer()`，非末微批使用 `ddp.no_sync()`。直加后仍由 DDP post-hook 标记就绪。
部分求导、参数钩子、延迟计算权重梯度和不支持的梯度布局走普通 dW 路径。已释放的梯度存储必须先恢复。
请勿把同一参数用于额外的损失项或在 DDP hook 之前读取占位梯度。

对于 Ray 等每个训练进程只看到一张 GPU 的环境，单机多秩 EP 在首次分配对称显存前自动选择 NCCL，
保留已选的 NCCL 或 NVSHMEM 后端。多卡可见时默认沿用原后端。可用 `WEFTMOE_SYMM_BACKEND` 显式指定训练后端。
所有 EP rank 应使用一致配置，并确保 PyTorch 和 NCCL 支持所选后端。后端是进程级设置，首次使用后无法切换。
单秩、跨机和 SGLang 推理不触发此选择。

可选的 EPLB 交换策略要求单机 EP8、双 die 亲和、BF16 或 block FP8、PP=CP=1，支持 TP1 或 TP2/4/8 配合 sequence parallel。
可用 `controller = adapter.enable_eplb()` 按实际路由交换计算权重，或通过 `controller.attach_attention()` 使用路由回放预取。
每层每次前向消费外部或回放预取时，交换和副本策略都会在 EP 组执行一次 `all_reduce(MAX)`，
再用 `flag.item()` 将结果读回主机。这会等待调用流上此前提交的工作完成，可能减少预取与计算的重叠。
检查放在消费时，才能让所有秩在下一个集合通信前一致拒绝预取后版本、存储或绑定已变化的权重。
按当前路由即时规划和默认关闭 EPLB 的路径不执行这次主机同步。

梯度在 DDP 通知前归还原参数所在的 rank。使用外部优化器时，在写入权重前调用 `adapter.before_optimizer_step()`，
更新后调用 `adapter.weights_updated()`。实验性的 `policy="replica"` 只支持单机 EP8、TP1、常驻 BF16 权重，
需关闭梯度直加且不能绑定 FP32 master。

在已安装 Megatron-Core、Transformer Engine 的八卡 B300 上，可比较两个微批的普通 dW 和直加结果。

```bash
TEST_DDP=1 TEST_REFERENCE_ADAPTER=1 TEST_RECOMPUTE=1 TEST_SHARED=1 TEST_GRAD_ADD=1 \
TEST_EXPERTS=256 TEST_TOP_K=8 TEST_TOKENS=256 \
torchrun --standalone --nproc-per-node=8 tests/torchrun_megatron_adapter.py
```

分别追加 `TEST_GRAD_FALLBACK=1` 或 `TEST_EPLB=1` 可检查第二个微批回退或显式启用专家交换。
使用配套 AReaL 和 AWEX 时，加入 `TEST_STAGED_ADAMW=1 TEST_FP32_MASTER=1 TEST_AWEX_EXPORT=1`
可检查两轮 BF16 发布。测试以本地应答代替元数据服务，在独立进程中读取 CUDA IPC 导出。

在同一适配器上单独切换共享融合时，省略 `TEST_GRAD_ADD`。下面的命令先比较梯度直加与普通 dW，
再比较串行和融合共享专家的前反向。共享对照使用编译版 SwiGLU，要求输出、输入梯度和参数梯度逐位一致，
并检查两个分支均实际执行。非逐位对照中，同一适配器的相对 L2 误差上限为 2.5%，
只有 FP8 对原生 Megatron 的 BF16 参考使用量化误差阈值。

```bash
unset WEFTMOE_FP8 WEFTMOE_NVFP4 WEFTMOE_SHARED_EXPERT WEFTMOE_GRAD_ADD TEST_GRAD_ADD
for precision in fp8 nvfp4; do
  torchrun --standalone --nproc-per-node=8 tests/torchrun_lowp_gradient_add.py --precision "$precision"
  env "WEFTMOE_${precision^^}=1" TEST_DDP=1 TEST_REFERENCE_ADAPTER=1 TEST_RECOMPUTE=1 \
    TEST_SHARED=1 TEST_COMPILED_SWIGLU=1 TEST_TOKENS=256 \
    torchrun --standalone --nproc-per-node=8 tests/torchrun_megatron_adapter.py
done
```

### 精度与权重生命周期

设置 `WEFTMOE_FP8=1`（或 `MegatronAdapter(..., fp8=True)`）启用 routed experts 的
blockwise FP8 FWD/BWD，dW 返回 BF16；模型参数和优化器精度不变。
未绑定 master 时，默认每次 forward 从参数重新量化，避免 `.data` 更新绕过 Tensor version
后静默使用旧权重。未绑定时原生缓存只保留一个槽位，活跃 tape 单独保留所需版本。BF16/FP32 参数现量化不做主机有限性检查，不在每层或重算时读取 GPU
标量；非有限块通过 NaN scale 传播。导入的 FP8 权重仍检查字节和 scale，并同步一次。
当前优化器接入范围是 AdamW 和下述 AReaL GPU-staged AdamW/Muon。
`adapter.bind_optimizer(optimizer)` 只接受具有 step post hook 的 `torch.optim.AdamW`，
由 hook 自动失效缓存，从而在 micro-batch 和重算之间复用；checkpoint load 等 step 之外的
直接写入仍需调用 `adapter.weights_updated()`。
Megatron 的 `MegatronOptimizer` / `ChainedOptimizer` 包装器不支持此绑定，会明确抛出
`TypeError`；不会递归绑定其内部 optimizer，以免在完整 step 结束前发布部分权重。
AReaL GPU-staged AdamW 使用下面的 master 绑定；其他包装器保持每次 forward 异步现量化。
router 和共享专家保持原精度。

**SM103 双 die 亲和的权重显存。** 未绑定优化器 hook 或 master 时，每次前向重新放置 BF16 权重或量化 FP8/NVFP4 权重。SM103 的 FP8 前反向共用一份权重和 32×32 block scale。这样能读到 Megatron 对参数桶的原地更新，且每个待反向的 micro-batch 都保留其前向使用的权重。

对 BF16，若本 rank 某层的 routed expert 参数共 `W` 字节，该层有 `m` 个前向已完成、反向尚未完成的 micro-batch，则双域副本额外占 `m × W` 字节，加上原参数共 `(m + 1) × W` 字节。PP 1F1B 按本 stage 各层实际在途数累加；整层重算的首次 `no_grad` 前向不保留副本。生产训练建议用 `bind_fp32_masters`（支持的 AReaL GPU-staged AdamW/Muon）或 `bind_optimizer`（原生 PyTorch AdamW），让同一次参数更新内的 micro-batch 共用每层一份双域权重。

AReaL 的 staged [AdamW](https://github.com/areal-project/AReaL/pull/1891) 和
[Muon](https://github.com/areal-project/AReaL/pull/1892) 分别接入，在初始化后调用 `adapter.bind_fp32_masters(optimizer)`。
当前支持 expert DP=1、ETP=1：routed expert 的 BF16 GPU storage 释放，不保留 CPU BF16 副本；
Parameter 对象、DDP hooks 和 FP32 梯度 buffer 保留。每次更新直接在 optimizer compute stream
从 FP32 master 生成计算权重，跳过 BF16 写回，所有 micro-batch 和重算复用。SM90 FP8 保存 W 和 Wᵀ，SM103 FP8 共用 W，并为前反向分别打包尺度。
AdamW 要求开启 distributed optimizer 和 precision-aware optimizer。其 staging 分块保持
专家矩阵完整，单个矩阵必须能装入一个 staging slot；量化直接消费更新后的 GPU master，
不会再搬运一次 CPU master。仅含本地专家的 DDP 参数 buffer 整块释放，并跳过 expert DP=1
的参数 all-gather；dense 参数与梯度同步不变。checkpoint/close 按原尺寸恢复整个 buffer，
保留参数及 shard 视图；close 也恢复 AdamW 的 BF16 写回和参数同步。
绑定前 DDP 参数 buffer 必须完整驻留。staged optimizer 的 checkpoint 恢复须原地更新
CPU master；若替换了 master Tensor，恢复/重建 FP8 前会明确报错。
第一次 master 写入立即使旧版本和旧 tape 失效，未发布期间禁止新计算；原生写入也显式更新
Tensor version，直接持有旧 `PreparedFP8Weights` 的调用者同样会报错。更新必须发生在全部
反向完成后，不支持与旧版本计算并发覆写。引擎在完整 optimizer step 后调用 `adapter.weights_updated()`；发布会等待所有量化 writer
stream，再记录消费者等待的 ready event。`close()` 从 master 恢复普通 BF16 参数后解除绑定，
因此退出 adapter 后仍可读取模型 checkpoint。
`suspend()` 释放 FP8 缓存，不保留 CPU FP8 W/Wᵀ 备份；`release_bf16_weights()` 从
已有 CPU FP32 master 重建 GPU FP8 缓存。重建仅在恢复计算/传权阶段发生，micro-batch 间复用。
checkpoint 按需从 FP32 master 生成临时 BF16 参数。FP32 直接量化不承诺与经过 BF16
中间舍入的版本逐位相同；训练与 rollout 通过 AWEX 复用同一份 FP8 字节和 scale。
量化、搬运、传权与 runtime/graph 重建均计入端到端耗时。

BF16 Muon 共卡 offload 也会实际释放没有 DDP `param_data` 的参数。完整且独占 storage 的
本地专家直接释放 BF16 storage，以 CPU FP32 master 为权威来源，不做搬运和逐位比较，
也不保留 CPU BF16 备份。onload 保留原 Parameter/Storage identity，并从 master 恢复。
共享存储或没有完整本地 master 的参数使用原字节备份。释放前等待 optimizer 完成，
恢复前检查 master 身份和版本；checkpoint lease 先恢复权重，再允许修改 master。

正常热路径不逐层 CPU drain，也不 collective 确认每次分配成功。
notify 返回实际行数后申请训练缓存的同步边界仍然保留，并非全流程没有 CPU 等待。
`suspend()` 在共卡边界等待完成、检查不存在 live tape，并释放训练 workspace 和 expert 参数拼接缓冲区，
只保留 NCCL session；下一次训练按需重建 workspace。重建开销计入端到端运行时间。
分配异常向上传播；不能捕获后继续复用已中断的通信状态。

## SGLang

在每个 scheduler worker 创建模型前调用：

```python
from weftmoe.sglang import install
install(batch_invariant=True)
```

Megatron 和 SGLang adapter 都默认传入 `batch_invariant=True`。在 B300 上，BF16、NVFP4 和 blockwise FP8 的训练前向与 prefill 使用相同规则动态选择 M。所有 EP worker 使用相同设置。

只在启动父进程调用不足以覆盖 spawn 出来的 worker。当前接入的是 BF16 权重的 `FusedMoE`，
要求 `ep_size == tp_size`、expert TP=1，不直接接收 SGLang 的量化 checkpoint。
这里的 `tp_size` 是 SGLang 的进程组大小；开启 DP attention 后可形成 DP=EP 的布局。

独立服务可用仓库里的启动脚本，它在每个 scheduler worker 初始化模型前安装 adapter。下例使用本地 Qwen3.5-35B-A3B-Base，TP=EP=DP=8。

```bash
python tools/launch_sglang.py \
  --model-path /storage/models/Qwen__Qwen3.5-35B-A3B-Base \
  --tp-size 8 --ep-size 8 --dp-size 8 --enable-dp-attention \
  --disable-shared-experts-fusion --language-only
```

B300 默认尝试[双 die 亲和](blackwell.md#b300-双-die-亲和)，环境不支持时告警并关闭。其他架构默认静默关闭。actor 和 rollout 使用相同设置。若需关闭，在提交 AReaL SM100 配方前设置 `WEFTMOE_SM103_DIE_AFFINITY=0`。

Megatron 绑定 FP32 master 时和 SGLang 在 KV/Mamba 预算前都先由 runtime 协商 EP 组的权重布局。任一 rank 不支持时，全组使用普通布局，SGLang 不额外分配 BF16 双域副本。prefill 和 decode 共用权重地址，NVFP4 热更新沿用原布局。NVFP4 直传由 AWEX 写入接收区，在传输完成后发布到常驻权重。双 die FP8 使用临时规范行序的接收区，提交时将字节写入两侧常驻分片。

SGLang 将连续写入的 bucket 合并，在下次 eager 推理或 CUDA Graph 回放前刷新常驻权重。显式使用 `canonical_weights()` 时在外层上下文退出时发布，挂起期间的更新在恢复时发布。加载分片失败时，可修复对应分片后继续。

Worker 在 PyTorch 的 `torch.cuda.CUDAGraph.replay()` 入口检查权重是否已刷新。挂起或尚未完成的更新会阻止回放。

使用 BF16 传权时，普通 PyTorch `state_dict()` 在两种布局下都返回独立的常规布局专家权重，可以在恢复服务后保存。SGLang 的同步 `save_sharded_model` 和 `save_remote_model` 在保存期间直接读取常规布局的原存储，避免额外分配全模型的 GPU 权重副本。SGLang 权重更新接口、expert weight loader、PyTorch state dict 及配套 AReaL 的 AWEX 接收路径都使用这一机制。自行通过 `.data`、已缓存的指针或外部流读写 BF16 专家时，在 worker 的请求调度已暂停期间使用以下上下文；异步传输需在退出前完成提交。所有 rank 在恢复推理前完成更新。

```python
from weftmoe.sglang import canonical_weights

with canonical_weights():
    update_expert_parameters(model)
```

PyTorch 的 `load_state_dict` 在整个根模块加载成功后才提交专家权重。严格加载失败后，需要在原根模块上成功重载全部权重，包括普通层的参数和持久缓冲区。如果失败的是 `strict=False` 部分加载，可以在原根模块上重试该批次的全部键。只重试专家子模块会保留根模块的失败状态。健康模型仍支持部分加载。

如果 SGLang 批量更新抛异常或返回失败，后续 eager 推理或 CUDA Graph 回放会抛出异常。这是 worker 内的 fail-fast 保护。SGLang 0.5.20 的 scheduler 如果在事件循环中收到未捕获的异常，会向父进程发送 SIGQUIT，服务可能退出。应在更新前暂停生成并排空在途请求，所有 rank 确认更新或恢复成功后再开放请求。服务已退出时，需要从一致的权重重启。按原参数名集合重试 tensor/distributed 更新，或重新加载同一路径的完整磁盘 checkpoint，成功后可恢复服务。单独重试其中一个分片或导出权重都不会解除整批保护。

直接写入、IPC 等无法从调用参数确定覆盖范围的更新，失败后应在 worker 中用 `canonical_weights(recover=True)` 包住一次完整重载或回滚。显式指定 `canonical_weights(model, recover=True)` 时，model 需要包含之前加载失败的根模块。只有确认该范围内的专家和普通层都已恢复一致后才能正常退出。写入器返回失败状态时须抛出异常。恢复先前挂起的 worker 仍需调用 `resume()`。例如：

```python
with canonical_weights(recover=True):
    model.load_state_dict(last_good_state, strict=True)
```

SGLang 在计算 KV/Mamba 容量前预热推理工作区。B300 的 prefill 和 decode 共用一份工作区。FP8 在同一阶段完成量化、释放 BF16 专家 storage，并将持久显存计入 KV 预算。

单机 B300 的 `max_tokens` 限制每卡总输入，`decode_max_tokens` 单独规划短批直接寻址。BF16 和 NVFP4 共用常驻 ring。FP8 共用对称通信区和权重，激活及 scale 按所选 M 和协议申请临时张量，图捕获会固定各图的临时地址。3 GiB 预算仅覆盖单个本地工作区的两段激活 ring。

- SGLang 0.5.20 在 KV 分配前按配置估算上界。DP attention 按每个 worker 的请求池和图桶上限计算，TP 复制输入按 EP 数向上取整分片。计算时计入 eager 对齐、投机验证宽度、可变 draft 上限和分支扩展。没有显式请求数时用已知的图桶，二者均未知时保留流式协议。
- 捕获 decode 或 TARGET_VERIFY 时按图桶和实际每请求宽度选协议。DP 各卡可能回放不同桶时按整组图的最大行数决定。eager DP 读取已有的全组 CPU 行数，包含 padding。混合 prefill、无法确定全组阶段或行数、超出直接寻址容量时走流式路径。无需额外的逐层跨卡协商。
- Megatron 训练及重算将短批预留设为 0。训练 tape 和通信区仍按训练配置分配。


FP8 rollout 在初次加载后量化并释放该层 BF16 GPU storage。后续 AWEX 更新直接接收训练侧
FP8 权重字节（uint8 view）和 FP32 block scale，不恢复 BF16，不重新量化。
直传要求两端使用相同的 scale 网格。对形状为 `[E, N, K]` 的专家权重，SM103 接收 `[E, N/32, K/32]`，SM90 接收 `[E, N/128, K/128]`。AReaL 生成每个专家的 AWEX 元数据时应读取 `weight.scales.shape[-2:]`。SM90 actor 到 SM103 rollout 的原样直传不受支持。导入 128×128 block 的 checkpoint 时，使用 `prepare_fp8_weights` 展开 scale。
训练侧每次导出时调用 `master_weights.primary(parameter)` 读取已发布版本。双 die 布局会临时拼出该专家的连续 FP8 字节，scale 仍引用常驻存储。发送端按版本重新取值，只读使用，传输期间保持张量存活。AReaL 的 legacy colocate IPC 若枚举常驻存储，需遍历 `weight.tensors()`，其中包含两个分片和 scale。
AWEX 确定下一次完整覆盖权重时调用 `suspend(..., discard_fp8=True)`，只保留张量元数据，
不拷贝旧 FP8 到 CPU；接收时分配 GPU 空间，`commit_fp8_weights()` 后才允许推理。
普通 suspend/resume 需要继续使用旧权重，默认仍保存 CPU 副本，恢复时保留原版本号。
启用 TMS 时，初始专家 BF16 分配使用临时普通 CUDA pool，避免其释放后仍由 TMS 持久池
保留并在 onload 时重新占用显存。PyTorch 2.13 与分池版 TMS 使用其公开的 `disable()` 接口；PyTorch 2.9 使用兼容的分配池接口。
升级依赖时需重跑包含 TMS、权重更新和图重捕获的 8 卡生命周期测试。
重新捕获前重置 decode 的 dummy request、KV 和 Mamba 输入，避免使用上一批请求的索引。

`WEFTMOE_FP8=1` 可从 BF16 模型权重准备 FP8 专家缓存。SM103 的 prefill 和图回放共用 FP8 前向内核。suspend 会释放权重和 workspace 地址，因此即使 KV-only 恢复也必须重新捕获图；
完整更新走上面的 discard 路径，普通恢复保留原权重。日志单独输出
`WeftMoE decode graph recapture wall time`，不把它混入权重传输耗时。
AWEX 包和协议不变，兼容代码位于 AReaL 的 adapter 层。

- B300 上各 EP rank 的 prefill 和 decode 图回放共用前向调度。Hopper 按执行阶段选择内核。
- TP attention 输入先按行分片，结果按模型原有 TP 布局合并。
- DP attention 保持 DP-local 输入/输出，避免额外的 MoE all-gather/reduce-scatter；
  Qwen3.5 shared expert 在推理侧复制，AWEX 的 sharding 元数据必须与之匹配。

Hopper 的专用 decode 是机内协议，因此 rollout EP group 应留在单节点；训练 EP16 不要求 rollout 也使用跨机 EP16。
不能只设置 `AREAL_USE_WEFTMOE=1` 就让原版 `python -m sglang.launch_server` 自动安装 hook；
可使用下面已接入的 AReaL worker，或在自己的 worker 入口显式调用 `install()`。

BF16 共卡切换由 `suspend(model_runner)` / `resume(model_runner)` 管理：默认保留 decode 图，
B300 同时保留图引用的公共工作区。Hopper 释放独立的 prefill runtime。恢复时原址刷新双域 BF16 权重，保留的 decode 图可直接回放。
显存紧张可设 `WEFTMOE_SGLANG_KEEP_DECODE_GRAPHS=0`，代价是释放后需要重新准备图。
模型权重地址改变时不能继续回放旧图。最终退出使用 `close(model_runner)`。

## AReaL

[AReaL #1891](https://github.com/areal-project/AReaL/pull/1891) 提供 v1 共卡 Megatron、AWEX 和 SGLang 接入。
其 Megatron 引擎直接使用上述默认值。若需关闭某项优化，在 actor worker 的环境中设置对应变量。
使用 SGLang 0.5.20 时还需配套的 AWEX 版本支持和 cache flush 适配。推理端使用 Triton MoE runner，
关闭 SGLang 的 shared expert fusion，保持 AWEX 所需的共享专家布局。该设置不影响 Megatron 训练端融合。

| AReaL 位置 | 职责 |
| --- | --- |
| `areal/engine/megatron_engine.py` | 创建 adapter，按 TP×CP 估算容量，offload/退出时调用生命周期 hook |
| `areal/engine/awex/` | 权重交换、shared-expert 布局和共卡切换 |
| `areal/engine/awex/plugins/sglang_plugin.py` | 在 SGLang scheduler worker 安装 hook |
| `examples/weftmoe/` | DAPO 的 baseline、BF16 和 FP8 示例 |

SM103 的 actor 和 rollout 进程能导入同一份 WeftMoE 源码或 wheel，并具备[编译依赖](blackwell.md#安装)时，通常只需在各自的 `scheduling_spec[*].env_vars` 启用后端。无需安装源码包、预编译、指定配置表或设置 `WEFTMOE_TENSOR_EXTENSION`。

```yaml
AREAL_USE_WEFTMOE: "1"
```

如使用源码，启动前可把仓库根目录加入 `PYTHONPATH`，也可用 WeftMoE 的 `tools/with_weftmoe.py` 包裹原启动命令。为远端 worker 挂载同一路径，确认调度器保留所需环境变量。若调度器重建环境，请在两端显式传入完整 `PYTHONPATH`、工具链及库路径。将 Triton 缓存留在节点本地。AReaL v1 launcher 默认由 `AREAL_CACHE_DIR` 生成该路径，worker 的 `TRITON_CACHE_DIR` 可覆盖它。可选的共享缓存、命中日志和训练预热见[缓存与预热](blackwell.md#缓存与预热)。

[AReaL #1891 的启动脚本](https://github.com/areal-project/AReaL/blob/088ba9e4c4e50b80a827f9002dd61d31de54b430/examples/weftmoe/run.sh) 已允许扩展路径留空，默认调用 `examples/cpu_staged_offload/dapo-math_rl_cpu_staged.py`。准备好 AReaL、模型、数据及原训练环境后，可直接使用源码启动。

```bash
python /path/to/WeftMoE/tools/with_weftmoe.py bash /path/to/AReaL/examples/weftmoe/run.sh bf16
```

脚本将显式设置的 `WEFTMOE_ROOT`、`TORCH_EXTENSIONS_DIR` 和 `CUTLASS_INCLUDE_DIR` 传给两端，将共享专家、梯度直写和对称显存后端的覆盖项传给 actor。Hopper 配置见[使用说明](usage.md#hopper-安装与自动编译)。

使用双域 BF16 时，配套 AReaL adapter 通过 `canonical_weights` 上下文提交 AWEX 在线更新。

Hopper 可通过 `WEFTMOE_AUTOTUNE_TABLE`、`WEFTMOE_STATIC_RING_TOKENS` 和 `WEFTMOE_STATIC_RING_CONTRIBUTION_WINDOWS` 选择调优表及 ring 参数。显式固定库时才设置 `WEFTMOE_TENSOR_EXTENSION`。
运行 DeepEP baseline 时两侧都去掉 WeftMoE 开关，
Megatron 显式选择 Flex/DeepEP；两组保持模型、数据、并行策略和缓存口径一致。

早期 Muon 接入分支已通过的快速 RL 配置为 35B Base、DAPO-Math-17k、8K、actor TP2×DP4/EP8、
rollout TP8/EP8、Muon CPU-staged offload、整层重算、8 prompts ×4 samples、3 steps。
对应例程为 `examples/cpu_staged_offload/dapo-math_rl_cpu_staged.py`；
8K Muon 配置为同目录 `dapo-math_grpo_qwen3_5_122b_muon.yaml`，测试 35B 时覆盖
`actor.path` 并使用 35B native profile，不能仅按 YAML 文件名判断实际模型。

短测关闭 saver/recover 的 steps、epochs、secs 频率，`recover.mode=disabled`；
需要 W&B 时显式配置 online 和凭据，不把密钥写进仓库。RL 回归结果见 [Benchmark](benchmarks.md)。

# B300 融合 MoE

WeftMoE 在 B300（SM103）上支持 BF16、blockwise FP8 和 NVFP4 的 routed experts，前向、反向和推理沿用同一套 Tensor API。单机使用 NVLink，跨机使用 NCCL GIN。运行时按 CUDA compute capability 选择内核，驱动显示的设备名称可以是 L20D。

## 安装

准备 Linux、Python 3.10+、支持 SM103 的 PyTorch 和 Triton、CUDA 13 Toolkit（含 nvcc、开发头文件和驱动 stub）、支持 C++20 的宿主编译器、Ninja 和可加载的 `libcuda.so.1`。分布式训练还需要 NCCL，跨机需要匹配的 NCCL device 头文件。CUDA 13.4+ 的双 die 依赖见[亲和说明](#b300-双-die-亲和)。

每个 worker 都能读取源码时，可直接把仓库根目录放在 `PYTHONPATH`，或从任意目录使用以下启动器。请预先备好固定版本的 `third_party/cutlass/include`，也可用 `CUTLASS_INCLUDE_DIR` 指向已有的兼容 include 目录。启动器和运行时均不会下载依赖、安装包或改写共享 Python 环境。

```bash
export CUDA_HOME=/usr/local/cuda-13.4
python /path/to/WeftMoE/tools/with_weftmoe.py python train.py
```

启动器仅修改子进程的搜索路径和未指定的 `TRITON_CACHE_DIR`。也可以使用已经构建好的 wheel，其中包含 CUDA 源码、CUTLASS 头文件和内置表。任一方式都需保留本地工具链和头文件，运行时会使用它们识别匹配的缓存。

选择本地安装时，在已备齐构建依赖和 CUTLASS 子模块的仓库根目录执行 `python -m pip install --no-index --no-deps --no-build-isolation .`。

## 缓存与预热

- 首次使用时按当前形状和配置查询 host 扩展与 cubin。命中时直接加载，缺失或校验失败时按需构建。没有匹配表项就使用动态调度和默认流水。运行时不搜索、不计时。设置 `WEFTMOE_CACHE_LOG=1` 可在 rank 0 查看缓存路径及选型来源。
- 默认二进制目录为 Python 临时目录下的 `weftmoe-<uid>/blackwell`，请让 `TMPDIR` 指向节点本地、可执行的文件系统。指定 `WEFTMOE_ROOT` 后，二进制存入 `$WEFTMOE_ROOT/blackwell`。调优表位于 `$WEFTMOE_ROOT`，未指定时仍在 `~/.cache/weftmoe`。
- 已预热的 `WEFTMOE_ROOT` 可以只读挂载。命中时只读取并校验二进制和 `.json`，无需写入或打开锁。缺失或校验失败时仍需可写目录。新发布的文件遵循构建者的 umask 和目录默认 ACL。跨用户读取时需授予目录遍历和文件读取权限，旧的 `0600` 文件需调整权限或在新目录重新预热。
- 构建在独立临时目录进行。未命中时每个键使用内核管理的 `flock`，持锁复查后才构建。先在目标目录原子替换文件，再发布长度及 SHA-256。进程退出会释放锁。残留的 `.lock` 是锁载体，请勿删除。等锁超过 15 分钟会报错。旧版同特化 cubin 可在设备加载时经驱动校验复用。缺少兼容性记录的旧 Torch 扩展会重新构建一次。
- 仅在可信、支持跨客户端排他锁和同目录原子重命名的共享文件系统上设置公共 `WEFTMOE_ROOT`。统一各节点的工具链、调优表和选项。若无法确认挂载语义，保留节点本地二进制，单独分发调优表。Triton 独立管理自身缓存，请在导入框架前将 `TRITON_CACHE_DIR` 设在节点本地，避免并发替换中间文件导致共享挂载上的 stale file handle。
- 可选的离线预热只编译 SM103 单机训练的 host、重算前向、保存激活的前向和反向 cubin。无需模型、GPU 或 process group。每个节点使用与 worker 相同的依赖、容量、精度、亲和开关和特化参数。示例按 148 SM、EP8、每秩 8192 个 token、融合激活和 FP32 梯度直写准备。

```bash
WEFTMOE_CACHE_LOG=1 python -m weftmoe.prewarm --hidden 2048 --intermediate 512 \
  --experts 256 --top-k 8 --ep 8 --capacity 8192 --tokens 8192 --precision bf16 --shared fused
```

`--tokens` 可传多项。`--shared none|silu|fused|te` 对应不融合、独立 SiLU、融合激活和 TE 激活，`--no-grad-add` 选择普通 dW。预热不探测实际驱动是否支持双 die。若 worker 回退到普通布局，用 `WEFTMOE_SM103_DIE_AFFINITY=0` 准备该布局。其他特化、量化和亲和辅助扩展、GIN、Triton 仍按需构建。多机首次运行请为框架的 collective 留足编译时间。

## 中间维度

BF16 和 NVFP4 的路由专家支持中间维度 I 为 128 的倍数，当前范围为 128 到 16384。16384 是本次保守开放的上限。I 超过 4096 时，训练梯度交换区偏移 `2 × I × hidden` 还需小于 2³¹。hidden 仍须为 256 的倍数，超过 4096 时须为 512 的倍数。NVFP4 仅在 I 为 256 的倍数时选择 K256 和支持共享专家融合，其他可用形状走 K128。BF16 仍使用 K64。EP 形状、路由索引、调度计数器、TMA 对齐、共享内存与可用显存等限制仍适用。多机的 4096 token 切分阈值独立于 I。

FC1 每 128 列发布一位。编译器按实际的 `2I / 128` 个 N 块计算每个物理 ring 槽所需的 64 位字数，即 `ceil(I / 4096)`。原有信号区按该步长复用，既有张量偏移保持不变。I 不超过 4096 时仍走单字路径。较宽时，FC2 随 K 块切换所等的字，仅检查需要的位。未使用的尾位不参与等待。FP8 保持原路径，I 大于 4096 时使用整块完成计数。

在已准备好上述工具链和驱动库的 CPU 节点，可运行 `python -m pytest -q tests/test_sm103_ring.py` 核对布局与并发。用 `python -m weftmoe.prewarm --hidden 2048 --intermediate 4224 --experts 256 --top-k 8 --tokens 8192 --precision nvfp4 --shared none` 离线编译两字位图的训练特化。

以下 GPU 对照需要单机 8 张 SM103，须预先具备完整运行环境。对每个宽度检查完整 decode 与小 ring 推理，比较两种训练布局的输出和四个梯度，另用显式量化或 BF16 参考核对输出及末尾 128 列的贡献。

```bash
for affinity in 0 1; do
  WEFTMOE_SM103_DIE_AFFINITY="$affinity" python tools/with_weftmoe.py \
    torchrun --standalone --nproc-per-node=8 tests/torchrun_sm103_readiness.py
done
```

## 多机通信

多机要求各节点使用相同数量的 GPU，EP rank 按节点连续排列。在初始化 NCCL 进程组前配置 HCA 和 GIN。仓库的启动脚本支持本次实测的每 GPU 双 400G RoCE 拓扑。其他集群按实际 HCA 名称和 GIN 后端配置。[网络配置与端口验证](benchmarks-sm100.md#每卡双路-400g-roce)

三种精度共用 NCCL GIN 传输。默认配置下，BF16/NVFP4 在每卡容量达到 4096 时，按容量的一半向上取整切分输入，两段各用一个缓冲区，第二段 dispatch 可与第一段专家计算重叠。FP8 使用单窗口。每个窗口按实际字节数向对端发送数据，最多分给 16 个 GIN context。

默认配置按有效路由槽回传前向输出、反向 dX 和 dGate。源 rank 按专家顺序用 FP32 累加输出或 dX，并将 dGate 写回原槽位。三种精度的 BWD 均在调用 stream 上启动一个融合 kernel。通信 warpgroup 负责 dY dispatch，并在 dX 槽位就绪后完成 GIN 回传与源端归约，计算 warp 同时处理 dW。双窗口在同一 kernel 内合并专家行，dW 保持一次 K 归约。

训练时可在 `TensorRuntime` 中显式指定 `gin_policy="ordered"` 开启单窗口保序预合并，NVFP4 还可用 `gin_policy="balanced"` 启用机内整专家重配。详见[适用形状、舍入规则与多机验证](ordered-gin.md)。

## 调用

假设每个进程已选好本地 GPU，创建了 NCCL 专家并行组 `ep_group`。每个 rank 提供本地 BF16 输入 `x[T,H]`、全局专家编号 `routes[T,K]`（int32）、权重 `gates[T,K]`（FP32），以及本地 BF16 专家参数 `w1[E/EP,2I,H]`、`w2[E/EP,H,I]`。下面以 Qwen35B 的专家形状为例，容量按每个 rank 的最大 token 数设置。

```python
from weftmoe.runtime import TensorRuntime, moe

config = dict(group=ep_group, experts=256, top_k=8, hidden=2048, intermediate=512,
              max_tokens=8192, max_rows=8192 * ep_group.size() * 8, batch_invariant=True)
train = TensorRuntime(**config, training=True, precision="bf16")
weights = train.prepare_training_weights(w1, w2)
y = moe(train, x, routes, gates, w1, w2, prepared_weights=weights)
y.float().square().mean().backward()  # 需梯度的输入和参数须已设置 requires_grad
train.close()  # 各 rank 在最后一次反向后共同关闭

from weftmoe.blackwell import prepare_bf16_weights

infer = TensorRuntime(**config, training=False, precision="bf16")
y = infer.inference(0, x, routes, gates, *prepare_bf16_weights(w1, w2))
infer.close()
```

FP8 使用 E4M3FN，激活按 1×32、权重按 32×32 量化，尺度向上取到 2 的整数次幂。API 使用 FP32 尺度，GEMM 使用 UE8M0。权重更新时一次准备前反向所需的尺度，两者共用一份权重。FC1 在 TMA 加载时配对 gate/up。dGrad 使用二维 TMA，按 FC1、FC2 的固定分界直接计算段内行号。

训练时，源端将 X 和 dY 沿通道量化，连同尺度发给专家。前向保存 FC1 收到的行向 X，反向在专家端沿 token 重量化 Xᵀ 和 dYᵀ，分别供 dW1、dW2 使用。NVFP4 在专家端从原始 BF16 dY 独立量化两个方向。

FP8 训练前向和 prefill 默认按预计的每专家 token 数选 M，达到 256 时选 M256，小批量可选 16、32、64、128、192、240。FP8 dGrad 默认 M128/K128、四级流水。三种精度的 16-warp 反向主 kernel 先预热 FC2 dGrad，再交错领取 FC2、FC1 dGrad，随后领取 dW2、dW1。通信可与 dW 重叠。

FP8 的 dW2、dW1 分别沿 H、2I 分块。若 H 是 256 的倍数，两者都能整分，编译时选择 M256/K128、四级流水。每个双 CTA cluster 排空本地 dGrad 后，在同一 kernel 内复用操作数和输出缓冲区，使用独立的 dW 屏障。通信 warp 不参与切换。此时训练配置的 `backward_k` 和 `backward_stages` 只控制 dGrad。若 H 只能按 128 整分，dW 与 dGrad 共用 M128 流水和配置。

```python
train = TensorRuntime(**config, training=True, precision="fp8")
weights = train.prepare_training_weights(w1, w2)
y = moe(train, x, routes, gates, w1, w2, prepared_weights=weights)
y.float().square().mean().backward()
train.close()
```

推理使用 `training=False, precision="fp8"` 的 runtime，调用 `forward_fp8(x, routes, gates, weights, retain_backward_state=False).output`。权重放置遵循下文的[双 die 亲和开关](#b300-双-die-亲和)。[三种精度的训练性能](benchmarks-sm100.md#ep8-每卡-128k-训练的双-die-亲和)

NVFP4 训练只需改为 `precision="nvfp4"`。两次前向与四次反向 GEMM 均使用 E2M1 操作数，每 16 个值共享一个 E4M3 块尺度。源端 X 由 16 个 warp 沿通道量化。训练前向的 dispatch 将行向 X 直接写入专家端保存区，FC1 从同一地址加载。反向在专家端按 16 个 token 重量化生成 dW1 所需的 Xᵀ，分工与 FP8 相同。两种方向都使用 E4M3 的完整尾数。Xᵀ 的非零块使用的最小尺度为 2⁻⁹。对外的激活和专家参数梯度为 BF16，gate 梯度为 FP32。从 `weftmoe.nvfp4` 导入 `NVFP4Scales` 后，可用 `nvfp4_scales=NVFP4Scales(x=..., w1=..., intermediate=..., w2=..., dy=..., dgate_up=...)` 配置，所有 EP rank 使用相同的有限正数。NVFP4 推理可在加载层时预打包权重，跨 batch 复用，权重更新后重新打包。

```python
from weftmoe.nvfp4 import prepare_nvfp4_weights

infer = TensorRuntime(**config, training=False, precision="nvfp4")
weights = prepare_nvfp4_weights(w1, w2, weight_scales=(1/64, 1/64))
y = infer.inference_nvfp4(0, x, routes, gates, weights, x_scale=1/32, intermediate_scale=1/512)
infer.close()
```

默认层级因子来自 benchmark。创建 NVFP4 训练 runtime 时，若省略 `nvfp4_scales`，EP 组的 rank 0 会记录一条警告。训练时应按实际模型、loss 归一化和梯度缩放方式标定，包括反向的 dY 和 dGateUp。初次量化将 `amax / (6s)` 舍入到 E4M3，其中 `s` 为层级因子。块最大绝对值 `amax ≤ 6s × 2⁻¹⁰` 时，块尺度舍入为零。

| 操作数 | 默认 s | 整块清零阈值 | 幅值上限 |
| --- | ---: | ---: | ---: |
| X、dY | 1/32 | 0.0001831 | 84 |
| w1、w2 | 1/64 | 0.00009155 | 42 |
| intermediate、dGateUp | 1/512 | 0.00001144 | 5.25 |

可用 `from weftmoe.nvfp4 import nvfp4_block_stats` 离线检查有限值样本。按对应 GEMM 的 K 维放在最后一维，调用 `nvfp4_block_stats(dy, scales.dy)` 或 `nvfp4_block_stats(x, scales.x, operand="x")`。`nonzero_to_zero` 统计非零输入的块尺度舍入为零的次数，`subnormal_scale` 和 `above_range` 分别统计次正规尺度和幅值越界的块数。该检查按需运行。

训练 tape 按本 rank 的实际接收行数和专家对齐填充后分配。Blackwell 的 `forward_async` 在确定 tape 大小时会读取一次 GPU 计数，CPU 可能等待之前排队的工作。NVFP4 训练用一次量化同时生成 W 和 Wᵀ，各自沿 GEMM 的 K 轴计算块尺度。每次参数更新后调用一次 `packed = runtime.prepare_training_weights(w1, w2)`，同一版本的 microbatch 和重算都可复用 `*packed`。关闭 die 亲和时也可直接传 BF16 参数，此时保存反向状态的前向会打包两份权重，反向直接读 tape 中的 Wᵀ。推理只需前向权重。

单机 BF16 和 NVFP4 训练共用一个 persistent 反向 kernel。每个 CTA 使用 16 个 warp。warp 0–3 收发 dY 并在源 rank 按固定顺序归约 top-k，4–5 加载 GEMM 操作数，6–7 在主 CTA 发起 MMA 和分派 tile，8–15 按 M 维平分 epilogue。全卡领完交错的 FC2/FC1 dGrad tile 后依次领取 dW2、dW1。FC1 epilogue 直接回写源 rank 的梯度槽，combine 可与 dW 重叠。

BF16 的 dGrad 和 dW 都使用 M256/K64 和两个累加槽。dGrad 使用四级流水。每个 CTA 完成 dY 收集和 dX 写回后，加载 warp 可以将这两块暂存区和原操作数区一起复用于五级 dW 流水。切换时操作数使用独立的屏障，TMEM 累加槽的迭代计数延续。通信 warp 仍可与 dW 并行执行 combine。

三种精度的 dW 都按专家检查输入就绪。每个加载 warp 的 lane 分摊该 tile 所需的 128-token 面板，检查完所有面板后一起同步，再执行异步可见性 fence，随后进入连续 TMA 加载。需要等待的输入只依赖先前已领取的 dGrad 任务或独立转换。BF16 的 X 已由前向保存，可直接读取。

融合反向与前向共用 SwiGLU 计算。NVFP4 和 FP8 从 FP32 重建值直接沿 token 维量化 U 供 dW2 使用，dGateUp 先舍入到 BF16，再沿两个方向量化。

### Batch invariance 与 autotune

`batch_invariant=True` 默认开启。在相同硬件、内核版本、精度、专家权重和量化因子下，保证两点。

- **跨 EP 前向**：同一 token 的输入、路由和 gate 相同，训练与推理的输出逐位一致。token 可以换位置，也可以和不同的 token 组成 batch。
- **同 EP 反向**：固定整批输入、路由、gate 和上游梯度，重跑得到的 dX、dGate、dW1、dW2 逐位一致。

BF16、NVFP4 和 FP8 在开关的两种设置下均按本次调用选择 M。单机根据本地 token 数估算每个专家的负载，多机按提交给节点内核的窗口行数估算。两次前向 GEMM 的 N 均为 128，BF16 的 K 为 64，FP8 默认流水 K 为 128，NVFP4 在 I 可被 256 整除时用 K256，其余支持的形状用 K128。B300 无需预报负载。

单机 FP8 训练可离线搜索前向 M、前后向流水 K（128 或 256）与反向流水级数。N 为每 CTA 128 列，反向 M 为 128。K256 共用一次 stage 就绪和释放通知，按原顺序执行两个 K128 面板。搜索比较整层输出和四个梯度的位模式，在独立路由上复测入围配置，最后在同一批路由上交替运行候选与默认配置。配对周期收益的中位数达到 1% 时采用候选。

```bash
python tools/autotune.py --arch sm100 --precision fp8 --model qwen35b --gpus-per-node 8 --tokens 131072
```

默认写入 WeftMoE 缓存内的 `sm103-fp8-training.json`。训练按硬件、内核版本、模型形状、EP、die 亲和以及本 rank 的精确 token 数查表，未命中时使用动态 M 和默认流水。自定义路径可通过调优时的 `--table` 和训练时的 `WEFTMOE_SM103_FP8_PROFILE` 指定。

### 单机 training / prefill 的静态调度

BF16 和 NVFP4 在没有匹配配置时动态领取 FC1、FC2 tile。静态调度给每对 CTA 分配固定步长的任务序列，每个窗口先排 FC1、再排 FC2。窗口以 M block 计数，上限取本次工作区的 ring 深度。两种调度共用 M/N/K 选择、路由和累加顺序。

单机 B300 上可用以下命令分别为训练前向与 prefill 选窗口。两者使用同一权重布局，训练计时包括写出反向所需的中间结果。

```bash
WEFTMOE_SM103_DIE_AFFINITY=0 torchrun --standalone --nproc-per-node=8 tools/autotune_sm103_forward.py \
  --model qwen35b --precision bf16 --capacity 20480 --tokens 512 1024 2048 8192 20480 \
  --waves 16 32 48 64
```

在相同路由上交错测量动态和静态候选，用独立路由复测动态与最快的静态候选。静态 p50 至少降低 1.5% 时写入该窗口，否则写入 0。创建 runtime 时读取配置，按模型形状、精度、EP、SM 数、ring 大小、是否保存反向状态和每卡 token 数精确匹配。未命中时使用动态调度。也可用 `WEFTMOE_SM103_FORWARD_WAVE_BLOCKS=32` 强制静态窗口，设为 `0` 强制动态。

调优命令把通过验证的结果原子合并至 `sm103-forward.json`。采用相同缓存根和亲和设置的下一个 runtime 会自动读取，已创建的 runtime 与图保持原配置。单机、关闭 die 亲和的纯路由路径优先采用离线结果，缺项再精确匹配仓库的 `configs/profiles/sm103_forward.json`。旧数据中的 ring 容量可能不同，不使用邻近值。共享专家融合及多节点路径不自动套用纯路由表。双 die 亲和始终使用动态调度。

内置表仅含 SM103、148 SM、EP8、256 专家、保存激活的前向。下表按当前单机训练布局、默认 3 GiB 环形缓冲预算和每秩 8192 行展示实际命中范围。表项为 0 表示验证后选用动态调度。旧 ring 大于当前容量上限的条目仍保留，需用当前布局重新调优才能得到可用配置。

| H / I / top-k | 表中 ring | BF16 | NVFP4 |
| --- | --- | --- | --- |
| 2048 / 512 / 8 | 693120 | 上限 627840，未命中 | 容量 21061–21120 命中 16 |
| 3072 / 1024 / 8 | 460800 | 上限 391680，未命中 | 容量 21064–21153 命中 0 |
| 4096 / 2048 / 6 | 3840 | 容量 8192 时命中 0 | 容量 8192 时命中 0 |

用 `--output PATH` 可指定发布目标。设置 `WEFTMOE_SM103_FORWARD_PROFILE=PATH` 后只读取指定表，缺表或缺项使用动态调度。显式窗口宽度优先于表。见[分模型性能](benchmarks-sm100.md#单机-ep8-training--prefill-前向调度)。

### 前向 ring 容量和有界交错调度

B300 每个本地工作区的两个激活 ring **合计最多 3 GiB**，包括 FC1 输入、FC2 输入、配套 scale，以及 BF16/NVFP4 随槽存放的路由权重。输入区、源索引、通信 mailbox、就绪信号和训练 tape 另计。FP8 保存反向状态时按实际路由分配完整激活。长序列的总显存仍会增长。

容量取常规交错调度的在途块数估计与短批最坏路由需求的较大值，再按预算向下限制。在途块数按逻辑输入上限 `max_tokens` 估算。短批容量单独使用每卡的 `decode_max_tokens`，训练取零。令 `S = decode_max_tokens × 本地 EP 数 × top_k`，`a = min(S, 本地专家数)`。允许重复专家 ID 时，最坏情况需要 `a + (S - a) // M` 块，因为每位非空专家的第一块只需要一条路由，额外一块需要再增加 M 条。BF16/NVFP4 的不同 M 共用 1920 行对齐的 ring。FP8 按实际 M 单独计算，计入每块 scale 行向上对齐到 128 的开销。

预留行数和循环使用的行数可以不同。短批直接寻址可用全部预留空间。流式路径只在在途块数估计对应的前缀内循环，避免为满足短批最坏路由而拉长长批的复用距离。物理布局、scale 步长和 mailbox 地址保持不变。

若预算截断了常规容量，且本卡实际收到的 M 块数超过物理槽数 R，动态调度器使用 `BOUNDED_INTERLEAVED`。每个调度域先发 L 块 FC1，再逐块发 FC1(i+L) 和 FC2(i)，最后排空 L 块 FC2。L 取较小阶段约四波的块数，最多为 `R // 2`。这样 FC2(i) 的领取顺序早于 FC1(i+R)。跨域完成次序仍由原有的槽释放计数和 panel 就绪信号保证，BF16/NVFP4 在绕回时还会先检查上一代 FC2 已释放，再读复用的奇偶 mask。BF16、NVFP4 和 FP8 的有界双域交错调度仅在对端剩下的任务全是 FC2 时允许跨域领取，防止同一 CTA 对把 FC1 排在依赖它的 FC2 后面。显式静态窗口仍受 ring 深度限制。

### 单机推理

B300 的 BF16、FP8 和 NVFP4 使用同一套 prefill/decode 调度。按最大的每卡输入 token 数设置 `max_tokens`，各个 CUDA Graph bucket 在捕获前预热一次。`decode_only=True` 在 SM103 上也走普通推理路径。

单机推理的 dispatch 协议必须在 EP 组内一致。显式传入 `decode_max_tokens` 时，runtime 默认使用流式协议。在 `with runtime.decode_batch(max_local_rows):` 内，各 rank 要传入**同一个**每卡行数上界，包含 CUDA Graph 的填充行。若每一种候选 M 都能容纳该上界下的最坏路由，且上界不超过申请值，使用短批源目录和直接行寻址。否则在同一工作区循环复用。实际输入仍受 `max_tokens` 限制。捕获和预热要使用相同的协议，图回放沿用捕获时的选择。

例如配置 `max_tokens=8192, decode_max_tokens=640` 后，即使本卡只有一行，只要有一个 rank 需要 641 行，所有 rank 都要按 641 或更大的上界选择流式协议。无法确认上界时传入 0。单独使用 `TensorRuntime` 且省略该参数时，仅对 `max_tokens <= 512` 的推理工作区自动尝试直接寻址。

combine 按本卡实际 token 数和隐藏宽度 H 独立选择。H 是 256 的倍数时，1–64 行每行最多 16 个 warp，65–128 行最多 8 个，均不超过 `H // 256`。每个 warp 检查一次 owner 就绪状态，按组数跨步归并 256 列条带，各列的 FP32 累加顺序不变。其他形状沿用原归并。该规则对 BF16、FP8 和 NVFP4 相同，保存训练状态的前向及反向沿用原归并。

单机 SM103 的 BF16 和 NVFP4 推理可在模型加载或更新时准备权重，prefill 和 decode 共用同一份。

```python
from weftmoe.blackwell import prepare_bf16_weights

w1_ready, w2_ready = prepare_bf16_weights(w1, w2)
y_prefill = bf16_runtime.inference(0, x_prefill, ids_prefill, gates_prefill, w1_ready, w2_ready)
y_decode = bf16_runtime.inference(0, x_decode, ids_decode, gates_decode, w1_ready, w2_ready)
```

```python
from weftmoe.nvfp4 import prepare_nvfp4_weights

weights = prepare_nvfp4_weights(w1, w2)
y_prefill = nvfp4_runtime.inference_nvfp4(0, x_prefill, ids_prefill, gates_prefill, weights)
y_decode = nvfp4_runtime.inference_nvfp4(0, x_decode, ids_decode, gates_decode, weights)
```

启用亲和放置时，BF16 的准备函数把每个专家的行分到两个域。NVFP4 默认跟随同一开关，在准备阶段将量化结果直接写入两个域。更新原参数后需要刷新推理快照。旧的三参数 `NVFP4Weights` 消息会在导入时将 FC1 恢复为普通行序；直接封装新行序的量化张量时传 `canonical_rows=True`。

## 性能

[EP8 反向调度对比](benchmarks-sm100.md#单机-ep8-反向调度) · [EP8 上 decode 与 training 的延迟对照](benchmarks-sm100.md#单机-ep8-decode-专用-kernel) · [各模型 EP8 / EP16 延迟](benchmarks-sm100.md#各模型实测) · [测试环境与复现命令](benchmarks-sm100.md)

## B300 双 die 亲和

默认仅在 SM103 上尝试开启。其他架构默认静默使用普通布局，显式设置 `WEFTMOE_SM103_DIE_AFFINITY=1` 请求开启时才会提示不支持。设置 `0` 可跳过探测并使用普通权重布局。其他值会报错。三种精度使用同一套检查。

- GPU 的计算能力为 SM103。当前进程实际加载的 `libcuda.so.1` 须支持 [CUDA locality domain](https://docs.nvidia.com/cuda/archive/13.4.3/cuda-programming-guide/04-special-topics/locality-domains.html) 内存池和指针归属查询。仅升级 `nvcc` 无法替换已加载的驱动库。
- `CUDA_HOME` 指向带 13.4 及以上头文件和 nvcc 的 Toolkit。首次构建需要能编译 PyTorch CUDA 扩展的环境，见[安装](#安装)。PyTorch 须提供可用的 `torch.cuda.CUDAPluggableAllocator`、`MemPool` 和 `use_mem_pool`。本机已验证 PyTorch 2.13.0+cu130 搭配 CUDA 13.4 Toolkit 和对应的用户态驱动。
- 每个进程首次使用一张卡时，在两个域分别试分配并核对归属。即使命中磁盘拓扑缓存也会验证分配。无有效缓存时还要能测出两个稳定的 SM 域。

在构建亲和扩展前，[`_check_driver`](../weftmoe/blackwell_locality.py) 通过 `cuDeviceGetAttribute` 确认设备报告两个 locality domain 且支持内存池。判断依据是实际查询和分配结果。驱动检查失败时，告警给出失败的查询、CUDA 错误名和错误码、进程加载的 `libcuda.so.1` 路径以及 `cuDriverGetVersion` 报告的 Driver API 版本。可在启动 worker 的环境中运行 `python -c 'from weftmoe.blackwell_locality import status; print(status())'` 查看当前卡的探测结果。

例如，Toolkit 已升级到 13.4，但进程仍加载 `/usr/local/cuda-13.0/compat/libcuda.so.580.126.20` 时，本机查询 `CU_DEVICE_ATTRIBUTE_LOCALITY_DOMAIN_COUNT` 得到 `CUDA_ERROR_INVALID_VALUE (1)`，Driver API 为 13.0。检查启动环境的 `LD_LIBRARY_PATH`，确保加载支持 CUDA 13.4 locality domain 的驱动库后重启 worker。

如果检查失败，WeftMoE 发出包含原因的 `RuntimeWarning`，在本进程内按设备记住回退结果。EP 组在创建 runtime 时协商，有 rank 不支持则全组关闭。其余 rank 的告警会列出失败的 rank 并附上其中一个的失败原因，后续同卡权重准备沿用普通布局。各 rank 的开关设置须一致。建议先创建 runtime，再准备权重，通过 `runtime.die_affinity` 确认实际模式。已经准备好的权重不会自动转换。切换布局时需要重新创建 runtime 并重新准备权重。显存不足和必需计算后端构建失败仍会报错。

启用后，训练在加载或更新参数后调用 `ready = runtime.prepare_training_weights(w1, w2)`。BF16/NVFP4 的每个 micro-batch 复用 `runtime.forward(x, ids, gates, *ready)`，FP8 调用 `runtime.forward_fp8(x, ids, gates, ready)`；使用 autograd 时传 `moe(runtime, x, ids, gates, w1, w2, prepared_weights=ready)`。prefill 和 decode 共用上文准备的推理权重。三个入口都要求权重事先就位。

首次使用每张卡时，在两个已知归属的显存池上分别测量每个 SM 的依赖读取延迟，取中位数，并检查同一 TPC 的两个 SM 判定一致。进程内按 GPU UUID 和设备号缓存。可选设置 `WEFTMOE_SM103_TOPOLOGY_CACHE=/path/to/cache` 以跨进程复用；文件按主机名、Linux boot ID、GPU UUID、SM 数和探测版本区分，原子写入。重启后自动重测。本机 8 卡复探均与落盘结果一致，此前仅测 SM 映射时，扩展和 CUDA context 就绪后，每卡首次探测 144–152 ms，磁盘命中 0.45–0.72 ms。这组数据不含新增的分配检查。

- **前向和 decode**。FC1 将 gate 和 up 分别沿中间通道对半切分，每个 die 内保留 gate 在前、up 在后的行序。FC2 分配连续的输出行。BF16/NVFP4 的 TMA 从对应地址加载，FC1 的配对发生在加载到共享内存时。
- **反向调度**。三种精度的前向和 FC2/FC1 dGrad 共用列任务划分。每个阶段至少有两个 cluster tile 时，奇数个 tile 的前一组多领一个，调度器跳过空票。前向权重按真实列数对半放置，分界落在一个 cluster 内时，它的两个 CTA 可分别读取两个 die。可以分成两个队列时，cluster 优先领本组的 256 列 tile，当该阶段的任务总量至少有两波时，本组领空后可以领取对侧任务。开启亲和使用本卡实测并均衡的 SM 映射。三种精度的 dW2、dW1 均由整卡领取，直接写最终梯度。
  自定义亲和计算 grid 必须比最大调度域的 SM 数更大，保证两个域都有机会领取任务。148 SM 均衡为 74/74 时要求 `compute_sms > 74`，整卡 148 和双窗口 144 均满足。直接使用 `ExpertWorkspace` 或 `BlackwellRuntime` 且需要 `compute_sms <= 74` 时，请在创建 runtime 和准备权重前对所有 rank 设置 `WEFTMOE_SM103_DIE_AFFINITY=0`。启用亲和时过小的 grid 会触发 `ValueError`。
- **BF16 权重**。dGrad 复用前向权重。FC2 沿原 K 顺序读取两个行段，FC1 依次读取 gate 和 up 各自的两个半段。双 SM tile 为 256×256×64。
- **FP8 权重**。前反向共享两个 die 上的普通行序分片和同一组 32×32 尺度。dGrad 按输出列分工，dW 由整卡计算。
- **NVFP4 权重**。参数更新时同时生成 W 和 Wᵀ。Wᵀ 按 dGrad 的输出列分到两个 die，分界对齐 256 列，块 scale 与对应权重同域。JIT 按 Wᵀ 的常驻布局将 FC2、FC1 的分界列编入反向 kernel，同一布局跨 batch 复用。dGrad 用 128×256×128 双 SM tile 从对应域读取 Wᵀ。
- **权重更新**。Megatron BF16 在绑定受支持的 staged optimizer 后，从 FP32 master 直接写双域权重。训练共用这份计算权重，对外导出时还原标准参数。SGLang 保留加载器使用的标准参数，在原有双域地址刷新推理副本。

[三种精度 128K 亲和对照](benchmarks-sm100.md#ep8-每卡-128k-训练的双-die-亲和) · [EP8 单 kernel 反向亲和对照](benchmarks-sm100.md#双-die-亲和与完整-bwd-延迟) · [其他亲和实验](benchmarks-sm100.md#单机-ep8-双-die-亲和)

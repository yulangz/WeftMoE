# B300 融合 MoE

WeftMoE 在 B300（SM103）上支持 BF16、blockwise FP8 和 NVFP4 的 routed experts，前向、反向和推理沿用同一套 Tensor API。单机使用 NVLink，跨机使用 NCCL GIN。运行时按 CUDA compute capability 选择内核，驱动显示的设备名称可以是 L20D。

## 安装

准备 Linux、支持 SM103 的 PyTorch 和 Triton、CUDA 13 的 `nvcc` 及支持 C++20 的宿主编译器。WeftMoE 使用仓库固定版本的 CUTLASS/CuTe 头文件。首次遇到新的前向特化会调用 NVCC，后续从 `$WEFTMOE_ROOT/blackwell` 复用 cubin，默认缓存根目录为 `~/.cache/weftmoe`。

```bash
git submodule update --init third_party/cutlass
export CUDA_HOME=/usr/local/cuda-13.0
python -m pip install --no-build-isolation .
```

多机要求各节点使用相同数量的 GPU，EP rank 按节点连续排列。在初始化 NCCL 进程组前配置 HCA 和 GIN。仓库的启动脚本支持本次实测的每 GPU 双 400G RoCE 拓扑。其他集群按实际 HCA 名称和 GIN 后端配置。[网络配置与端口验证](benchmarks-sm100.md#每卡双路-400g-roce)

三种精度共用 NCCL GIN 传输。BF16/NVFP4 在每卡容量达到 4096 时，按容量的一半向上取整切分输入，两段各用一个缓冲区，第二段 dispatch 可与第一段专家计算重叠。FP8 使用单窗口。每个窗口按实际字节数向对端发送数据，最多分给 16 个 GIN context。

前向输出、反向 dX 和 dGate 均按有效路由槽回传。源 rank 按专家顺序用 FP32 累加输出或 dX，并将 dGate 写回原槽位。三种精度的 BWD 均在调用 stream 上启动一个融合 kernel。通信 warpgroup 负责 dY dispatch，并在 dX 槽位就绪后完成 GIN 回传与源端归约，计算 warp 同时处理 dW。双窗口在同一 kernel 内合并专家行，dW 保持一次 K 归约。

## 调用

假设每个进程已选好本地 GPU，创建了 NCCL 专家并行组 `ep_group`。每个 rank 提供本地 BF16 输入 `x[T,H]`、全局专家编号 `routes[T,K]`（int32）、权重 `gates[T,K]`（FP32），以及本地 BF16 专家参数 `w1[E/EP,2I,H]`、`w2[E/EP,H,I]`。下面以 Qwen35B 的专家形状为例，容量按每个 rank 的最大 token 数设置。

```python
from weftmoe.runtime import TensorRuntime, moe

config = dict(group=ep_group, experts=256, top_k=8, hidden=2048, intermediate=512,
              max_tokens=8192, max_rows=8192 * ep_group.size() * 8, batch_invariant=True)
train = TensorRuntime(**config, training=True, precision="bf16")
y = moe(train, x, routes, gates, w1, w2)
y.float().square().mean().backward()  # 需梯度的输入和参数须已设置 requires_grad
train.close()  # 各 rank 在最后一次反向后共同关闭

infer = TensorRuntime(**config, training=False, precision="bf16")
y = infer.inference(0, x, routes, gates, w1, w2)
infer.close()
```

FP8 使用 E4M3FN，激活量化块为 1×32，权重为 32×32。FWD、prefill、dGrad 和 dW 共用 CUTLASS/CuTe 双 SM GEMM。FC1 用同一套 5D TMA 描述符从普通行序权重交错取 gate 和 up，dGrad 用 MN-major 描述符读取同一份权重。FP8 与 NVFP4 的 dY 必须以原始 BF16 传到专家端。专家通信组从同一份 dY 沿通道量化供 dGrad 使用，沿 token 独立量化供 dW2 使用。源端先做行量化会改变列量化的输入。FP8 训练时，dispatch 将行向 X 直接写入专家端的 tape，FC1 通过 TMA 从同一块显存加载。行尺度分别按 FC1 的 M tile 和反向的 128 行面板排列。反向按 32 个专家 token 在本地重量化 Xᵀ，每凑齐 128 行通知 dW1。若两倍专家中间维度小于隐藏维度，两个 epilogue warpgroup 在 dY 通信期间准备 Xᵀ；其余形状由通信 warpgroup 在拉完 dY 后准备。权重在更新后准备一次。

FP8 训练前向和 prefill 沿用动态 M（16、32、64、128、192、240），MMA 的尾块有效行向上对齐到 16。双 SM 合算 256 个输出通道，FC1 对应 128 对 gate/up。FP8 沿 K 每 32 个值缩放，反向 GEMM 使用 M128/K128 和四级流水。三种精度共用 16-warp 反向主循环，先预热 FC2 dGrad，再与 FC1 dGrad 交错领取。dGrad 任务领完后整卡依次领取 dW2、dW1，通信 warp 可以与 dW 重叠。FP8 BWD 的 epilogue 每次重算 32 行 SwiGLU，随即列量化 U、dA、dB。dY 的两个 32 行缓冲交替用于 TMA 和量化。自产 FP8 激活和权重的块尺度取能覆盖块内最大幅值的最小 2 的整数次幂，全零块取 1。对外的尺度张量使用 FP32，GEMM 使用 UE8M0 指数。导入 FP8 权重时，非幂次尺度向上取整到可表示的幂，并按新尺度重量化该块一次。

```python
train = TensorRuntime(**config, training=True, precision="fp8")
weights = train.prepare_training_weights(w1, w2)
y = moe(train, x, routes, gates, w1, w2, prepared_weights=weights)
y.float().square().mean().backward()
train.close()
```

推理使用 `training=False, precision="fp8"` 的 runtime，调用 `forward_fp8(x, routes, gates, weights, retain_backward_state=False).output`。双 die 放置沿用 `WEFTMOE_SM103_DIE_AFFINITY=1`，在准备权重和创建 runtime 前设置。[FP8 性能](benchmarks-sm100.md#blockwise-fp8)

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

单机 BF16 和 NVFP4 训练共用一个 persistent 反向 kernel。每个 CTA 使用 16 个 warp。warp 0–3 收发 dY 并在源 rank 按固定顺序归约 top-k，4–5 加载 GEMM 操作数，6–7 在主 CTA 发起 MMA 和分派 tile，8–15 按 M 维平分 epilogue。全卡领完交错的 FC2/FC1 dGrad tile 后依次领取 dW2、dW1；每个 dW tile 按 128 个 token 检查输入就绪。FC1 epilogue 直接回写源 rank 的梯度槽，combine 可与 dW 重叠。

融合反向与前向共用 SwiGLU 计算。NVFP4 和 FP8 从 FP32 重建值直接沿 token 维量化 U 供 dW2 使用，dGateUp 先舍入到 BF16，再沿两个方向量化。

### Batch invariance 与 autotune

`batch_invariant=True` 默认开启。在相同硬件、内核版本、精度、专家权重和量化因子下，保证两点。

- **跨 EP 前向**：同一 token 的输入、路由和 gate 相同，训练与推理的输出逐位一致。token 可以换位置，也可以和不同的 token 组成 batch。
- **同 EP 反向**：固定整批输入、路由、gate 和上游梯度，重跑得到的 dX、dGate、dW1、dW2 逐位一致。

BF16、NVFP4 和 FP8 在开关的两种设置下均按本次调用选择 M。单机根据本地 token 数估算每个专家的负载，多机按提交给节点内核的窗口行数估算。两次前向 GEMM 的 N 均为 128，BF16 的 K 为 64，FP8 的 K 为 128，NVFP4 在 I 可被 256 整除时用 K256，其余支持的形状用 K128。B300 无需预报负载。`tools/autotune.py` 识别 B300 后跳过 Hopper 的离线搜索。

### 单机 training / prefill 的静态调度

BF16 和 NVFP4 默认动态领取 FC1、FC2 tile。静态调度给每对 CTA 分配固定步长的任务序列，每个窗口先排 FC1、再排 FC2。窗口以 M block 计数，上限取本次工作区的 ring 深度。两种调度共用 M/N/K 选择、路由和累加顺序。

单机 B300 上可用以下命令分别为训练前向与 prefill 选窗口。两者使用同一权重布局，训练计时包括写出反向所需的中间结果。

```bash
torchrun --standalone --nproc-per-node=8 tools/autotune_sm103_forward.py \
  --model qwen35b --precision bf16 --capacity 20480 --tokens 512 1024 2048 8192 20480 \
  --waves 16 32 48 64 --output build/forward-profile.json
export WEFTMOE_SM103_FORWARD_PROFILE="$PWD/build/forward-profile.json"
```

在相同路由上交错测量动态和静态候选，用独立路由复测动态与最快的静态候选。静态 p50 至少降低 1.5% 时写入该窗口，否则写入 0。创建 runtime 时读取配置，按模型形状、精度、EP、SM 数、ring 大小、是否保存反向状态和每卡 token 数精确匹配。未命中时使用动态调度。也可用 `WEFTMOE_SM103_FORWARD_WAVE_BLOCKS=32` 强制静态窗口，设为 `0` 强制动态。

本仓库的 B300 EP8 训练前向实测表可通过 `WEFTMOE_SM103_FORWARD_PROFILE="$PWD/configs/profiles/sm103_forward.json"` 启用。[分模型性能](benchmarks-sm100.md#单机-ep8-training--prefill-前向调度)

### 单机推理

B300 的 BF16、FP8 和 NVFP4 使用同一套 prefill/decode 调度。按最大的每卡输入 token 数设置 `max_tokens`，各个 CUDA Graph bucket 在捕获前预热一次。`decode_only=True` 在 SM103 上也走普通推理路径。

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

在创建 runtime 和准备权重前设置 `WEFTMOE_SM103_DIE_AFFINITY=1`。默认关闭。启用需要 CUDA Toolkit 13.4、支持 locality-domain 内存池的用户态驱动，以及带 `torch.cuda.MemPool` 的 PyTorch。三种精度共用本卡的 SM 归属映射。

启用后，训练在加载或更新参数后调用 `ready = runtime.prepare_training_weights(w1, w2)`。BF16/NVFP4 的每个 micro-batch 复用 `runtime.forward(x, ids, gates, *ready)`，FP8 调用 `runtime.forward_fp8(x, ids, gates, ready)`；使用 autograd 时传 `moe(runtime, x, ids, gates, w1, w2, prepared_weights=ready)`。prefill 和 decode 共用上文准备的推理权重。三个入口都要求权重事先就位。

首次使用每张卡时，在两个已知归属的显存池上分别测量每个 SM 的依赖读取延迟，取中位数，并检查同一 TPC 的两个 SM 判定一致。进程内按 GPU UUID 和设备号缓存。可选设置 `WEFTMOE_SM103_TOPOLOGY_CACHE=/path/to/cache` 以跨进程复用；文件按主机名、Linux boot ID、GPU UUID、SM 数和探测版本区分，原子写入。重启后自动重测。本机 8 卡复探均与落盘结果一致，扩展和 CUDA context 就绪后，每卡首次探测 144–152 ms，磁盘命中 0.45–0.72 ms。

- **前向和 decode**。FC1 将 gate 和 up 分别沿中间通道对半切分，每个 die 内保留 gate 在前、up 在后的行序。FC2 分配连续的输出行。BF16/NVFP4 的 TMA 从对应地址加载，FC1 的配对发生在加载到共享内存时。
- **反向调度**。BF16 和 NVFP4 的 FC2/FC1 dGrad 均按输出列划分任务。可以分成两个队列时，cluster 优先领本组的 256 列 tile，当该阶段的任务总量至少有两波时，本组领空后可以领取对侧任务。开启亲和使用本卡实测并均衡的 SM 映射。两种精度的 dW2、dW1 均由整卡领取，直接写最终梯度。
  自定义亲和计算 grid 必须比最大调度域的 SM 数更大。148 SM 均衡为 74/74 时要求 `compute_sms > 74`，整卡 148 和双窗口 144 均满足。
- **BF16 权重**。dGrad 复用前向权重。FC2 沿原 K 顺序读取两个行段，FC1 依次读取 gate 和 up 各自的两个半段。双 SM tile 为 256×256×64。
- **FP8 权重**。前反向共享两个 die 上的普通行序分片和同一组 32×32 尺度。dGrad 按输出列分工，dW 由整卡计算。
- **NVFP4 权重**。参数更新时同时生成 W 和 Wᵀ。Wᵀ 按 dGrad 的输出列分到两个 die，分界对齐 256 列，块 scale 与对应权重同域。JIT 按 Wᵀ 的常驻布局将 FC2、FC1 的分界列编入反向 kernel，同一布局跨 batch 复用。dGrad 用 128×256×128 双 SM tile 从对应域读取 Wᵀ。
- **权重更新**。Megatron BF16 在绑定受支持的 staged optimizer 后，从 FP32 master 直接写双域权重。训练共用这份计算权重，对外导出时还原标准参数。SGLang 保留加载器使用的标准参数，在原有双域地址刷新推理副本。

[EP8 单 kernel 反向亲和对照](benchmarks-sm100.md#双-die-亲和与完整-bwd-延迟) · [其他亲和实验](benchmarks-sm100.md#单机-ep8-双-die-亲和)

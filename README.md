# WeftMoE

WeftMoE 在 Hopper/SM90a 上支持 BF16 和 blockwise FP8，在 Blackwell B300/SM103 上支持 BF16、blockwise FP8 和 NVFP4 routed MoE。
B300 的 BF16、blockwise FP8 和 NVFP4 在训练与 prefill 中使用 CUTLASS/CuTe 双 SM 专家 GEMM。[B300 安装与调用示例](docs/blackwell.md)
WeftMoE 接管 routed experts。单机 Blackwell 训练时，[MegatronAdapter](docs/integration.md#megatron) 默认尝试融合 BF16 共享专家，并将路由专家的权重梯度直接累加到 Megatron 的 `main_grad`。
可用 `WEFTMOE_SHARED_EXPERT=0` 和 `WEFTMOE_GRAD_ADD=0` 分别关闭。训练 EPLB 默认关闭。router、attention、梯度同步和 optimizer 仍由框架负责。

已有 CUDA、PyTorch、Triton 和 CUTLASS 等依赖时，SM103 worker 直接从源码运行即可。可用 `python /path/to/WeftMoE/tools/with_weftmoe.py python train.py` 启动。首次缺少二进制时按需编译，已验证的配置仅在精确匹配时自动加载。见[缓存、离线预热](docs/blackwell.md#缓存与预热)和 [AReaL 接入](docs/integration.md#areal)。

B300 默认尝试[双 die 亲和放置](docs/blackwell.md#b300-双-die-亲和)。环境不支持时发出警告并回退到普通权重布局。设置 `WEFTMOE_SM103_DIE_AFFINITY=0` 可跳过探测。

Hopper 的训练和 prefill 共用 `training` 内核，单机 decode 使用 `decode` 内核。

| Hopper 实现 | 用途 | 通信范围 | 训练缓存与反向 |
| --- | --- | --- | --- |
| `weftmoe_training` | Prefill、训练、长序列 | 单机 / 多机 EP | 支持 |
| `weftmoe_decode` | 小 batch decode | 单机 EP | 不支持 |

training 使用静态任务划分、有界计算/通信 ring 和逐槽代际同步。FWD 将 notify 与 main 分开；
训练按实际路由申请并保存 X、gate/up，推理跳过训练缓存。BWD 复用通信基础设施，
计算输入、路由权重与专家权重梯度。训练保存的激活不是固定容量 ring。

Hopper 单机采用 CUDA IPC/NVLink，跨机采用 NCCL GIN/GDAKI。多机协议按同构节点组织，
已验证单机与双机，更多节点尚待硬件验证。

## 数值一致性与稳定性

B300 上 BF16、NVFP4 和 FP8 的训练前向与 prefill 均使用动态 M 选型。开启 `batch_invariant` 时要求跨 EP 训推前向逐位一致、同 EP 反向重跑逐位一致。输入条件和选型规则见[B300 使用文档](docs/blackwell.md#batch-invariance-与-autotune)。

### Hopper / SM90 数值约定

- **训推一致 / batch-invariant 前向**：在同一硬件和编译环境、相同精度、权重、token 输入及其路由/概率下，`training` 在训练（保存反向缓存）和 prefill 下的前向输出，与 M64 `decode` 的输出逐位一致。同一 token 不因 batch 长度、位置或其他 token 的加入而改变输出；相同输入重复调用的前向也保持逐位一致。
- **必要条件是算术路径一致**：不同长度桶、training/decode 的 MMA M/N/K 分解、K 累加顺序、量化与 scale 处理、激活和归约策略必须兼容。training 的 CTA M128 不等于 MMA 的 M64，不能只比较 CTA 外形。默认 autotune 固定这些算术选择，只搜索通过一致性检查的流水线、调度与通信参数。仅固定 M/N/K 还不足以容许任意数学优化。
- **反向数值稳定**：重复反向检查有限值及全局误差；不将 BWD 描述为跨 batch 逐位一致，因为 dW 会聚合 batch，FP8 列量化也依赖 token 分组。重复 BWD 回归使用 `diff ≤ 1e-6`；FP8 对 BF16 的量化精度检查使用独立的 `diff < 5e-3` 标准（dprob 只检查有限值）。

这些约束针对 WeftMoE 专家算子，不覆盖上游 router、attention 或整个训练系统，也不承诺跨 GPU 架构、编译器版本或 BF16/FP8 两种精度的逐位一致。使用自定义二进制或关闭 `batch_invariant` 后，应自行验证上述条件。

安装方式与模型无关。首次准备算子时依次使用已编译缓存、精确 shape 与长度桶匹配的手动 tune 配置、默认配置；后两者按需编译。**运行时不做 autotune**。用法和缓存规则见[使用文档](docs/usage.md)。

## 性能

### Blackwell / SM103

单机 8×B300，EP8，CUDA 13.4，PyTorch 2.13.0+cu130，[WeftMoE `1bf4dfa`](https://github.com/yulangz/WeftMoE/commit/1bf4dfa0237ecc5efbc50bba3a69e153d53034c0)，2026-12-17 实测。
两张对比表按 **WeftMoE（离线调优）/ 对照** 列出单层耗时，越低越好。长度是**每卡** token 数，1K = 1024。每轮取八卡 CUDA Event 耗时的最大值，再取多轮中位数。带 †、‡ 或 § 的数据仅供参考，¶ 表示双方均分段执行。

两侧使用相同的合成输入和带热点的固定路由。计时覆盖 dispatch、专家计算和 combine，排除专家权重准备及其量化、router、共享专家、attention 和优化器。

**复现说明**　WeftMoE 使用 `1bf4dfa` 的内核，由仓库外的测试脚本分桶并在 Python 层覆盖选型参数。原版运行时不会自动套用这些分桶配置。两张对比表下方另列默认选型的实测耗时。

仓库内的 [SGLang decode 脚本](benchmarks/sm100/torchrun_sglang_decode.py) 和 [Megatron 训练后端](benchmarks/megatron_training_backend.py) 无法直接复现表中的 DeepEP 推理和 MXFP8 训练配置。Transformer Engine 量化分片逻辑和 DeepEP H8192 构建补丁也在仓库外。

| 模型 | 隐藏维度 H | 专家中间维度 I | 路由专家数 | Top-k |
| --- | ---: | ---: | ---: | ---: |
| Qwen4-35B-A3B | 2048 | 512 | 256 | 8 |
| Qwen3.8-Max¹ | 8192 | 2048 | 512 | 10 |
| GLM-5.3-Flash | 4096 | 2048 | 288 | 8 |

¹ Qwen3.8-Max 使用 [Qwen3.8-2.4T-A95B 的文本配置](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B/blob/main/config.json)作为代理。所有结果仅代表上述 routed MoE 层。

#### 推理前向（WeftMoE 调优后 / SGLang + DeepEP）

64、256 使用 CUDA Graph，每个样本连续回放 30 次取单次均值。8K 使用 eager prefill。

| 模型 | 精度 | 64 (µs) | 256 (µs) | 8K (ms) |
| --- | --- | ---: | ---: | ---: |
| Qwen4-35B | BF16 | 63.1 / 104.2 | 74.7 / 150.4 | 1.14 / 1.65 |
| Qwen4-35B | FP8 | 85.2 / 86.1 | 114.5 / 117.5 | 1.62 / 1.61 |
| Qwen4-35B | NVFP4 | 41.3 / 84.1 | 61.7 / 124.4 | 0.98 / 2.68† |
| Qwen3.8-Max¹ | BF16 | 917.5 / 1015.0 | 1044.1 / 1408.0 | 7.66 / 10.49 |
| Qwen3.8-Max¹ | FP8 | 557.6 / 569.1 | 729.2 / 836.3‡ | 6.03 / 7.28 |
| Qwen3.8-Max¹ | NVFP4 | 286.7 / 405.9 | 338.3 / 657.6 | 3.72 / 13.13†‡ |
| GLM-5.3-Flash | BF16 | 297.0 / 360.2 | 330.3 / 457.0‡ | 2.52 / 4.37 |
| GLM-5.3-Flash | FP8 | 223.0 / 218.1 | 263.3 / 281.8‡ | 2.25 / 3.40 |
| GLM-5.3-Flash | NVFP4 | 112.7 / 179.0 | 129.5 / 267.6‡ | 1.38 / 5.68†‡ |

短桶重新调优后，**WeftMoE 的默认配置和调优配置一起复测了 64、256 两档**。本表的 WeftMoE 数值与下方折叠表的调优值来自同一批样本。SGLang 各档和 WeftMoE 8K 沿用同日早先的测量。两个框架分别计时。

- † SGLang 的 NVFP4 prefill 采用 Low Latency，按 8×1K 执行并拼接输出。WeftMoE 单次执行 8K。
- ‡ SGLang 在相同输入下重复执行，至少一次输出超出自身参考值的容差（atol 2e−5，rtol 0.025）。

#### 训练前向与反向（WeftMoE 调优后 / Megatron-Core + DeepEP）

计时从训练前向开始，直到算完输入、路由权重和两组专家权重的梯度。Megatron 复用已量化的专家权重。

| 模型 | 精度 | 8K (ms) | 64K (ms) | 256K (ms) |
| --- | --- | ---: | ---: | ---: |
| Qwen4-35B | BF16 | 3.30 / 7.82 | 26.5 / 31.4 | 82.2 / 102.4 |
| Qwen4-35B | FP8 | 3.88 / 11.16 | 29.4 / 34.2 | 91.0 / 105.9 |
| Qwen4-35B | NVFP4 | 3.12 / 12.61 | 25.2 / 34.1 | 74.5 / 105.0§ |
| Qwen3.8-Max¹ | BF16 | 25.42 / 30.50 | 237.0 / 266.0 | 820.5 / 938.4¶ |
| Qwen3.8-Max¹ | FP8 | 19.72 / 26.14 | 174.0 / 199.7 | 607.6 / 715.5¶ |
| Qwen3.8-Max¹ | NVFP4 | 16.20 / 23.46 | 131.1 / 154.4§ | 454.8 / 558.9§¶ |
| GLM-5.3-Flash | BF16 | 9.09 / 13.09 | 91.7 / 113.5 | 305.1 / 389.0 |
| GLM-5.3-Flash | FP8 | 7.95 / 13.48 | 69.9 / 91.7 | 236.3 / 313.6 |
| GLM-5.3-Flash | NVFP4 | 6.38 / 14.19 | 53.3 / 75.5§ | 177.0 / 252.6§ |

- ¶ **Qwen3.8-Max 每卡 256K** 的三种精度均采用相同分段方式。两侧都依次运行 4×64K，计入 BF16 权重梯度累加。另测 WeftMoE 单次处理 256K，BF16、FP8、NVFP4 分别为 815.5、608.0、450.2 ms。
- § 当 Transformer Engine 的 NVFP4 量化输入达到 2³¹ 个元素时，测试脚本按专家分组拆分量化调用，保留原始专家计算和通信。

<details>
<summary>WeftMoE 默认选型实测（全部 54 组）及短桶同轮对照</summary>

推理 64、256 两列按 **默认 / 调优** 列出 WeftMoE 耗时，其余列只列默认值。默认配置使用运行时启发式，不加载调优配置。两种配置共用输入、路由、工作区设置、双 die 亲和和 `batch_invariant`。

全部 54 组中，24 组选型不同，在同一进程内交替测量。其余 30 组选型相同，复用同一份样本。短桶的 18 组中有 15 组选型不同，每组测 12 轮，每轮两种配置各测一次，各有 6 轮先测。

| 模型 | 精度 | 推理 64 (µs)<br>默认 / 调优 | 推理 256 (µs)<br>默认 / 调优 | 推理 8K (ms) | 训练 8K (ms) | 训练 64K (ms) | 训练 256K (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen4-35B | BF16 | 61.9 / 63.1 | 74.7 / 74.7 | 1.14 | 3.30 | 26.5 | 82.2 |
| Qwen4-35B | FP8 | 85.7 / 85.2 | 114.8 / 114.5 | 1.62 | 3.88 | 29.4 | 91.0 |
| Qwen4-35B | NVFP4 | 41.6 / 41.3 | 63.0 / 61.7 | 1.00 | 3.12 | 25.2 | 74.5 |
| Qwen3.8-Max¹ | BF16 | 944.8 / 917.5 | 1150.4 / 1044.1 | 7.66 | 25.42 | 237.0 | 820.5¶ |
| Qwen3.8-Max¹ | FP8 | 695.0 / 557.6 | 967.8 / 729.2 | 6.08 | 20.02 | 177.1 | 608.7¶ |
| Qwen3.8-Max¹ | NVFP4 | 295.1 / 286.7 | 360.2 / 338.3 | 3.72 | 16.20 | 131.1 | 454.8¶ |
| GLM-5.3-Flash | BF16 | 294.9 / 297.0 | 330.3 / 330.3 | 2.52 | 9.09 | 91.7 | 305.1 |
| GLM-5.3-Flash | FP8 | 236.9 / 223.0 | 276.1 / 263.3 | 2.25 | 7.95 | 69.9 | 236.3 |
| GLM-5.3-Flash | NVFP4 | 110.9 / 112.7 | 129.5 / 129.5 | 1.44 | 6.53 | 54.7 | 181.0 |

短桶按 256 token 调优。应用到 64 token 时，9 组中有 6 组耗时降低。其余 3 组的中位耗时分别增加了 1.95%（Qwen4-35B BF16）、0.71%（GLM BF16）和 1.58%（GLM NVFP4），调优配置在 12 轮中分别有 12、11、12 轮更慢。百分比按未取整的中位数计算。

¶ Qwen3.8-Max 每卡 256K 采用与训练对比表相同的 4×64K 分段方式，计入 BF16 权重梯度累加。

</details>

<details>
<summary>测试配置与采样方法</summary>

- 宿主机驱动为 580.105.08。基准环境通过 CUDA 13.4 的 `compat` 目录加载 `libcuda.so.615.71.10`，`cuDriverGetVersion` 返回 13040。NCCL 2.29.7，Triton 3.7.1。
- WeftMoE 开启[双 die 亲和](docs/blackwell.md#b300-双-die-亲和)与 `batch_invariant`。推理工作区按 prefill 最大 8K、decode 最大 256 配置。
- **脚本分桶**　每卡 ≤512 token 使用 256 的调优结果，513 至 32K 使用 16K 的结果，超过 32K 使用 64K 的结果。脚本按实际长度执行，覆盖 BF16 和 NVFP4 的前向 M、FP8 的前向 M/K 及训练反向 K 和流水级数。
- **原版运行时**　BF16 和 NVFP4 的前向 M 由 `tile_m()` 选择，窗口配置不控制 M/K。FP8 推理使用动态 M 和 K128。[FP8 训练配置](docs/blackwell.md#batch-invariance-与-autotune)按本卡精确 token 数匹配，未命中时使用动态 M 和默认流水。
- 短桶推理的 M×K 按 BF16、FP8、NVFP4 排列。35B 为 128×64、64×256、64×256，Max 为 192×64、192×128、128×256，GLM 为 128×64、192×128、128×256。
- SGLang 0.5.20 的 BF16 和 FP8 使用 DeepGEMM `2.3.0+d30fc36`，NVFP4 使用 FlashInfer 0.6.18 的 CuTe DSL 后端（预编译缓存 `0.6.18+cu130`）。decode 使用 DeepEP Low Latency，BF16 和 FP8 的 prefill 使用 Normal。
- Megatron-Core 0.19.0 使用 TP1、Flex dispatcher、Transformer Engine 2.20.2 GroupedMLP 和 `moe_act` 重算，关闭梯度累加融合。FP8 训练中 WeftMoE 使用 blockwise FP8，Megatron 使用 MXFP8。NVFP4 使用各自的量化配方，WeftMoE 训练使用默认张量尺度，未做模型精度对比。
- DeepEP 1.2.1 的 Normal 通信在 35B 和 GLM 上用 128 SM。Max 使用支持 H8192 的单机构建，TMA 每 warp 暂存区由 8192 增至 8320 字节。Max 的 BF16、FP8 prefill 和 256K 训练用 120 SM，8K 和 64K 训练取 96、120 SM 中较低的中位数。
- WeftMoE 预热 4 轮、测 12 轮。SGLang 预热 5 轮、测 20 轮。Megatron 测两组，分别预热 3、2 轮，各测 6 轮，合并取中位数。Max 256K 均预热 3 轮、测 8 轮。

</details>

<!-- TODO 在两台物理 B300 节点上对比 GIN 单窗口和双窗口的 FWD、BWD 及整步耗时。 -->

## 文档

- [使用与 autotune](docs/usage.md)：依赖、编译、Tensor API、配置搜索。
- [框架接入](docs/integration.md)：Megatron、SGLang、AReaL 与共卡切换。
- [SM90 测试方法与结果](docs/benchmarks.md) · [B300 内核测试与历史数据](docs/benchmarks-sm100.md)
- [CUDA 实现结构](docs/cuda_structure.md)：资源、执行和验证模块的边界。

## 代码结构

| 目录 / 文件 | 职责 |
| --- | --- |
| `weftmoe/runtime.py` | Python Tensor API、EP group、资源生命周期 |
| `weftmoe/megatron.py`、`sglang.py`、`awex.py` | 框架适配、推理输入布局、权重交换元数据 |
| `src/python/runtime.cpp` | Tensor 绑定、训练 tape、异步调用和 CUDA Graph |
| `src/cuda/activation_transport.cu`、`activation_transport/` | 资源与后端准备、FWD/BWD 执行、传输验证 |
| `src/cuda/device_notify.cu`、`notify/dispatch.cuh` | 输入与 workspace、notify 准备、dispatch 与 consumer 生命周期 |
| `src/cuda/weftmoe_training/` | training 单机/多机 FWD、BWD、路由规划与 ring |
| `src/cuda/weftmoe_decode/` | 单机 decode 的调度与计算 |
| `src/cuda/{forward,backward,communication,notify}/` | 共享 GEMM、搬运、同步与 notify 基础组件 |
| `include/weftmoe/` | C++ API、配置、metadata 与资源接口 |
| `configs/`、`tools/autotune.py` | Hopper 初始 profile、统一搜索空间与离线调优 |
| `benchmarks/sm90/`、`benchmarks/sm100/`、`tests/` | 分硬件 benchmark、数值与生命周期回归 |
| `build_native.py`、`tools/build_tensor_runtime.py` | native 库与 Python 绑定构建 |

## 支持范围

Hopper 支持 BF16 或 E4M3 blockwise FP8 计算（FP32 累加）；FP8 权重预量化，激活支持在线或预量化输入。
输出与输入梯度为 BF16，框架接入默认 BF16 dW。专家为无 bias 的 SwiGLU，专家均匀分片且 `E % EP == 0`。
native 库按 hidden/intermediate 自动编译并独立缓存；自动路径要求 H/I 为不小于 512 的 256 倍数，
Hopper 默认配置限于[已验证的 H/I 组合](docs/usage.md)；其他 shape 需先通过手动 tune 的数值校验，
或显式设置 `allow_unvalidated_shape=True` 进行实验性编译（不代表已验证正确性）。单机 EP2/4/8 等拓扑可用，具体容量取决于 profile 与显存。
多机需要相同的每节点 GPU 数、连续排列的机内 EP rank，以及可用的 GDAKI 网络。

Blackwell 的精度、形状限制和配置方法见 [B300 使用文档](docs/blackwell.md)。

许可证：[Apache-2.0](LICENSE)。

# WeftMoE

WeftMoE 在 Hopper/SM90a 上支持 BF16 和 blockwise FP8，在 Blackwell B300/SM103 上支持 BF16、blockwise FP8 和 NVFP4 routed MoE。
B300 的 BF16、blockwise FP8 和 NVFP4 在训练与 prefill 中使用 CUTLASS/CuTe 双 SM 专家 GEMM。[B300 安装与调用示例](docs/blackwell.md)
只替换 routed experts；router、shared expert、attention 和 optimizer 仍由上层框架负责。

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

B300 的 BF16、blockwise FP8 和 NVFP4 在 prefill、decode 及 CUDA Graph 回放中共用前向调度。B300 默认尝试[双 die 亲和放置](docs/blackwell.md#b300-双-die-亲和)。环境不支持时发出警告并使用普通权重布局。设置 `WEFTMOE_SM103_DIE_AFFINITY=0` 可跳过探测。[启动与热更新](docs/integration.md) · [三种精度的训练性能](docs/benchmarks-sm100.md#ep8-每卡-128k-训练的双-die-亲和)

每节点 8 张 B300，机内 NVLink，跨机每卡双 400 Gb/s RoCE。下表的 BF16/NVFP4 使用 CUDA 13.0、PyTorch 2.13.0+cu130、NCCL 2.29.7。FP8 单机测试使用 CUDA 13.4、Triton 3.7.1 和 NCCL 2.31.2。

TODO：在两台物理 B300 节点上对比 GIN 单窗口和双窗口的 FWD、BWD 及整步耗时。

下表 8K/20K 和 decode 基线均为单机 EP8、256 个路由专家，Qwen top-k=8，DeepSeek V4 Flash top-k=6。报告单层 routed MoE 的最慢 rank 延迟 p50。

**训练 FWD+BWD（ms）**。每个训练步包含保存反向缓存的前向和完整反向。

| 模型 | tokens/rank | Megatron BF16 | WeftMoE BF16 | Megatron NVFP4 | WeftMoE NVFP4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5-35B-A3B | 8192 | 7.951 | 3.934 | 15.064 | 4.629 |
| Qwen3.5-35B-A3B | 20480 | 12.174 | 8.803 | 16.146 | 9.704 |
| Qwen3.5-122B-A10B | 8192 | 10.147 | 6.551 | 15.357 | 6.604 |
| Qwen3.5-122B-A10B | 20480 | 21.706 | 15.392 | 23.280 | 14.560 |
| DeepSeek V4 Flash | 8192 | 13.094 | 9.281 | 15.526 | 8.997 |
| DeepSeek V4 Flash | 20480 | 29.539 | 22.934 | 26.748 | 18.715 |

**每卡 128K tokens 的训练 FWD+BWD（ms）**。单机 EP8，CUDA 13.4，三种精度均开启双 die 亲和。[分阶段与亲和开关对照](docs/benchmarks-sm100.md#ep8-每卡-128k-训练的双-die-亲和)

| 模型 | BF16 | FP8 | NVFP4 |
| --- | ---: | ---: | ---: |
| Qwen3.5-35B-A3B | 48.35 | 51.43 | 46.52 |
| GLM-5.3-Flash | 160.18 | 134.10 | 122.43 |
| DeepSeek V4 Pro | 330.28 | 265.17 | 202.75 |

**专用 decode 内核的历史延迟（µs）**。两端均计入专家通信。B300 当前使用统一前向调度，其 decode 延迟尚未在这组配置下复测。

| 模型 | tokens/rank | SGLang BF16 | WeftMoE BF16 | SGLang NVFP4 | WeftMoE NVFP4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5-35B-A3B | 64 | 98.37 | 69.52 | 91.48 | 49.55 |
| Qwen3.5-35B-A3B | 512 | 193.77 | 109.64 | 208.48 | 99.40 |
| Qwen3.5-122B-A10B | 64 | 164.58 | 130.43 | 136.21 | 74.02 |
| Qwen3.5-122B-A10B | 512 | 318.60 | 171.02 | 279.36 | 127.47 |
| DeepSeek V4 Flash | 64 | 308.03 | 281.97 | 230.33 | 113.55 |
| DeepSeek V4 Flash | 512 | 586.56 | 361.76 | 431.05 | 149.93 |

完整训练步来自 DeepGEMM 后端实测。三个模型的完整对照及 CUTLASS 复测范围见[EP8 / EP16 逐项基准](docs/benchmarks-sm100.md#各模型实测)

**GLM-5.3-Flash**（288 个路由专家，top-8）。单机 EP8、CUDA 13.4，每卡 64K tokens 时，开启双 die 亲和后，BF16 单层训练 FWD 从 24.48 降至 23.30 ms，BWD 从 47.60 降至 46.00 ms。[16K / 64K / 256K 的 BF16 与 NVFP4 对照](docs/benchmarks-sm100.md#glm-53-flash)

### Hopper / SM90

2026-11-05 在空闲单机 8× NVIDIA L20X（SM90，约 140 GiB/卡）上实测，EP8。
以下为单层 routed MoE 的最慢 rank 延迟 p50；tokens 为每 rank 输入量，不是完整模型或 RL 训练吞吐。
三个规模均为 256 experts，Qwen top-k=8，Flash top-k=6。

`training` 的耗时包含保存反向缓存的 FWD 和完整 BWD（ms）。Megatron 基线使用
Megatron-Core 0.19.0 + Transformer Engine 2.14.1 + DeepEP 1.2.1。
FP8 包含激活在线量化，权重预量化不计时，dW 为 BF16。

| 规模 | tokens/rank | Megatron BF16 | WeftMoE BF16 | WeftMoE FP8 |
| --- | --- | --- | --- | --- |
| Qwen3.5-35B-A3B | 8192 | 11.367 | 6.525 | 6.703 |
| Qwen3.5-35B-A3B | 20480 | 23.209 | 15.559 | 15.532 |
| Qwen3.5-122B-A10B | 8192 | 16.332 | 12.206 | 12.141 |
| Qwen3.5-122B-A10B | 20480 | 37.084 | 36.907 | 28.364 |
| DeepSeek V4 Flash | 8192 | 23.576 | 19.122 | 17.664 |
| DeepSeek V4 Flash | 20480 | 55.199 | 46.066 | 42.175 |

相对 Megatron BF16，WeftMoE BF16 为 **1.00–1.74×**，FP8 为 **1.31–1.70×**。
FP8 相对 WeftMoE BF16 并非总有收益：Qwen35B 8K 慢 2.7%，20K 基本持平；
Qwen122B 8K 基本持平、20K 延迟降低 23.1%；Flash 延迟降低 7.6–8.4%。

`decode` 对比 SGLang 0.5.10.post1 的 Triton FusedMoE + DP all-gather/reduce-scatter，
双方均为 BF16、DP8/EP8，包含通信（µs）：

| 规模 | tokens/rank | SGLang BF16 | WeftMoE decode BF16 | 加速比 |
| --- | --- | --- | --- | --- |
| Qwen3.5-35B-A3B | 64 | 175.42 | 120.16 | 1.46× |
| Qwen3.5-35B-A3B | 512 | 486.10 | 234.93 | 2.07× |
| Qwen3.5-122B-A10B | 64 | 364.12 | 214.55 | 1.70× |
| Qwen3.5-122B-A10B | 512 | 894.50 | 482.43 | 1.85× |
| DeepSeek V4 Flash | 64 | 748.34 | 440.07 | 1.70× |
| DeepSeek V4 Flash | 512 | 1599.08 | 972.72 | 1.64× |

另测静态均匀路由下的 WeftMoE decode：在线 FP8 相对 BF16 在 64 tokens 时降低延迟
19.7–37.3%；512 tokens 时 Qwen35B 慢 2.2%，Qwen122B 和 Flash 分别降低 24.0%、33.2%。
该测试与 SGLang 对照的路由和采样方式不同，不能交叉计算加速比。
源码 commit、构建配置、独立 FWD/BWD 耗时及复现命令见 [Benchmark](docs/benchmarks.md#ep8-实测结果2026-11-05)。

## 文档

- [使用与 autotune](docs/usage.md)：依赖、编译、Tensor API、配置搜索。
- [框架接入](docs/integration.md)：Megatron、SGLang、AReaL 与共卡切换。
- [SM90 benchmark](docs/benchmarks.md) · [B300 / SM103 benchmark](docs/benchmarks-sm100.md)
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
| `configs/`、`tools/autotune.py` | 三种 shape 的初始 profile、统一搜索空间与离线调优 |
| `benchmarks/sm90/`、`benchmarks/sm100/`、`tests/` | 分硬件 benchmark、数值与生命周期回归 |
| `build_native.py`、`tools/build_tensor_runtime.py` | native 库与 Python 绑定构建 |

## 支持范围

支持 BF16 或 E4M3 blockwise FP8 计算（FP32 累加）；FP8 权重预量化，激活支持在线或预量化输入。
输出与输入梯度为 BF16，框架接入默认 BF16 dW。专家为无 bias 的 SwiGLU，专家均匀分片且 `E % EP == 0`。
native 库按 hidden/intermediate 自动编译并独立缓存；自动路径要求 H/I 为不小于 512 的 256 倍数，
自动默认配置限于下列三种已验证 shape；其他 shape 需先通过手动 tune 的数值校验，
或显式设置 `allow_unvalidated_shape=True` 进行实验性编译（不代表已验证正确性）。单机 EP2/4/8 等拓扑可用，具体容量取决于 profile 与显存。
多机需要相同的每节点 GPU 数、连续排列的机内 EP rank，以及可用的 GDAKI 网络。

当前维护三种 benchmark shape：Qwen3.5-35B-A3B、Qwen3.5-122B-A10B、DeepSeek V4 Flash。
这些预设描述单层专家尺寸，不表示 benchmark 会加载完整模型。

许可证：[Apache-2.0](LICENSE)。

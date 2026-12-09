# B300 / SM103 性能测试

[单机 EP8 训练与 decode 汇总](../README.md#blackwell--sm103)

## 测试环境

| 项目 | 配置 |
| --- | --- |
| 硬件 | 每节点 8 张 B300（SM103），机内 NVLink，跨机每卡双 400 Gb/s RoCE |
| WeftMoE | 驱动 580.105.08，CUDA 13.0，PyTorch 2.13.0+cu130，Triton，CUTLASS/CuTe，NCCL 2.29.7 |
| SGLang | SGLang 0.5.20，FlashInfer 0.6.18+cu130，TRT-LLM routed MoE |
| Megatron | Megatron-Core 0.19.0，Transformer Engine 2.20.2，NCCL all-to-all 和 flex / DeepEP 1.2.1 |

EP16 的 DeepEP 使用 NVSHMEM 3.5.19 和[双机 RoCE 补丁](../benchmarks/sm100/deepep-v1.2.1-nvshmem35.patch)。

## 单机 EP8 training / prefill 前向调度

8 卡 B300 上固定 M/N/K 和路由。下表为静态调度相对动态调度的训练前向 kernel p50 耗时降幅。工作区容量为每卡 20480 token。

| Qwen3.5-35B-A3B 每卡 token | BF16 training | NVFP4 training |
| ---: | ---: | ---: |
| 512 | −1.1% | −1.8% |
| 1024 | −0.2% | −0.2% |
| 2048 | 1.4% | 3.3% |
| 8192 | 7.3% | 9.1% |
| 20480 | 6.5% | 9.9% |

35B 每档搜索 16、32、48、64 个 M block 的窗口，7 组路由选型，另取 15 组路由复测。每组 CUDA Graph 回放 16 次，先取最慢 rank 再计算跨路由 p50。种子为 3141，专家路由偏置标准差为 0.5。作业使用 PyTorch 2.13.0+cu130，NCCL 启动日志报告 2.31.2。122B 与 DeepSeek V4 Flash 另测每卡 8192 token。122B 的 BF16 训练前向降低 2.8%，NVFP4 由动态胜出。Flash 的两种精度均由动态胜出。CSV 包含三个模型的逐档耗时、窗口选择和各组复测样本。[实测数据](../benchmarks/sm100/forward-schedule-results.csv) · [调优与启用方式](blackwell.md#单机-training--prefill-的静态调度)

## 单机 EP8 反向调度

### 双 die 亲和与完整 BWD 延迟

CUDA 13.4，单机 EP8，每卡 8192 tokens，权重常驻。固定输入、路由和上游梯度，亲和关、开、开、关各测一轮。每轮预热 4 次、采样 8 次，用 CUDA event 计完整 BWD，每次取最慢 rank。表中为每种配置 16 次的中位数，正值表示亲和开启后耗时增加。[逐次采样](../benchmarks/sm100/backward-die-affinity-results.csv)

| 模型 | 精度 | 关闭（ms） | 开启（ms） | 延迟变化 |
| --- | --- | ---: | ---: | ---: |
| Qwen3.5-35B-A3B | BF16 | 1.432 | 1.429 | -0.2% |
| Qwen3.5-35B-A3B | NVFP4 | 1.519 | 1.527 | +0.5% |
| DeepSeek V4.1 Flash | BF16 | 6.050 | 6.146 | +1.6% |
| DeepSeek V4.1 Flash | NVFP4 | 4.739 | 4.801 | +1.3% |

上表的 NVFP4 实验使用运行时分界。Flash 8K 在双域常驻权重和相同路由下单独复测 12 轮，将 dGrad 的分界编入 kernel 后，完整 BWD 的 p50 从 4.761 ms 降至 4.681 ms，按轮配对的延迟中位数降低 1.66%。

### 分拆与融合调度的历史对照

下表保留移除分拆路径前的同版本对照。

8 卡 B300，CUDA 13.4，每卡 8192 tokens，专家权重常驻，关闭 die 亲和。表中为完整 BWD 延迟，包含 dGrad、dW、通信和 combine，单位 ms。三种调度使用相同输入，按正序和逆序各测一轮。每轮预热 4 次、采样 8 次，每次取最慢 rank，再取 16 次采样的中位数。

| 模型 | 精度 | separate | interleaved | persistent（16 warp） |
| --- | --- | ---: | ---: | ---: |
| Qwen3.5-35B-A3B | BF16 | 1.672 | 1.661 | 1.442 |
| Qwen3.5-35B-A3B | NVFP4 | 1.717 | 1.817 | 1.635 |
| DeepSeek V4.1 Flash | BF16 | 6.973 | 6.438 | 6.230 |
| DeepSeek V4.1 Flash | NVFP4 | 9.227 | 5.050 | 4.807 |

## H4096 / I2048 长序列训练

单机 8×B300，EP8，CUDA 13.4。测单层路由专家，权重常驻，每卡一次提交表中 token 数。训练 FWD 保存反向状态，完整 BWD 返回 dX、dGate、dW1 和 dW2。双 SM tile 宽 256 列，NVFP4 dGrad 使用编译期分界。

表中为关亲和 → 开亲和的延迟 p50，单位 ms。两边使用相同的输入、均匀随机路由、权重和上游梯度，交替先后顺序测 8 轮。每轮每种配置取 2 次采样，每次以最慢 rank 的 CUDA event 为准。变化按未取整的 p50 计算。[逐次采样](../benchmarks/sm100/flash-long-die-affinity.csv)

从仓库根目录复测一档，CSV 分别记录 FWD 和 BWD 的最慢 rank 延迟。

```bash
torchrun --standalone --nproc-per-node=8 benchmarks/sm100/torchrun_flash_die_affinity.py \
  --model GLM-5.3-Flash --tokens 65536 --precision bf16 --output glm-bf16-64k.csv
```

### DeepSeek V4 Flash 长序列

256 个路由专家，每 token 激活 6 个。

| 精度 | 每卡 tokens | FWD（ms） | FWD 变化 | BWD（ms） | BWD 变化 |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16 | 16K | 4.54 → 4.54 | +0.0% | 8.35 → 8.37 | +0.3% |
| BF16 | 64K | 18.04 → 17.66 | -2.1% | 34.99 → 34.39 | -1.7% |
| BF16 | 256K | 77.81 → 76.54 | -1.6% | 143.84 → 138.51 | -3.7% |
| NVFP4 | 16K | 4.07 → 4.06 | -0.1% | 6.14 → 6.15 | +0.2% |
| NVFP4 | 64K | 12.95 → 13.01 | +0.4% | 22.60 → 22.58 | -0.1% |
| NVFP4 | 256K | 50.36 → 50.52 | +0.3% | 89.90 → 89.85 | -0.1% |

### GLM-5.3-Flash

288 个路由专家，每 token 激活 8 个。

| 精度 | 每卡 tokens | FWD（ms） | FWD 变化 | BWD（ms） | BWD 变化 |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16 | 16K | 6.19 → 6.22 | +0.5% | 11.13 → 11.00 | -1.2% |
| BF16 | 64K | 24.48 → 23.30 | -4.8% | 47.60 → 46.00 | -3.4% |
| BF16 | 256K | 103.08 → 103.42 | +0.3% | 189.21 → 184.99 | -2.2% |
| NVFP4 | 16K | 4.78 → 4.76 | -0.4% | 7.88 → 7.90 | +0.3% |
| NVFP4 | 64K | 16.94 → 17.02 | +0.5% | 29.87 → 29.87 | +0.0% |
| NVFP4 | 256K | 65.92 → 66.30 | +0.6% | 118.76 → 118.47 | -0.2% |

## 单机 EP8 decode 专用 kernel

以下为专用调度的历史测量。当前 B300 的三种精度统一使用普通前向调度。

### 跨卡完成信号

单机 8 张 B300，服务容量 512 tokens/rank。每格为 **decode / training kernel 推理** 的 p50 延迟，单位 µs。预热 5 次，采样 20 次，每个样本回放 CUDA Graph 50 次，先取最慢 rank，再取样本中位数。[逐样本延迟及路由摘要](../benchmarks/sm100/decode-pipeline-results.csv)

| 模型 | 精度 | 1 | 16 | 256 | 512 |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen3.5-35B-A3B | BF16 | 32.99 / 44.31 | 54.75 / 65.83 | 78.93 / 84.82 | 105.31 / 110.90 |
| Qwen3.5-35B-A3B | NVFP4 | 30.90 / 42.27 | 32.95 / 45.25 | 62.41 / 68.81 | 90.45 / 98.97 |
| Qwen3.5-122B-A10B | BF16 | 59.66 / 70.89 | 106.36 / 117.69 | 144.09 / 148.79 | 172.77 / 174.40 |
| Qwen3.5-122B-A10B | NVFP4 | 34.59 / 45.11 | 52.31 / 64.63 | 84.52 / 90.07 | 117.58 / 123.72 |
| DeepSeek V4 Flash | BF16 | 91.49 / 103.80 | 217.03 / 228.72 | 315.62 / 329.87 | 360.38 / 369.81 |
| DeepSeek V4 Flash | NVFP4 | 45.66 / 56.42 | 84.04 / 96.98 | 120.24 / 131.68 | 144.99 / 148.70 |

上一版使用的 `%gridid` 会在同一图节点的连续回放中重复。另用 Qwen35B BF16、64 tokens/rank，在两个专家 owner 间逐次切换路由，每次与训练前向比较。上一版 training 和 decode 各在 64 次中错了 63 次；新版两条路径各为 0/64。上一版的计时验证在相同输入连续回放 50 次后才比对输出，漏掉了这个错误。当前实现给工作区的每次集体调用分配序号，源 rank 等所有 owner 完成 FC2 后再复用输入。上一版的延迟仅供历史比较。

当前短序列走公共前向调度，可按相同容量和 token 数测量：

```bash
for model in qwen35b qwen122b flash; do
  for precision in bf16 fp4; do
    benchmarks/sm100/run.sh weft --model "$model" --precision "$precision" \
      --mode decode --tokens 1 16 256 512 --decode-capacity 512
  done
done
```

### 上一版 decode 与 training 的历史测量

此表记录已停用的 SM103 专用 decode 调度。每格为 **decode / training** 的 MoE 前向 p50 延迟，单位 µs。列为每卡输入 token 数。两端都通过公开推理接口执行输入准备、路由分发、专家计算和结果归并。固定最大容量为 512 tokens/rank，以覆盖同一服务容量下的四种 batch 大小。

| 模型 | 精度 | 1 | 16 | 256 | 512 |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen3.5-35B-A3B | BF16 | 35.27 / 43.85 | 56.37 / 65.14 | 78.85 / 84.36 | 104.53 / 111.69 |
| Qwen3.5-35B-A3B | NVFP4 | 32.93 / 41.72 | 35.26 / 45.29 | 62.19 / 69.93 | 87.83 / 98.12 |
| Qwen3.5-122B-A10B | BF16 | 62.19 / 71.26 | 109.32 / 118.42 | 143.19 / 149.05 | 168.85 / 173.49 |
| Qwen3.5-122B-A10B | NVFP4 | 36.99 / 45.16 | 55.78 / 64.55 | 82.08 / 88.86 | 115.36 / 123.62 |
| DeepSeek V4 Flash | BF16 | 96.28 / 105.36 | 219.19 / 228.07 | 314.63 / 328.88 | 353.74 / 367.64 |
| DeepSeek V4 Flash | NVFP4 | 48.42 / 56.64 | 87.01 / 96.63 | 118.59 / 130.87 | 142.49 / 148.18 |

每组使用相同输入、专家权重和带专家偏置的 top-k 路由。每个样本更新输入和路由，轮换新版 decode、首版 decode 和 training 的计时顺序。预热 5 个样本，采样 20 次，每个样本连续回放 CUDA Graph 50 次。CUDA event 测量每次回放的均摊耗时，先取最慢 rank，再对 20 个样本取中位数。每个样本回放后比较 BF16 输出的所有位。NVFP4 权重预先打包，在线激活量化计入耗时。设备驱动 580.105.08，CUDA 13.0，PyTorch 2.13.0+cu130，NCCL 2.31.2。[本轮三方逐样本数据](../benchmarks/sm100/decode-autotune-results.csv) · [首版 decode 的历史测量](../benchmarks/sm100/decode-baseline-results.csv)

上一版测量使用的命令如下。

```bash
for model in qwen35b qwen122b flash; do
  for precision in bf16 fp4; do
    benchmarks/sm100/run.sh weft --model "$model" --precision "$precision" \
      --mode decode --tokens 1 16 256 512 --decode-capacity 512 --compare-training
  done
done
```

### 上一版 profile 与离线搜索

同轮复测的 **新版 decode 延迟（较首版 decode 降低的百分比）** 如下，单位 µs。调参和最终复测使用不同的种子。24 个组合中有 23 个的 p50 降低，Flash BF16 的 256-token 档比首版慢 0.6%。

| 模型 | 精度 | 1 | 16 | 256 | 512 |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen3.5-35B-A3B | BF16 | 35.27（3.6%） | 56.37（3.1%） | 78.85（4.6%） | 104.53（2.2%） |
| Qwen3.5-35B-A3B | NVFP4 | 32.93（6.2%） | 35.26（5.6%） | 62.19（7.3%） | 87.83（10.4%） |
| Qwen3.5-122B-A10B | BF16 | 62.19（2.6%） | 109.32（5.2%） | 143.19（3.4%） | 168.85（2.4%） |
| Qwen3.5-122B-A10B | NVFP4 | 36.99（3.2%） | 55.78（4.5%） | 82.08（6.5%） | 115.36（5.4%） |
| DeepSeek V4 Flash | BF16 | 96.28（0.9%） | 219.19（4.2%） | 314.63（-0.6%） | 353.74（0.8%） |
| DeepSeek V4 Flash | NVFP4 | 48.42（5.7%） | 87.01（3.4%） | 118.59（1.6%） | 142.49（3.7%） |

Nsight Systems 在 rank 0 记录 CUDA Graph 的节点，对固定路由的 10 次回放取中位数。Qwen35B NVFP4 的 1-token 输入准备从两个 kernel 合计 2.94 µs 降到一个 kernel 的 1.50 µs，后续 routed kernel 两次分别为 28.32 和 28.34 µs。Flash BF16 的 512-token routed kernel 耗时 337.35 µs，输入准备 3.26 µs。Nsight 的单 rank 固定路由数据与上表的多路由 EP8 计时分别采集。

另一次插桩回放用设备 `%globaltimer` 记录各 CTA 的启动与路由目录就绪时刻。按 rank 减去最早 CTA 的启动时间，取该 rank 的 CTA 中位数，再取八个 rank 的最大值。Qwen35B NVFP4 的 1-token 目录就绪时间为 8.64 → 7.55 µs。CSV 给出了全部 24 组的两版 profile 与三方端到端采样。

Flash BF16 的 512-token 档从静态 M192 切到动态 M240，512 容量的对称工作区每卡从 411.6 增为 434.1 MiB。另用种子 2808，在实际分配的工作区上交错复测这两套新版 decode 配置，30 个样本、每个样本 50 次回放。512-token 的 p50 为 375.49 / 401.04 µs（M240 / M192），256-token 为 314.00 / 314.45 µs（两者均执行 M128）。

每个形状、精度、长度搜索 12 种 tile M 和调度组合。在 5 个路由样本上交错测量，再用 9 个留出样本确认原配置及两个候选，每个样本回放 40 次。所有候选与保存反向状态的训练前向逐位相等，training 也使用同一参考输出。搜索另测了同专家重复路由、无效槽与零 gate。选择方法与命令见[单机 decode](blackwell.md#单机-decode)。

## 各模型实测

表头中的 token 数均为每 rank 输入量，H 和 I 分别是隐藏维度和专家中间维度。三模型全量基准使用 DeepGEMM 后端。EP8 和 EP16 均已用 CUTLASS 后端复测三个模型两档长度的 BF16 反向，以及 Qwen35B 两种精度的 64-token decode、8192-token prefill 和反向。表中这些配置取复测值。

推理表的框架基线为 SGLang decode 和 Megatron 训练前向（含缓存写入，两种 dispatcher 取较快者）。单机 MegaMoE 从已准备好的输入、路由和权重开始计时。训练表的 FWD、BWD 分别计至输出、梯度就绪。FWD+BWD 为一次完整调用的实测耗时。

### Qwen3.5-35B-A3B

H=2048，I=512，256 experts，top-k=8。

**推理**

| EP | 精度 | 实现 | Decode 64（µs） | Decode 512（µs） | Prefill 8192（ms） | Prefill 20480（ms） |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 8 | BF16 | WeftMoE | 69.52 | 109.64 | 1.306 | 2.983 |
| 8 | BF16 | SGLang / Megatron | 98.37 | 193.77 | 3.944 | 6.145 |
| 8 | BF16 | MegaMoE | 67.90 | 109.63 | 1.221 | 2.861 |
| 8 | NVFP4 | WeftMoE | 49.55 | 99.40 | 1.161 | 2.693 |
| 8 | NVFP4 | SGLang / Megatron | 91.48 | 208.48 | 8.132 | 9.466 |
| 8 | NVFP4 | MegaMoE | 47.23 | 93.94 | 1.075 | 2.517 |
| 8 | MXFP8×MXFP4 | MegaMoE | 47.72 | 99.21 | 1.091 | 2.575 |
| 16 | BF16 | WeftMoE | 173.83 | 331.20 | 3.951 | 9.193 |
| 16 | BF16 | SGLang / Megatron | 306.78 | 539.68 | 7.325 | 14.178 |
| 16 | NVFP4 | WeftMoE | 157.67 | 307.18 | 3.719 | 8.452 |
| 16 | NVFP4 | SGLang / Megatron | 309.17 | 580.93 | 9.770 | 17.094 |

**训练（ms）**

| EP | 精度 | 实现 | FWD 8192 | BWD 8192 | FWD+BWD 8192 | FWD 20480 | BWD 20480 | FWD+BWD 20480 |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | BF16 | WeftMoE | 1.934 | 2.045 | 3.934 | 3.815 | 4.858 | 8.803 |
| 8 | BF16 | Megatron all-to-all | 3.944 | 4.326 | 7.951 | 6.145 | 6.293 | 12.174 |
| 8 | BF16 | Megatron flex | 7.343 | 6.116 | 12.931 | 13.330 | 13.269 | 26.706 |
| 8 | NVFP4 | WeftMoE | 2.280 | 2.248 | 4.629 | 4.779 | 4.955 | 9.704 |
| 8 | NVFP4 | Megatron all-to-all | 8.132 | 7.359 | 15.064 | 9.466 | 8.443 | 16.146 |
| 8 | NVFP4 | Megatron flex | 11.462 | 9.071 | 19.044 | 17.837 | 13.559 | 31.412 |
| 16 | BF16 | WeftMoE | 3.786 | 3.515 | 7.400 | 9.546 | 8.161 | 17.951 |
| 16 | BF16 | Megatron all-to-all | 9.018 | 8.995 | 17.740 | 21.252 | 21.675 | 42.715 |
| 16 | BF16 | Megatron flex | 7.325 | 6.170 | 12.952 | 14.178 | 14.267 | 28.212 |
| 16 | NVFP4 | WeftMoE | 4.358 | 3.653 | 7.987 | 10.566 | 8.405 | 19.059 |
| 16 | NVFP4 | Megatron all-to-all | 10.189 | 9.472 | 19.058 | 22.980 | 22.661 | 45.188 |
| 16 | NVFP4 | Megatron flex | 9.770 | 7.446 | 16.071 | 17.094 | 14.488 | 31.615 |

### Qwen3.5-122B-A10B

H=3072，I=1024，256 experts，top-k=8。

**推理**

| EP | 精度 | 实现 | Decode 64（µs） | Decode 512（µs） | Prefill 8192（ms） | Prefill 20480（ms） |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 8 | BF16 | WeftMoE | 130.43 | 171.02 | 1.866 | 4.388 |
| 8 | BF16 | SGLang / Megatron | 164.58 | 318.60 | 4.782 | 10.051 |
| 8 | BF16 | MegaMoE | 127.82 | 168.15 | 1.756 | 4.268 |
| 8 | NVFP4 | WeftMoE | 74.02 | 127.47 | 1.471 | 3.337 |
| 8 | NVFP4 | SGLang / Megatron | 136.21 | 279.36 | 9.340 | 11.835 |
| 8 | NVFP4 | MegaMoE | 70.82 | 121.54 | 1.344 | 3.236 |
| 8 | MXFP8×MXFP4 | MegaMoE | 69.25 | 115.75 | 1.324 | 3.119 |
| 16 | BF16 | WeftMoE | 206.95 | 433.49 | 5.570 | 13.183 |
| 16 | BF16 | SGLang / Megatron | 345.36 | 717.82 | 7.660 | 17.068 |
| 16 | NVFP4 | WeftMoE | 175.09 | 387.69 | 4.779 | 11.620 |
| 16 | NVFP4 | SGLang / Megatron | 334.31 | 720.42 | 10.483 | 18.353 |

**训练（ms）**

| EP | 精度 | 实现 | FWD 8192 | BWD 8192 | FWD+BWD 8192 | FWD 20480 | BWD 20480 | FWD+BWD 20480 |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | BF16 | WeftMoE | 2.444 | 3.871 | 6.551 | 5.332 | 9.600 | 15.392 |
| 8 | BF16 | Megatron all-to-all | 4.782 | 5.565 | 10.147 | 10.051 | 11.944 | 21.706 |
| 8 | BF16 | Megatron flex | 7.568 | 7.913 | 15.209 | 15.720 | 18.659 | 34.144 |
| 8 | NVFP4 | WeftMoE | 3.023 | 3.665 | 6.604 | 6.375 | 8.325 | 14.560 |
| 8 | NVFP4 | Megatron all-to-all | 9.340 | 7.734 | 15.357 | 11.835 | 11.670 | 23.280 |
| 8 | NVFP4 | Megatron flex | 11.871 | 9.477 | 20.630 | 19.541 | 17.722 | 36.790 |
| 16 | BF16 | WeftMoE | 5.578 | 5.655 | 11.554 | 13.915 | 13.501 | 29.016 |
| 16 | BF16 | Megatron all-to-all | 13.129 | 14.207 | 27.444 | 32.418 | 35.317 | 67.289 |
| 16 | BF16 | Megatron flex | 7.660 | 8.230 | 15.991 | 17.068 | 19.778 | 36.655 |
| 16 | NVFP4 | WeftMoE | 5.656 | 5.520 | 11.339 | 14.955 | 13.332 | 28.110 |
| 16 | NVFP4 | Megatron all-to-all | 14.325 | 14.302 | 27.855 | 33.726 | 34.271 | 67.214 |
| 16 | NVFP4 | Megatron flex | 10.483 | 7.889 | 18.037 | 18.353 | 18.278 | 36.302 |

### DeepSeek V4 Flash

H=4096，I=2048，256 experts，top-k=6。

**推理**

| EP | 精度 | 实现 | Decode 64（µs） | Decode 512（µs） | Prefill 8192（ms） | Prefill 20480（ms） |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 8 | BF16 | WeftMoE | 281.97 | 361.76 | 2.289 | 5.557 |
| 8 | BF16 | SGLang / Megatron | 308.03 | 586.56 | 5.685 | 12.347 |
| 8 | BF16 | MegaMoE | 279.47 | 358.66 | 2.185 | 5.429 |
| 8 | NVFP4 | WeftMoE | 113.55 | 149.93 | 1.367 | 2.997 |
| 8 | NVFP4 | SGLang / Megatron | 230.33 | 431.05 | 8.824 | 13.084 |
| 8 | NVFP4 | MegaMoE | 109.86 | 144.76 | 1.159 | 2.715 |
| 8 | MXFP8×MXFP4 | MegaMoE | 107.15 | 151.18 | 1.269 | 3.002 |
| 16 | BF16 | WeftMoE | 286.55 | 530.76 | 6.106 | 14.444 |
| 16 | BF16 | SGLang / Megatron | 430.80 | 1015.53 | 8.486 | 18.844 |
| 16 | NVFP4 | WeftMoE | 219.60 | 431.44 | 4.819 | 11.273 |
| 16 | NVFP4 | SGLang / Megatron | 372.13 | 919.15 | 9.895 | 17.933 |

**训练（ms）**

| EP | 精度 | 实现 | FWD 8192 | BWD 8192 | FWD+BWD 8192 | FWD 20480 | BWD 20480 | FWD+BWD 20480 |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | BF16 | WeftMoE | 3.084 | 6.052 | 9.281 | 6.838 | 15.211 | 22.934 |
| 8 | BF16 | Megatron all-to-all | 5.685 | 7.690 | 13.094 | 12.347 | 17.305 | 29.539 |
| 8 | BF16 | Megatron flex | 8.664 | 10.236 | 18.731 | 19.399 | 24.342 | 43.325 |
| 8 | NVFP4 | WeftMoE | 3.868 | 5.117 | 8.997 | 7.568 | 11.149 | 18.715 |
| 8 | NVFP4 | Megatron all-to-all | 8.824 | 7.715 | 15.526 | 13.084 | 13.908 | 26.748 |
| 8 | NVFP4 | Megatron flex | 13.161 | 9.755 | 22.124 | 20.936 | 20.310 | 41.112 |
| 16 | BF16 | WeftMoE | 6.408 | 8.314 | 15.554 | 15.599 | 20.495 | 37.635 |
| 16 | BF16 | Megatron all-to-all | 14.427 | 16.908 | 30.687 | 35.380 | 41.913 | 76.957 |
| 16 | BF16 | Megatron flex | 8.486 | 10.612 | 18.776 | 18.844 | 25.765 | 44.572 |
| 16 | NVFP4 | WeftMoE | 6.882 | 7.257 | 14.029 | 16.042 | 17.429 | 33.457 |
| 16 | NVFP4 | Megatron all-to-all | 15.242 | 15.272 | 30.003 | 34.803 | 38.087 | 72.673 |
| 16 | NVFP4 | Megatron flex | 9.895 | 8.683 | 18.372 | 17.933 | 20.391 | 38.418 |

## 数值验证

BF16 和 NVFP4 均通过 EP1 对 EP8、EP16 的训推前向逐位检查。固定 EP 和整批输入后，四个梯度重跑逐位相等。Qwen35B、2048 tokens/rank 的 BF16 输出及梯度对照 PyTorch，最大相对 L2 误差为 EP8 的 9.49×10⁻⁵ 和 EP16 的 1.15×10⁻⁴。[数值测试](../tests/torchrun_sm100_training_invariance.py)

## 计时与复现

每个样本包含专家计算和通信，取最慢 rank 的延迟，再对样本取 p50。两端使用相同路由。Decode 固定 64 或 512 tokens/rank，预热 5 次、采样 20 次，每个样本回放 50 次 CUDA Graph。Prefill 和训练的输入长度围绕 8192 或 20480 tokens/rank 波动，预热 10 次、采样 30 次。BWD 计至梯度就绪。NVFP4 推理预先打包权重。

在仓库根目录执行以下命令。精度参数取 `bf16` 或 `fp4`（NVFP4）。

```bash
precision=bf16
benchmarks/sm100/run.sh weft --model qwen35b --precision "$precision" --mode decode --tokens 64
benchmarks/sm100/run.sh weft --model qwen35b --precision "$precision" --mode prefill --tokens 8192
benchmarks/sm100/run.sh weft-training --model qwen35b --precision "$precision" --backward-only --tokens 8192 --warmups 10 --samples 30
```

三种模型均可通过 `--model qwen35b|qwen122b|flash` 选择。运行全部模型及 token 档位时使用下列命令。双机在两台机器上分别执行，网络配置见下节。

```bash
benchmarks/sm100/run_matrix.sh benchmarks/results/b300/weft weft
benchmarks/sm100/run_matrix.sh benchmarks/results/b300/sglang sglang
MEGATRON_DISPATCHER=alltoall benchmarks/sm100/run_matrix.sh benchmarks/results/b300/alltoall megatron
MEGATRON_DISPATCHER=flex benchmarks/sm100/run_matrix.sh benchmarks/results/b300/flex megatron
```

### 每卡双路 400G RoCE

EP16 使用 NCCL GIN/GDAKI。实测的 `mlx5_bond_0..7` 各绑定一张 GPU 的两个端口。以下命令构建带有 RoCE 源端口分流补丁的 NCCL，启动脚本会从该目录加载它。

```bash
git clone --depth 1 --branch v2.29.7-1 https://github.com/NVIDIA/nccl.git build/nccl-2.29.7
git -C build/nccl-2.29.7 apply "$PWD/benchmarks/sm100/nccl-2.29.7-gdaki-roce-entropy.patch"
CUDA_HOME=/usr/local/cuda-13.0 make -C build/nccl-2.29.7 -j32 src.build \
    BUILDDIR="$PWD/build/sm100-b300/nccl-gdaki" NVCC_GENCODE='-gencode=arch=compute_103,code=sm_103'
```

双机分别设置 `NODE_RANK=0` 和 `1`，并导出相同的 `NNODES=2`、`MASTER_ADDR`（节点 0 的地址）和 `MASTER_PORT`，再运行上述 benchmark。可用 `benchmarks/sm100/run.sh weft-gin --mib 64 --iterations 50` 检查双端口传输。

## 单机 EP8 双 die 亲和

8 张 B300（SM103，148 SM/卡），宿主驱动 580.105.08，CUDA 13.4.92，用户态兼容驱动 615.71.09，PyTorch 2.13.0+cu130，Triton 3.7.1，NCCL 2.31.2。Qwen3.5-35B-A3B 使用 H2048、I512、256 专家、top-8；V4.1 Flash 使用 H5120、I2304、384 专家、top-6。

### 普通行序和双地址 dGrad

BF16，单层算子端到端延迟，单位 ms。每个样本取最慢 rank，再取 p50。两组使用相同路由，通过 `WEFTMOE_SM103_DIE_AFFINITY` 切换亲和放置与调度。

| 训练 | 每卡 tokens | 普通行序，关 | 普通行序，开 | 开启后耗时变化 |
| --- | ---: | ---: | ---: | ---: |
| Qwen35B BWD | 8192 | 2.036 | 2.174 | +6.8% |
| Flash 训练 FWD，权重常驻 | 8192 | 3.861 | 3.862 | +0.0% |
| Flash 训练 FWD，权重常驻 | 32768 | 14.630 | 14.449 | -1.2% |
| Flash BWD | 8192 | 8.135 | 10.484 | +28.9% |
| Flash BWD | 32768 | 34.295 | 40.219 | +17.3% |

训练预热 3 次、测 7 次。训练 FWD 保存反向所需的 tape。亲和模式在计时前准备权重。此表使用全缓冲区初始化，尾部初始化的对照见下节。表中 BWD 使用按专家分域并回拷 dW 的实现，在完成前向并同步后起表，包含四项梯度。32K 指每卡名义 32768 tokens，训练样本实际为 26450–41105。反序复测 Flash 32K BWD，关 → 开为 34.505 → 40.054 ms。

改为整卡调度、dW 直接写最终梯度后，Flash BF16 BWD 在每卡固定 8192 和 32768 tokens 的 16 批同路由轮换测试中，亲和关 / 开的 p50 分别为 8.749 / 8.741 ms 和 35.050 / 35.688 ms。

BF16 dGrad 复用前向的双域权重和 74/74 动态任务队列。单机 B300 EP8，16 批相同路由，三种调度按正反顺序轮换，各取最慢 rank。下表为共用前向队列相对基线的配对耗时变化，负值表示更快。FC1、FC2 用 CUDA event 单独计时，完整 BWD 另行测量。

| 模型 | 每卡 tokens | FC1 dGrad 比整卡 | FC2 dGrad 比整卡 | 完整 BWD 比整卡 | 完整 BWD 比固定 74/74 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen35B | 8192 | −0.78% | +0.35% | +0.41% | +0.25% |
| Flash | 8192 | −5.18% | −1.61% | −1.92% | −0.74% |
| Flash | 32768 | −0.26% | −0.38% | −2.11% | −1.86% |

Flash 8K 完整 BWD 相对整卡的配对变化 95% bootstrap 区间为 [−2.45%, −1.34%]，相对固定 74/74 为 [−1.31%, −0.38%]。Flash 32K 相对整卡为 [−6.81%, −0.50%]，相对固定分工的区间跨零。Qwen35B 8K 的完整 BWD 差异也在波动范围内。[逐样本数据](../benchmarks/sm100/dgrad-columns-bf16.csv)

| V4.1 Flash 推理 | 每卡 tokens | 普通行序，关 | 普通行序，开 |
| --- | ---: | ---: | ---: |
| prefill | 8192 | 3.261 | 3.107 |
| prefill | 32768 | 12.300 | 11.569 |
| decode | 64 | 0.560 | 0.502 |
| decode | 256 | 0.597 | 0.582 |

推理各列都复用常驻权重，预热 4 次、测 9 次，decode 每个样本回放 CUDA Graph 50 次。64 和 256 token 的默认关闭路径用静态调度，开启亲和使用动态调度。两边均采用动态调度时，普通行序的关 → 开分别为 0.514 → 0.502 ms、0.590 → 0.582 ms。[逐样本数据](../benchmarks/sm100/die-affinity-rows-bf16.csv)

[历史无亲和基线](../benchmarks/sm100/die-affinity-results.csv) · [亲和对照脚本](../benchmarks/sm100/run_die_affinity.sh) · [启用与缓存](blackwell.md#b300-双-die-亲和)

### Flash 训练前向与 prefill

开启亲和时，训练、prefill 和 decode 均直接读取已发布的双域权重。关闭亲和时，BF16 直接读取普通参数。

在上述 Flash BF16 EP8 形状上，按同一批输入与路由轮换调用 prefill、训练前向和关闭反向状态保存的训练前向。使用常驻权重，每档预热整条路由，另预热 4 批、测量 12 批。各路径前向输出逐位一致。下表为全量初始化时各批最慢 rank 的端到端 p50（ms），亲和开关用相同的路由。

| 每卡 tokens | 亲和 | prefill | 训练 FWD，跳过反向状态保存 | 训练 FWD，保存反向状态 |
| ---: | --- | ---: | ---: | ---: |
| 8192 | 关 | 3.334 | 3.313 | 4.168 |
| 8192 | 开 | 3.111 | 3.096 | 4.001 |
| 32768 | 关 | 13.193 | 12.803 | 14.985 |
| 32768 | 开 | 12.283 | 12.131 | 14.588 |

关闭亲和时，在单独的 CUDA event 诊断中，稳定路由编号、计数归约到 CPU 取回行数的区间，8K / 32K 分别为 0.38 / 0.36 ms；缓冲区分配和初始化为 0.31 / 1.20 ms。融合调用开启保存后，同路由配对增加 0.22 / 0.62 ms。各阶段取最慢端到端 rank 上的时间，分别计算中位数。两块 BF16 缓冲区保存每条专家路由的输入 X 和 FC1 的 gate/up，含填充每卡合计约 0.95 / 3.58 GiB。

训练现在只初始化各专家尾部的填充行。实测 Flash BF16 EP8，关闭亲和，在同一批输入上轮流运行全量和尾部初始化，每档 12 个计时样本。8K 训练 FWD 从 4.124 降至 3.836 ms，32K 从 14.667 降至 13.304 ms。输出及抽查的四项梯度逐位一致，覆盖空专家和无效路由。[同路由逐样本数据](../benchmarks/sm100/flash-bf16-forward-save.csv)

### Flash 训练前向的路由槽位

单机 B300 EP8，Flash BF16，384 个专家，top-6，关闭 die 亲和。每卡固定 8K 或 32K tokens，tile 为 M240/N128/K64。训练 dispatch 复用稳定排序得到的源端专家边界，直接向 owner 发布计数。训练仍按实际接收行数分配反向缓存。

| 同路由配对测量 | 每卡 8K | 每卡 32K |
| --- | ---: | ---: |
| 源端准备，稳定编号 / 仅计数（µs） | 55.4 / 10.4 | 79.1 / 17.0 |
| 相同 CTA 起始偏移下写路由目录，读稳定编号 / 原子领取（µs，每 CTA） | 2.14 / 0.69 | 18.00 / 15.73 |
| 完整训练 FWD，前置准备相同，仅切换槽位分配，稳定减原子（ms） | 0.026 | 0.118 |
| 完整训练 FWD，复用计数相对修改前节省的时间（ms） | 0.021 | −0.169 |
| 完整训练 FWD，稳定编号相对仅计数并原子领取多用的时间（ms） | 0.093 | 0.416 |

两种槽位策略都保存 X、gate/up、路由权重和来源。源端准备以 CUDA Graph 测量，取最慢 rank。目录写入用 GPU 计时器包围同一写入循环，取各 rank 的 CTA 中位数再取 rank 中位数。端到端测 24 批不同路由，正反顺序各跑一轮，每次取最慢 rank，再按路由计算配对差值。仅切换槽位分配的配对差值 95% bootstrap 区间分别为 [−0.004, 0.063] 和 [−0.265, 0.443] ms。32K 消除重复计数的端到端变化也在波动范围内。原子领取仅用于诊断，训练采用稳定编号。[逐样本数据](../benchmarks/sm100/flash-bf16-slot-assignment.csv)

## NVFP4 训练的 X 与 dY 量化

单机 B300 EP8，每卡 8,192 tokens，top-8，关闭双 die 亲和，权重常驻。每组使用相同的 20 批热点路由（偏置标准差 0.5），预热 4 步。每批取最慢 rank，再取中位数，单位 ms。整步单独计时。

| 模型 | Xᵀ 在何时生成 | dY 传输精度 | FWD | BWD | 整步 |
| --- | --- | --- | ---: | ---: | ---: |
| GLM-5.3-Flash | FWD | BF16 | 3.401 | 5.076 | 8.537 |
| GLM-5.3-Flash | BWD | NVFP4 | 2.521 | 6.291 | 8.843 |
| GLM-5.3-Flash | BWD | BF16 | 2.396 | 6.200 | 8.578 |
| Qwen3.5-35B-A3B | FWD | BF16 | 1.758 | 1.915 | 3.718 |
| Qwen3.5-35B-A3B | BWD | NVFP4 | 1.693 | 2.152 | 3.828 |
| Qwen3.5-35B-A3B | BWD | BF16 | 1.725 | 2.156 | 3.859 |

表中 dY 以 NVFP4 传输的实验用 16 个 warp 在源端量化 X 和 dY，FWD 保存行向 X，BWD 在专家端生成 Xᵀ 和 dYᵀ。表中的时间包含这些改动的共同影响。

生产路径传输原始 BF16 dY，在专家端独立量化两个方向。EP2 数值对照中，从行向 FP4 dY 重量化得到的 dW2，与按相同顺序量化的独立参考逐位一致。若参考改为从 BF16 dY 独立沿 token 量化，dW2 的相对 L2 差异为 14.69%（H1024，默认尺度）和 14.64%（H512，非默认尺度）。两组均为 I256、每卡 36 tokens 的算子测试。

## Blockwise FP8

### 单机 EP8 三种精度训练对照

B300、CUDA 13.4、PyTorch 2.13.0+cu130、NCCL 2.31.2。每卡 8,192 tokens，top-8，开启 batch-invariant，关闭 die 亲和。BF16 X 和 dY 在需要时在线量化，权重常驻，dW 输出 BF16。基线 FP8 使用 1×128 激活、128×128 权重和两级 BWD。当前 FP8 使用 1×32 激活、32×32 权重和四级 BWD，单份 32 行 SwiGLU 缓冲，每 CTA 占用 183 KiB 共享内存。

每个模型使用相同的 20 批路由，FWD、BWD 均等到 GPU 完成。正序、逆序各跑一轮，表中为两轮最慢 rank P50 的均值，单位 ms。整层单独计时。[分轮结果](../benchmarks/sm100/training-block32-comparison.csv)

| 模型（H/I/E） | 精度 | FWD 基线 → 当前 | BWD 基线 → 当前 | 整层基线 → 当前 | 整层耗时变化 |
| --- | --- | ---: | ---: | ---: | ---: |
| GLM-5.3-Flash（4096/2048/288） | BF16 | 3.931 → 3.710 | 6.114 → 6.069 | 10.061 → 9.784 | -2.8% |
| GLM-5.3-Flash（4096/2048/288） | FP8 | 3.717 → 3.596 | 7.884 → 7.355 | 11.449 → 10.973 | -4.2% |
| GLM-5.3-Flash（4096/2048/288） | NVFP4 | 2.466 → 2.512 | 6.331 → 6.318 | 8.822 → 8.731 | -1.0% |
| Qwen3.5-35B-A3B（2048/512/256） | BF16 | 1.873 → 1.870 | 1.969 → 1.968 | 3.822 → 3.824 | +0.1% |
| Qwen3.5-35B-A3B（2048/512/256） | FP8 | 2.226 → 2.256 | 2.478 → 2.675 | 4.698 → 4.917 | +4.7% |
| Qwen3.5-35B-A3B（2048/512/256） | NVFP4 | 1.700 → 1.708 | 2.142 → 2.149 | 3.859 → 3.866 | +0.2% |

### 1×128 激活与 128×128 权重

8 张 B300，EP8、NVLink，CUDA Toolkit 13.4、PyTorch 2.13.0+cu130、NCCL 2.31.2、Triton 3.7.1。输入为 BF16，FP8 激活在线按 1×128 量化，128×128 块量化权重常驻。FWD 保存反向状态，BWD 从预先生成的 tape 开始并输出 BF16 权重梯度。BF16 前向和 prefill 使用此前保存的同路由样本，两种精度的 BWD 均在本轮测量。预热 4 次、采样 9 次，取每批最慢 rank 同步耗时的中位数，单位 ms。[逐样本耗时与路由摘要](../benchmarks/sm100/block-fp8-results.csv)

另用上节的 20 批 EP8 热点路由复测 dY 量化位置，保持 X 在源端量化、Xᵀ 在 BWD 生成。下表为完整 BWD 的最慢 rank 中位数（ms），当前实现使用专家端量化。

| 模型 | dY 源端行量化 | dY 专家端独立量化两个方向 |
| --- | ---: | ---: |
| GLM-5.3-Flash | 6.381 | 7.589 |
| Qwen3.5-35B-A3B | 1.989 | 2.519 |

| 模型 | tokens/rank | 双 die 亲和 | BF16 FWD | FP8 FWD | BF16 BWD | FP8 BWD |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Qwen3.5-35B-A3B | 256 | 关 | 0.61 | 0.79 | 0.30 | 0.67 |
| Qwen3.5-35B-A3B | 8,192 | 关 | 2.07 | 2.23 | 1.96 | 1.97 |
| GLM-5.3-Flash | 8,192 | 关 | 3.60 | 3.69 | 6.01 | 6.48 |
| GLM-5.3-Flash | 8,192 | 开 | 3.83 | 3.76 | 5.95 | 6.47 |
| GLM-5.3-Flash | 16,384 | 关 | 6.34 | 6.29 | 12.31 | 11.81 |
| GLM-5.3-Flash | 16,384 | 开 | 6.03 | 6.12 | 11.80 | 11.78 |

Qwen 使用 H2048、I512、E256，GLM 使用 H4096、I2048、E288，均为 top-8。FP8 反向在共享内存中按四列重编码 dW 的输入，按专家输入的就绪状态合并 dW 取数栅栏。

| Qwen tokens/rank | Megatron BF16 FWD（all-to-all） | Megatron BF16 BWD（all-to-all） | BF16 prefill | FP8 prefill |
| ---: | ---: | ---: | ---: | ---: |
| 256 | 3.58 | 4.73 | 0.20 | 0.45 |
| 8,192 | 3.88 | 5.04 | 1.33 | 1.85 |

单卡单测 GLM FC1 的 gate 和 up，36 个专家、每专家 1,920 行。相同操作数下，WeftMoE 双 SM FP8 为 1.346 ms，PyTorch grouped BF16 为 1.478 ms，PyTorch grouped MXFP8 为 0.921 ms。测量包括 GEMM 和写回，输入已量化，PyTorch MXFP8 使用预展开的 E8M0 尺度。[独立 GEMM 测试](../benchmarks/sm100/block_fp8_gemm.py)

GPU trace 单独统计融合主 kernel。双 die 亲和关闭，同路由五批，每批取最慢 rank，再取中位数，单位 ms。主 kernel 包含通信、GEMM、内部量化与写回，输入端的在线量化另计。

| 模型 | tokens/rank | BF16 FWD | FP8 FWD | BF16 BWD | FP8 BWD |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5-35B-A3B | 256 | 0.42 | 0.22 | 0.24 | 0.43 |
| Qwen3.5-35B-A3B | 8,192 | 1.35 | 1.47 | 1.90 | 1.84 |
| GLM-5.3-Flash | 8,192 | 3.31 | 2.93 | 5.93 | 6.14 |

复用同一份训练 tape，交替回放两版 FP8 反向主 kernel。8K 下，Qwen 从 2.56 降至 1.68 ms，GLM 从 10.32 降至 6.16 ms。GLM 8K 另在 rank 0 每八个 CTA 抽取一个，用设备时钟测量。每 CTA 在 FC2 dGrad 后累计执行 SwiGLU 与量化的时间中位数由 2.48 降至 1.45 ms，BF16 为 0.72 ms。不同 warpgroup 的时间可重叠。

Qwen 256 tokens 的反向仍有跨 rank 等待。在单独插桩的 rank 0 上，参与 combine 的两个抽样 CTA 等待对端 dX 就绪的时间中位数为 FP8 291 µs、BF16 17 µs。发布信号及本地读取、归约和写回合计分别为 15 和 18 µs。

H512、I256、64 experts、top-4 下，在 128 至 8,192 个总 token 的七组负载上覆盖全部六档 M。EP1 与 EP8 交换训推角色，前向逐位一致。同 EP 重放的 dX、dGate、dW1、dW2 逐位一致，双 die 亲和开、关均通过。

```bash
torchrun --standalone --nproc-per-node=8 benchmarks/sm100/torchrun_training.py \
  --backend weft --precision fp8 --model flash --experts 288 --top-k 8 \
  --tokens 8192 16384 --token-std-fraction 0 --warmups 4 --samples 9 --forward-only
```

将 `--forward-only` 换成 `--backward-only` 测反向。独立 GEMM 使用 `python -m benchmarks.sm100.block_fp8_gemm`。

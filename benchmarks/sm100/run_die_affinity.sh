#!/usr/bin/env bash
# Single-node, EP8 comparisons. Run inside the CUDA 13.4 environment.
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
out=${1:?Pass the output directory for the raw benchmark logs}
mkdir -p "$out"
export NNODES=1 NPROC_PER_NODE=8
for model in qwen35b v41flash; do
  shape=(--model qwen35b)
  if [[ $model == v41flash ]]; then
    shape=(--model flash --hidden 5120 --intermediate 2304 --experts 384 --top-k 6)
  fi
  for precision in bf16 fp4; do
    order=(0 1)
    if [[ $precision == fp4 ]]; then order=(1 0); fi
    for mode in train forward backward prefill decode; do
      case $mode in
        train)    args=(weft-training --tokens 8192);;
        forward)  args=(weft-training --tokens 8192 --forward-only);;
        backward) args=(weft-training --tokens 8192 --backward-only);;
        prefill)  args=(weft --mode prefill --tokens 8192);;
        decode)   args=(weft --mode decode --tokens 16 64 --replays 30);;
      esac
      for affinity in "${order[@]}"; do
        sleep "${COOLDOWN_SECONDS:-5}"
        WEFTMOE_SM103_DIE_AFFINITY=$affinity bash "$here/run.sh" "${args[@]}" \
          "${shape[@]}" --precision "$precision" --samples 9 --warmups 4 \
          >"$out/$model-$precision-$affinity-$mode.log" 2>&1
      done
      if [[ $mode == decode ]]; then
        sleep "${COOLDOWN_SECONDS:-5}"
        WEFTMOE_SM103_DIE_AFFINITY=0 bash "$here/run.sh" "${args[@]}" --dynamic-decode \
          "${shape[@]}" --precision "$precision" --samples 9 --warmups 4 \
          >"$out/$model-$precision-dynamic-decode.log" 2>&1
      fi
    done
  done
done

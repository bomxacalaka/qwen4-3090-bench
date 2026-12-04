#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo "Usage: $0 {selective|baseline} MODEL_DIRECTORY" >&2
    echo "Optional environment: GPU_DEVICE, PORT, CONTAINER_NAME, TRITON_CACHE_DIR" >&2
    exit 2
}

[[ $# == 2 && -f $2/config.json && -f $2/model.safetensors.index.json ]] || usage
model_dir=$(cd -- "$2" && pwd -P)
case "$1" in
    selective)
        gpu_util=0.97
        offload=(--cpu-offload-gb 2.125 --cpu-offload-params w2_weight)
        ;;
    baseline)
        gpu_util=0.96
        offload=(--cpu-offload-gb 2)
        ;;
    *) usage ;;
esac

cache_dir=${TRITON_CACHE_DIR:-.triton-cache}
mkdir -p -- "$cache_dir"
cache_dir=$(cd -- "$cache_dir" && pwd -P)
gpu_device=${GPU_DEVICE:-0}
port=${PORT:-18949}
container_name=${CONTAINER_NAME:-qwen4-3090-bench}
image=vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286

exec docker run --rm --detach --name "$container_name" \
    --gpus "device=$gpu_device" --memory=32g --memory-swap=64g --shm-size=1g \
    -p "127.0.0.1:$port:8000" \
    --mount "type=bind,source=$model_dir,target=/model,readonly" \
    --mount "type=bind,source=$cache_dir,target=/triton-cache" \
    -e TRITON_CACHE_DIR=/triton-cache \
    -e PYTORCH_ALLOC_CONF=pinned_max_round_threshold_mb:1024 \
    -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
    "$image" /model \
    --served-model-name qwen4-nvfp4 --trust-remote-code \
    --quantization modelopt_mixed --load-format safetensors --language-model-only \
    --max-num-seqs 1 --max-model-len 131072 --max-num-batched-tokens 2048 \
    --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1]}' \
    --gpu-memory-utilization "$gpu_util" "${offload[@]}" \
    --disable-flashinfer-autotune --kv-cache-dtype fp8_e4m3 \
    --attention-config.indexer_kv_dtype bf16 --reasoning-parser qwen4 \
    --enable-auto-tool-choice --tool-call-parser qwen4

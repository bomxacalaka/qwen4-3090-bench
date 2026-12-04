#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 ]]; then
    echo "Usage: $0 CONTAINER [GPU_INDEX_OR_UUID]" >&2
    exit 2
fi

pid=$(docker inspect --format '{{.State.Pid}}' "$1")
[[ "$pid" =~ ^[1-9][0-9]*$ ]] || { echo "Container is not running." >&2; exit 1; }
gpu_device=${2:-0}
cgroup="/sys/fs/cgroup$(awk -F: '$1 == "0" {print $3}' "/proc/$pid/cgroup")"
[[ -r "$cgroup/memory.stat" ]] || { echo "A readable cgroup v2 memory.stat is required." >&2; exit 1; }

echo "sample,gpu_used_mib,host_anon_shmem_bytes,host_cgroup_total_bytes"
for ((sample=0; ; sample++)); do
    total=$(<"$cgroup/memory.current") || break
    private=$(awk '$1 == "anon" || $1 == "shmem" {sum += $2} END {printf "%.0f", sum}' "$cgroup/memory.stat") || break
    vram=$(nvidia-smi -i "$gpu_device" --query-gpu=memory.used --format=csv,noheader,nounits)
    echo "$sample,$vram,$private,$total"
    sleep 1
done

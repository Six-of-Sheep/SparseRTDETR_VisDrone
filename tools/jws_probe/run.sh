#!/usr/bin/env bash
set -euo pipefail

contract="$1"
python="$2"
root="$(dirname "$contract")"
campaign="$(dirname "$root")"
script_root="$(cd -- "$(dirname -- "$0")" && pwd)"
export PYTHONHASHSEED=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

# The creation of this directory reserves this specific production attempt.
mkdir "$root/formal_once"
start=$(date -u +%Y-%m-%dT%H:%M:%SZ)
finish() {
    code=$?
    set +e
    local used
    used=$(du --block-size=1 -s "$campaign" | cut -f1)
    if [ "$code" -eq 0 ] && [ "$used" -ge 1073741824 ]; then
        code=95
    fi
    printf 'exit=%s\nstarted_utc=%s\nfinished_utc=%s\ncampaign_allocated_bytes=%s\n' \
        "$code" "$start" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$used" > "$root/EXIT_022.txt"
    exit "$code"
}
trap finish EXIT

"$python" -B -c 'import sys; print("python="+sys.executable); assert sys.executable==sys.argv[1]' "$python"
nvidia-smi --query-gpu=index,name,memory.total,memory.used,utilization.gpu --format=csv
gpu_pids="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)"
test -z "$gpu_pids"
df -PB1 "$root"
gpu_timeout=$("$python" -B -c 'import json,sys; print(int(json.load(open(sys.argv[1]))["max_job_elapsed_seconds"])-15)' "$contract")
test "$gpu_timeout" -gt 0
timeout --signal=TERM --kill-after=10s "$gpu_timeout"s "$python" -B "$script_root/infer.py" "$contract"
CUDA_VISIBLE_DEVICES="" "$python" -B "$script_root/analyze.py" "$contract"

cd -- "$root"
sha256sum \
    CONTRACT_022.json SAMPLE_022.json ACCESS_022.json ACCEPTANCE_022.json \
    INFERENCE_022.json ROWS_022.jsonl RIDGE_022.json OOF_022.json \
    RESULT_022.json ANALYSIS_022.json > SHA256_022.txt

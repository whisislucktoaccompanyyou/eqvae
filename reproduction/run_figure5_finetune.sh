#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

if (( $# > 1 )) || [[ -n "${1:-}" && "$1" != --smoke-only ]]; then
    echo "用法 bash reproduction/run_figure5_finetune.sh [--smoke-only]" >&2
    exit 2
fi

python=/home/WVK/anaconda3/bin/python
export CUDA_VISIBLE_DEVICES
CUDA_VISIBLE_DEVICES=$(nvidia-smi -i 1 --query-gpu=uuid --format=csv,noheader)
export PYTHONPATH="$PWD/reproduction/python"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TZ=Asia/Shanghai

mkdir -p reproduction/logs
exec 9>reproduction/logs/figure5_finetune.lock
flock -n 9 || { echo "Figure 5 fine-tuning is already running"; exit 1; }

microbatch=${MICROBATCH:-2}
echo "Figure 5 phase smoke ($(date -Is))"
if ! "$python" -u reproduction/figure5_finetune.py --smoke --microbatch "$microbatch"; then
    echo "Figure 5 smoke test failed" >&2
    exit 1
fi
if [[ "${1:-}" == --smoke-only ]]; then
    exit 0
fi

echo "Figure 5 phase train ($(date -Is))"
"$python" -u reproduction/figure5_finetune.py --microbatch "$microbatch"
echo "Figure 5 phase validate ($(date -Is))"
"$python" -u reproduction/figure5_finetune.py --validate
echo "Figure 5 phase complete ($(date -Is))"

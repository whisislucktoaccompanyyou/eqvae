#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

mkdir -p reproduction/logs
exec 9>reproduction/logs/figure5_dit_quick.lock
flock -n 9 || { echo "Figure 5 DiT job is already running" >&2; exit 1; }
python=/home/WVK/anaconda3/bin/python
export CUDA_VISIBLE_DEVICES
CUDA_VISIBLE_DEVICES=$(nvidia-smi -i 1 --query-gpu=uuid --format=csv,noheader)
export PYTHONPATH="$PWD/reproduction/python"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=8
export TF_NUM_INTRAOP_THREADS=8 TF_NUM_INTEROP_THREADS=2 TZ=Asia/Shanghai

for phase in generate adm render; do
    echo "Figure 5 phase $phase ($(date -Is))"
    "$python" -u reproduction/figure5_dit_quick.py "$phase"
done
echo "Figure 5 complete ($(date -Is))"

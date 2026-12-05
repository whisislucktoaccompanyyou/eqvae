#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

python=/home/WVK/anaconda3/bin/python
root=$PWD
gpu_uuid=$(nvidia-smi -i 1 --query-gpu=uuid --format=csv,noheader)
export CUDA_VISIBLE_DEVICES="$gpu_uuid"
export PYTHONPATH="$root/reproduction/python"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=8 TF_NUM_INTRAOP_THREADS=8 TF_NUM_INTEROP_THREADS=2
export TZ=Asia/Shanghai

mkdir -p reproduction/logs
exec 9>reproduction/logs/table1_gfid.lock
flock -n 9 || { echo '表 1 gFID 任务已占用 GPU 1 锁' >&2; exit 1; }

work="$root/reproduction/results/table1-gfid"
if [[ ${1:-} == --smoke ]]; then
    work=$(mktemp -d "$root/reproduction/results/table1-gfid-smoke.XXXXXX")
    echo "预检输出 $work"
    for stage in encode train sample adm; do
        "$python" -u reproduction/table1_gfid.py "$stage" "$work/sd" --vae sd --smoke
    done
    exit
fi
if (( $# != 0 )); then
    echo '用法 bash reproduction/run_table1_gfid.sh [--smoke]' >&2
    exit 2
fi

echo "$(date -Is) 表 1 gFID 开始，物理 GPU 1，DiT-B/2 两组各 400K 步、各生成 50K 张"
for variant in sd eq; do
    for stage in encode train sample adm; do
        echo "$(date -Is) $variant $stage"
        "$python" -u reproduction/table1_gfid.py "$stage" "$work/$variant" --vae "$variant"
    done
done
"$python" -u reproduction/table1_gfid.py tables "$work"
echo "$(date -Is) 表 1 和表 2 数据表已完成"

#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

python=/home/WVK/anaconda3/bin/python
log=reproduction/logs/figure5_dit_1h.log
lock=reproduction/logs/figure5_dit_quick.lock
results=reproduction/results/figure5-dit-1h

export PYTHONPATH="$PWD/reproduction/python"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=8
export TF_NUM_INTRAOP_THREADS=8 TF_NUM_INTEROP_THREADS=2 TZ=Asia/Shanghai

case "${1:-start}" in
    start)
        if [[ -f "$results/complete" ]]; then
            echo "图 5 续训和评测已完成。结果位于 $results"
            exit
        fi
        mkdir -p reproduction/logs
        exec 9>>"$lock"
        if ! flock -n 9; then
            echo "已有图 5 DiT 任务正在运行。"
            exit
        fi
        nohup setsid --fork bash reproduction/figure5_dit_1h_job.sh run \
            </dev/null >>"$log" 2>&1
        echo "已提交图 5 后台任务。日志位于 $log"
        ;;
    logs)
        exec tail -n 30 -F "$log"
        ;;
    status)
        if [[ -f "$results/complete" ]]; then
            echo "图 5 已完成。结果位于 $results"
        elif [[ -f "$lock" ]] && ! flock -n -E 75 "$lock" true; then
            echo "有图 5 DiT 任务正在运行。"
        elif [[ -f "$log" ]]; then
            echo "图 5 续训任务已退出，详情见日志末尾。"
        else
            echo "图 5 续训尚未启动。"
        fi
        if [[ -f "$log" ]]; then
            tail -n 8 "$log"
        fi
        ;;
    preflight)
        CUDA_VISIBLE_DEVICES= "$python" -u reproduction/figure5_dit_1h.py preflight
        ;;
    run)
        flock -n 9
        export CUDA_VISIBLE_DEVICES
        CUDA_VISIBLE_DEVICES=$(nvidia-smi -i 1 --query-gpu=uuid --format=csv,noheader)
        echo "Figure 5 phase continue, GPU 1 ($CUDA_VISIBLE_DEVICES), $(date -Is)"
        "$python" -u reproduction/figure5_dit_1h.py generate
        for phase in adm render; do
            echo "Figure 5 phase $phase ($(date -Is))"
            "$python" -u reproduction/figure5_dit_quick.py "$phase" --output "$results"
        done
        touch "$results/complete"
        echo "Figure 5 complete ($(date -Is)). 结果位于 $results"
        ;;
    *)
        echo "用法：bash reproduction/figure5_dit_1h_job.sh [start|logs|status|preflight]" >&2
        exit 2
        ;;
esac

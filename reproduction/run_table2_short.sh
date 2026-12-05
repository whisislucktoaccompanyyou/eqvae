#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

python=${TABLE2_PYTHON:-/home/WVK/anaconda3/bin/python}
log=reproduction/logs/table2_short.log
lock=reproduction/logs/table2_short.lock
output="$PWD/reproduction/results/table2-short"
export PYTHONPATH="$PWD/reproduction/python"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=8
export TF_NUM_INTRAOP_THREADS=8 TF_NUM_INTEROP_THREADS=2 TZ=Asia/Shanghai

case "${1:-status}" in
    start)
        mkdir -p reproduction/logs
        if [[ -f "$output/table2_results.md" ]]; then
            echo "表 2 已完成，结果见 $output/table2_results.md"
        elif ! flock -n "$lock" true; then
            echo "表 2 已在后台运行"
        else
            nohup setsid --fork bash reproduction/run_table2_short.sh run </dev/null >>"$log" 2>&1
            echo "表 2 已提交至 GPU 1，日志见 $log"
        fi
        ;;
    preflight)
        CUDA_VISIBLE_DEVICES='' "$python" -u reproduction/table2_short.py preflight
        ;;
    logs)
        exec tail -n 30 -F "$log"
        ;;
    status)
        if [[ -f "$output/table2_results.md" ]]; then
            echo "表 2 已完成，结果见 $output/table2_results.md"
        elif [[ -f "$lock" ]] && ! flock -n "$lock" true; then
            echo "表 2 正在 GPU 1 运行"
        elif [[ -f "$log" ]]; then
            echo "表 2 后台任务已退出"
        else
            echo "表 2 尚未启动"
        fi
        if [[ -f "$log" ]]; then tail -n 10 "$log"; fi
        ;;
    run|smoke)
        mkdir -p reproduction/logs
        exec 9>"$lock"
        flock -n 9 || { echo "表 2 已在运行" >&2; exit 1; }
        export CUDA_VISIBLE_DEVICES
        CUDA_VISIBLE_DEVICES=$(nvidia-smi -i 1 --query-gpu=uuid --format=csv,noheader)
        flags=()
        if [[ "$1" == smoke ]]; then
            output=$(mktemp -d "$PWD/reproduction/results/table2-short-smoke.XXXXXX")
            flags=(--smoke)
        fi
        for phase in generate adm render; do
            echo "$(date -Is) 表 2 $phase，物理 GPU 1，输出 $output"
            "$python" -u reproduction/table2_short.py "$phase" --output "$output" "${flags[@]}"
        done
        echo "$(date -Is) 表 2 已完成"
        ;;
    *)
        echo "用法 bash reproduction/run_table2_short.sh {start|preflight|status|logs|smoke}" >&2
        exit 2
        ;;
esac

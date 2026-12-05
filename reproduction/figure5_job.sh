#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

log=reproduction/logs/figure5_finetune.log
lock=reproduction/logs/figure5_finetune.lock
results=reproduction/results/figure5-imagenet-6000

case "${1:-start}" in
    start)
        mkdir -p reproduction/logs
        if [[ -f "$results/validation.json" ]]; then
            echo "图 5 的 EQ-VAE 微调和验证已完成。"
        elif ! flock -n -E 75 "$lock" true; then
            echo "图 5 的 EQ-VAE 任务已在后台运行。"
        else
            nohup setsid --fork bash reproduction/run_figure5_finetune.sh \
                </dev/null >>"$log" 2>&1
            echo "已提交后台任务。日志路径 $log"
        fi
        ;;
    status)
        if [[ -f "$results/validation.json" ]]; then
            echo "状态：微调和验证已完成"
        elif [[ -e "$lock" ]] && ! flock -n -E 75 "$lock" true; then
            phase=$(grep '^Figure 5 phase ' "$log" | tail -n 1 || true)
            if [[ "$phase" == "Figure 5 phase smoke "* ]]; then
                echo "状态：正在运行冒烟测试"
                grep '^Smoke test' "$log" | tail -n 1 || true
                exit
            elif [[ -f "$results/training_complete.json" ]]; then
                echo "状态：微调已完成，正在验证"
            else
                echo "状态：正在微调"
            fi
        elif [[ -f "$log" ]]; then
            echo "状态：任务已退出，详情见日志末尾"
            tail -n 8 "$log"
            exit
        else
            echo "状态：尚未启动"
            exit
        fi
        grep -E '^(Figure 5 phase |epoch [0-9]+/5|Saved epoch |Validation epoch )' "$log" | tail -n 1 || true
        ;;
    logs)
        exec tail -n 25 -F "$log"
        ;;
    *)
        echo "用法：bash reproduction/figure5_job.sh [start|status|logs]" >&2
        exit 2
        ;;
esac

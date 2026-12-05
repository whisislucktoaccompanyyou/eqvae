#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

python=${TABLE1_PYTHON:-/home/WVK/anaconda3/bin/python}
log=reproduction/logs/table1_rows3_10_short.log
lock=reproduction/logs/table1_rows3_10_short.lock
output="$PWD/reproduction/results/table1-rows3-10-short"
gpu=${TABLE1_GPU:-0}
weights=${TABLE1_WEIGHTS_DIR:-"$PWD/reproduction/assets/table1-rows3-10"}
maskgit=${TABLE1_MASKGIT_SOURCE:-"$PWD/reproduction/sources/maskgit-v1"}
export PYTHONPATH="$PWD/reproduction/python"
export TORCH_HOME="$PWD/reproduction/assets/metrics/torch"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=8
export TF_NUM_INTRAOP_THREADS=8 TF_NUM_INTEROP_THREADS=2 TZ=Asia/Shanghai

run_stage() {
    "$python" -u reproduction/table1_rows3_10.py "$@" --weights-dir "$weights" --maskgit-source "$maskgit"
}

case "${1:-status}" in
    preflight)
        run_stage preflight "${@:2}"
        ;;
    start)
        mkdir -p reproduction/logs
        if [[ -f "$output/complete.json" ]]; then
            echo "表 1 第 3–10 行已完成"
        elif ! flock -n "$lock" true; then
            echo "表 1 第 3–10 行任务已在运行"
        else
            nohup setsid --fork bash reproduction/run_table1_rows3_10.sh run </dev/null >>"$log" 2>&1
            echo "表 1 已提交后台，详见 $log"
        fi
        ;;
    logs)
        exec tail -n 25 -F "$log"
        ;;
    status)
        if [[ -f "$output/complete.json" ]]; then
            echo "表 1 第 3–10 行已完成"
        elif [[ -f "$lock" ]] && ! flock -n "$lock" true; then
            echo "表 1 第 3–10 行正在运行"
        elif [[ -f "$log" ]]; then
            echo "表 1 任务已退出，详情见日志末尾"
        else
            echo "表 1 第 3–10 行尚未启动"
        fi
        if [[ -f "$log" ]]; then tail -n 8 "$log"; fi
        ;;
    run|smoke-only)
        mkdir -p reproduction/logs
        exec 9>"$lock"
        flock -n 9 || { echo "表 1 第 3–10 行任务已在运行" >&2; exit 1; }
        if [[ "$gpu" == 1 ]]; then
            for figure5_lock in reproduction/logs/figure5_{finetune,dit_quick}.lock; do
                if [[ -f "$figure5_lock" ]] && ! flock -n "$figure5_lock" true; then
                    echo "图 5 任务仍占用 GPU 1" >&2
                    exit 1
                fi
            done
        fi
        export CUDA_VISIBLE_DEVICES
        CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
        echo "$(date -Is) 表 1 短训，物理 GPU $gpu ($CUDA_VISIBLE_DEVICES)"
        mkdir -p "$output"
        run_stage manifests --output "$output"
        smoke_output="$output/smoke"
        mkdir -p "$smoke_output"
        for manifest in finetune train val; do
            cp "$output/${manifest}_manifest.json" "$smoke_output/"
        done
        failures=0
        for family in sdxl sd3 vqgan sd16; do
            if [[ -f "$output/$family-eq/gfid.json" && -f "$output/$family-base/gfid.json" && "$1" == run ]]; then
                continue
            fi
            if ! run_stage preflight --family "$family"; then
                echo "$(date -Is) $family 等待基线权重或依赖"
                failures=1
                continue
            fi
            echo "$(date -Is) smoke $family finetune"
            if ! run_stage finetune --family "$family" --smoke --output "$smoke_output"; then
                failures=1
                continue
            fi
            for row in "$family-base" "$family-eq"; do
                for stage in reconstruct encode train sample adm; do
                    echo "$(date -Is) smoke $row $stage"
                    if ! run_stage "$stage" --row "$row" --smoke --output "$smoke_output"; then
                        failures=1
                        continue 3
                    fi
                done
            done
            echo "$(date -Is) $family 双行冒烟测试通过"
            if [[ "$1" == smoke-only ]]; then
                continue
            fi
            echo "$(date -Is) formal $family finetune"
            run_stage finetune --family "$family" --output "$output" || continue
            for row in "$family-base" "$family-eq"; do
                for stage in reconstruct encode train sample adm; do
                    echo "$(date -Is) formal $row $stage"
                    if ! run_stage "$stage" --row "$row" --output "$output"; then
                        continue 3
                    fi
                done
            done
            run_stage render --output "$output"
        done
        if [[ "$1" == smoke-only ]]; then
            exit "$failures"
        fi
        run_stage render --output "$output"
        if [[ ! -f "$output/complete.json" ]]; then
            echo "$(date -Is) 表 1 已保存当前可用结果，其余行见上方预检或阶段日志"
        fi
        ;;
    *)
        echo "用法 bash reproduction/run_table1_rows3_10.sh {preflight|start|status|logs|smoke-only}" >&2
        exit 2
        ;;
esac

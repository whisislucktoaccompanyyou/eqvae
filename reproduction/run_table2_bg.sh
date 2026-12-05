#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

python=/home/WVK/anaconda3/bin/python
logs=reproduction/logs
status="$logs/table2_stage"
if [[ "${1:-}" == --status ]]; then
    "$python" - "$status" <<'PY'
import json
from pathlib import Path
import sys

stage_path = Path(sys.argv[1])
if not stage_path.is_file():
    print("表 2 尚未启动")
    raise SystemExit(0)
stage, model, target = stage_path.read_text().split()
progress = Path(f"reproduction/results/{model}-{target}/live_progress.json")
data = json.loads(progress.read_text()) if progress.is_file() else {}
if stage == "done":
    print(f"表 2 已完成，两组各 {int(target):,} 张，ADM 指标与报告已写入")
elif stage == "adm":
    print(f"{model} 已生成 {int(target):,}/{int(target):,} 张，ADM 评测中，剩余时间待定")
else:
    count = data.get("samples", 7872 if model == "repa" and target == "50000" else 0)
    rate = data.get("images_per_second")
    rate_text = f"{rate:.3f} 张/秒" if rate else "首批计时中"
    eta = data.get("eta_seconds")
    eta_text = f"{eta / 3600:.2f} 小时" if eta is not None else f"约 {(int(target) - count) / 1.241 / 3600:.2f} 小时（按预检吞吐）"
    print(f"{model} 已生成 {count:,}/{int(target):,} 张 | 当前速度 {rate_text} | 采样剩余 {eta_text}")
PY
    exit
fi

# Override with NUM_SAMPLES when launching a run.
samples=${NUM_SAMPLES:-10000}
if [[ ! "$samples" =~ ^[1-9][0-9]{0,4}$ ]] || (( samples > 50000 )); then
    echo 'NUM_SAMPLES must be within 1–50000' >&2
    exit 2
fi
mkdir -p "$logs"
exec 9>"$logs/table2_master.lock"
flock -n 9 || { echo 'A Table 2 pipeline is already running' >&2; exit 1; }
printf '%s\n' "$$" > "$logs/table2_master.pid"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
export PYTHONPATH="$PWD/reproduction/python" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=8
export TF_NUM_INTRAOP_THREADS=8 TF_NUM_INTEROP_THREADS=2
root=$PWD

phase() {
    printf '%s %s %s\n' "$1" "$2" "$samples" > "$status.tmp"
    "$python" -c 'import os, sys; os.replace(*sys.argv[1:])' "$status.tmp" "$status"
    printf '[%s] %s %s, target %s\n' "$(date -Is)" "$1" "$2" "$samples"
}

for model in repa repa-eq; do
    output="reproduction/results/$model-$samples"
    phase sample "$model"
    "$python" -u reproduction/table2_single.py "$model" "$samples" 2>&1 | tee -a "$logs/$model-$samples.log"
    phase adm "$model"
    adm_log="$logs/$model-adm.log"
    if [[ "$samples" != 50000 ]]; then adm_log="$logs/$model-$samples-adm.log"; fi
    if [[ ! -s "$adm_log" ]] || ! rg -q '^Recall: [0-9]' "$adm_log"; then
        (
            cd reproduction/assets/adm
            "$python" -u "$root/reproduction/adm_compat.py" reference.parallel.npz "$root/$output/samples.npz"
        ) 2>&1 | tee "$adm_log.tmp"
        "$python" -c 'import os, sys; os.replace(*sys.argv[1:])' "$adm_log.tmp" "$adm_log"
    fi
done
"$python" reproduction/report.py "$samples"
phase done repa-eq
echo '=== ALL TABLE 2 DONE ==='

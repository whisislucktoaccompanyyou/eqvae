#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

base=/home/WVK/anaconda3/bin
export PYTHONPATH="$PWD/reproduction/python"
export TORCH_HOME="$PWD/reproduction/assets/metrics/torch"
export MPLCONFIGDIR="$PWD/reproduction/matplotlib"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=4
run=("$base/torchrun" --standalone --nproc_per_node=2)
data=/mnt/diskb6/imagenet/imagenet_val/imagenet-val
kl=reproduction/assets/kl-f8/model.ckpt
eq=reproduction/assets/eq-vae
ref=reproduction/assets/adm/reference.parallel.npz
mkdir -p reproduction/logs reproduction/results

phase=$1
case "$phase" in
    table1-eq|table1-sd)
        tag=${phase#table1-}
        vae=$eq
        if [[ "$tag" == sd ]]; then
            vae=$kl
            while pgrep -f '^/home/WVK/anaconda3/bin/python .*/torchrun .* --output reproduction/results/table1-eq' >/dev/null; do
                sleep 30
            done
        fi
        "${run[@]}" reproduction/table1.py --data "$data" --vae "$vae" \
            --output "reproduction/results/table1-$tag" --batch-size "${2:-16}" --workers 8 \
            2>&1 | tee "reproduction/logs/$phase.log"
        ;;
    figures)
        "$base/python" reproduction/table1.py --data "$data" --vae "$kl" --compare-vae "$eq" \
            --output reproduction/results/table1-figures --visualize "${@:2}" 2>&1 | tee reproduction/logs/table1-figures.log
        ;;
    sample)
        tag=$2
        case "$tag" in
            repa)
                ckpt=reproduction/assets/repa/sit_xl_2_repa_256.pt
                vae=reproduction/assets/sd-vae-ft-ema
                ;;
            repa-eq)
                ckpt=reproduction/assets/repa-eq/1000000.pt
                vae=$eq
                ;;
            *) exit 2 ;;
        esac
        count=$3
        batch=$4
        split=()
        if [[ $# -ge 5 ]]; then split=(--rank0-samples "$5"); fi
        dest="reproduction/results/$tag-$count"
        mkdir -p "$dest"
        if [[ ! -f "$dest/sampling.json" ]]; then
            "${run[@]}" reproduction/table2.py --ckpt "$ckpt" --vae "$vae" --output "$dest" \
                --num-fid-samples "$count" --per-proc-batch-size "$batch" --decode-batch-size 8 \
                --num-steps 250 --cfg-scale 1.0 --precision bf16 "${split[@]}" 2>&1 | tee -a "reproduction/logs/$tag-$count.log"
        fi
        ;;
    adm)
        root=$PWD
        tag=$2
        cd reproduction/assets/adm
        export OPENBLAS_NUM_THREADS=8 TF_NUM_INTRAOP_THREADS=8 TF_NUM_INTEROP_THREADS=2
        CUDA_VISIBLE_DEVICES="${3:-1}" "$base/python" -u "$root/reproduction/adm_compat.py" \
            "$root/$ref" "$root/reproduction/results/$tag-50000/samples.npz" \
            2>&1 | tee "$root/reproduction/logs/$tag-adm.log"
        ;;
    *) exit 2 ;;
esac

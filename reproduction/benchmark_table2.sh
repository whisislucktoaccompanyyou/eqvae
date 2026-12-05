#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

base=/home/WVK/anaconda3/bin
export PYTHONPATH="$PWD/reproduction/python"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=4
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export TORCHINDUCTOR_CACHE_DIR="$PWD/reproduction/inductor"
export TORCHINDUCTOR_COMPILE_THREADS=4
report=reproduction/results/table1-eq/metrics.json
ckpt=reproduction/assets/repa/sit_xl_2_repa_256.pt
vae=reproduction/assets/sd-vae-ft-ema
logs=reproduction/logs

while [[ ! -s "$report" ]] || pgrep -f '^/home/WVK/anaconda3/bin/python .*[/ ]torchrun .*reproduction/table1[.]py .* --output reproduction/results/table1-eq' >/dev/null; do
    sleep 30
done
gpu1_processes=$(nvidia-smi -i 1 --query-compute-apps=pid --format=csv,noheader,nounits)
if [[ -n "$gpu1_processes" ]]; then
    printf '%s GPU 1 already has compute processes\n%s\n' "$(date -Is)" "$gpu1_processes"
    exit 3
fi

nvidia-smi --query-gpu=index,name,memory.free,temperature.gpu,clocks.sm,power.draw --format=csv
nvidia-smi --query-compute-apps=gpu_bus_id,pid,used_gpu_memory --format=csv
printf 'epoch,gpu,temp_c,sm_mhz,power_w,util_pct,free_mib,clock_reasons\n' > "$logs/repa-benchmark-256-gpu.csv"
while true; do
    epoch=$(date +%s.%N)
    nvidia-smi --query-gpu=index,temperature.gpu,clocks.sm,power.draw,utilization.gpu,memory.free,clocks_throttle_reasons.active \
        --format=csv,noheader,nounits | awk -v epoch="$epoch" '{print epoch "," $0}'
    sleep 1
done >> "$logs/repa-benchmark-256-gpu.csv" &
monitor_pid=$!
trap 'kill "$monitor_pid" 2>/dev/null || true' EXIT

sample() {
    local name=$1 devices=$2 ranks=$3
    shift 3
    local out="reproduction/results/repa-benchmark-256-$name"
    if [[ -s "$out/sampling.json" ]]; then return 0; fi
    printf '%s Starting %s on CUDA_VISIBLE_DEVICES=%s\n' "$(date -Is)" "$name" "$devices"
    CUDA_VISIBLE_DEVICES="$devices" "$base/torchrun" --standalone --nproc_per_node="$ranks" reproduction/table2.py \
        --ckpt "$ckpt" --vae "$vae" --output "$out" --num-fid-samples 256 \
        --per-proc-batch-size 128 --decode-batch-size 8 --num-steps 250 \
        --cfg-scale 1.0 --precision bf16 "$@" 2>&1 | tee "$logs/repa-benchmark-256-$name.log"
}

sample a-eager 1 1
compile_status=0
sample a-compile 1 1 --compile-model || compile_status=$?
gpu0_free=$(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits)
if (( gpu0_free >= 10240 )); then
    sample b-eager 0,1 2 --rank0-batch-size 64 --rank0-samples 64
elif (( gpu0_free >= 7168 )); then
    sample b-eager 0,1 2 --rank0-batch-size 32 --rank0-samples 32
else
    printf '%s GPU 0 free memory %s MiB is too low for the dual-GPU test\n' "$(date -Is)" "$gpu0_free"
    exit 4
fi
printf '%s Measurements finished. Compile command status %s\n' "$(date -Is)" "$compile_status"

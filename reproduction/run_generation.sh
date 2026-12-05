#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
base=/home/WVK/anaconda3/bin/python
for tag in repa repa-eq; do
    printf '%s Starting %s at 50,000 samples\n' "$(date -Is)" "$tag"
    bash reproduction/run.sh sample "$tag" 50000 64 19008
    bash reproduction/run.sh adm "$tag" 1
    "$base" reproduction/report.py
done
printf '%s All generation evaluations finished\n' "$(date -Is)"

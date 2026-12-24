#!/bin/bash
# Usage: gpu_monitor.sh OUT_FILE [INTERVAL_SECONDS]
# Appends "### <epoch seconds>" followed by `rocm-smi --showuse --showmeminfo vram --showbus --json`
# every INTERVAL seconds (default 3) until it receives SIGTERM. $SMI_CMD overrides rocm-smi.
# The PCI bus lets multi_gpu_evidence.py match cards to the GPUs the ranks reported.
out=${1:?usage: gpu_monitor.sh OUT_FILE [INTERVAL_SECONDS]}
interval=${2:-3}
read -r -a smi <<< "${SMI_CMD:-rocm-smi}"

sleeper=
trap '[[ -n $sleeper ]] && kill "$sleeper" 2>/dev/null; exit 0' TERM INT

while true; do
    echo "### $(date +%s.%N)" >> "$out"
    "${smi[@]}" --showuse --showmeminfo vram --showbus --json >> "$out" 2>&1
    sleep "$interval" &
    sleeper=$!
    wait "$sleeper"
done

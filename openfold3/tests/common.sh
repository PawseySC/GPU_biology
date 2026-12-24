#!/bin/bash
# Shared helpers for prepare.sh, run_single_gpu.sh and run_multi_gpu.sh. Source it, do not run it.
#
# Test functions return 0 = PASS, 77 = SKIP (print "SKIP: reason"),
# 78 = INCONCLUSIVE (print "INCONCLUSIVE: reason"), anything else = FAIL.
# Each test's output goes to $RESULTS_DIR/logs/<name>.log.
#   ONLY=a,b   run just these tests      SKIP=a,b   leave these out

: "${TEST_ROOT:?TEST_ROOT must be set before sourcing common.sh}"
IMAGE_DIR="$(cd "$TEST_ROOT/.." && pwd)"

IMAGE_URI="${IMAGE_URI:-docker://quay.io/pawsey/openfold3:v0.4.5_rocm7.2.3}"
SIF="${SIF:-$IMAGE_DIR/openfold3_v0.4.5_rocm7.2.3.sif}"
SINGULARITY_MODULE="${SINGULARITY_MODULE:-singularity/3.11.4-nompi}"
EXPECTED_OPENFOLD3_VERSION="${EXPECTED_OPENFOLD3_VERSION:-0.4.5}"
EXPECTED_ROCM_PREFIX="${EXPECTED_ROCM_PREFIX:-7.2}"
export EXPECTED_OPENFOLD3_VERSION EXPECTED_ROCM_PREFIX

# Weights, CCD data and Triton kernels persist here between jobs
export OPENFOLD_CACHE="${OPENFOLD_CACHE:-${MYSCRATCH:-$HOME}/openfold3_cache}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$OPENFOLD_CACHE/triton_cache}"
mkdir -p "$OPENFOLD_CACHE" "$TRITON_CACHE_DIR"

SUITE="${SUITE:-suite}"
RESULTS_DIR="${RESULTS_DIR:-$TEST_ROOT/results/${SUITE}_${SLURM_JOB_ID:-$(date +%Y%m%d_%H%M%S)}}"
mkdir -p "$RESULTS_DIR/logs"
RESULTS_DIR="$(cd "$RESULTS_DIR" && pwd)"

PY="${PY:-/opt/openfold3_env/bin/python3}"
CPUS_PER_GPU="${CPUS_PER_GPU:-8}"

if ! command -v singularity >/dev/null 2>&1 && type module >/dev/null 2>&1; then
    module load "$SINGULARITY_MODULE"
fi
command -v singularity >/dev/null 2>&1 || { echo "singularity not found (SINGULARITY_MODULE=$SINGULARITY_MODULE)"; exit 2; }

declare -a BINDS=()
for p in "$TEST_ROOT" "$RESULTS_DIR" "$OPENFOLD_CACHE" ${EXTRA_BIND//,/ }; do
    [[ " ${BINDS[*]} " == *" $p "* ]] || BINDS+=("$p")
done
BIND_ARG="$(IFS=,; echo "${BINDS[*]}")"
SIF_EXEC=(singularity exec --bind "$BIND_ARG" "$SIF")

if [[ -z "${SMI_CMD:-}" ]]; then
    if command -v rocm-smi >/dev/null 2>&1; then SMI_CMD="rocm-smi"; else SMI_CMD="singularity exec $SIF rocm-smi"; fi
fi
export SMI_CMD

# ------------------------------------------------------------------ runners
# One task, no GPU needed (runs in the batch shell)
run_cpu() { "${SIF_EXEC[@]}" "$@"; }

# One task on N GPUs (default 1). --ntasks-per-node is explicit so the job-level
# SLURM_NTASKS_PER_NODE can never leak into the step.
run_gpus() {
    local n=$1; shift
    srun -N1 -n1 --ntasks-per-node=1 -c"$((CPUS_PER_GPU * n))" --gres="gpu:$n" "${SIF_EXEC[@]}" "$@"
}
run_gpu1() { run_gpus 1 "$@"; }

# One task per GPU: Lightning detects Slurm and uses SLURM_NTASKS as world size.
# Every task must see all N GPUs (no --gpus-per-task / --gpu-bind): Lightning picks the
# device from the local rank.
run_ranks() {
    local n=$1; shift
    srun -N1 -n"$n" --ntasks-per-node="$n" -c"$CPUS_PER_GPU" --gres="gpu:$n" "${SIF_EXEC[@]}" "$@"
}

# One task on N GPUs where Lightning spawns the local ranks itself. SLURM_NTASKS is
# removed inside the container so Lightning does not take the Slurm path with world size 1.
run_spawn() {
    local n=$1; shift
    srun -N1 -n1 --ntasks-per-node=1 -c"$((CPUS_PER_GPU * n))" --gres="gpu:$n" \
        "${SIF_EXEC[@]}" env -u SLURM_NTASKS -u SLURM_NTASKS_PER_NODE "$@"
}

# of3_predict OUTDIR QUERY_JSON [extra run_openfold predict args]  (one GPU, no MSA server or templates)
of3_predict() {
    local out=$1 q=$2; shift 2
    rm -rf "$out"; mkdir -p "$out"
    run_gpu1 run_openfold predict --query-json="$q" --output-dir="$out" \
        --use-msa-server=False --use-templates=False ${OF3_EXTRA_ARGS:-} "$@"
}

check_out() { run_cpu "$PY" "$TEST_ROOT/py/check_outputs.py" "$@"; }
py_tool()   { run_cpu "$PY" "$TEST_ROOT/py/$1" "${@:2}"; }

skip() { echo "SKIP: $*"; return 77; }

# --------------------------------------------------------------- GPU monitor
start_gpu_monitor() {
    : > "$1"
    "$TEST_ROOT/gpu_monitor.sh" "$1" "${MONITOR_INTERVAL:-3}" &
    MONITOR_PID=$!
}
stop_gpu_monitor() {
    [[ -n "${MONITOR_PID:-}" ]] || return 0
    kill "$MONITOR_PID" 2>/dev/null
    wait "$MONITOR_PID" 2>/dev/null
    MONITOR_PID=
}

# ------------------------------------------------------------------- driver
declare -a T_NAMES=() T_STATUS=() T_SECS=() T_NOTE=()

run_test() {
    local name=$1; shift
    [[ -z "${ONLY:-}" || ",$ONLY," == *",$name,"* ]] || return 0
    [[ ",${SKIP:-}," != *",$name,"* ]] || return 0
    local log="$RESULTS_DIR/logs/$name.log" t0=$SECONDS rc status
    printf '>>> %-34s ' "$name"
    "$@" >"$log" 2>&1
    rc=$?
    case $rc in 0) status=PASS ;; 77) status=SKIP ;; 78) status=INCONCLUSIVE ;; *) status=FAIL ;; esac
    local note=""
    [[ $status == SKIP ]] && note="$(grep -m1 '^SKIP:' "$log" | cut -c7-)"
    [[ $status == INCONCLUSIVE ]] && note="$(grep -m1 '^INCONCLUSIVE:' "$log" | cut -c15-)"
    echo "$status ($((SECONDS - t0))s)${note:+  $note}"
    if [[ $status == FAIL || $status == INCONCLUSIVE ]]; then
        echo "    --- last lines of $log"
        tail -n 12 "$log" | sed 's/^/    | /'
    fi
    T_NAMES+=("$name"); T_STATUS+=("$status"); T_SECS+=("$((SECONDS - t0))"); T_NOTE+=("$note")
}

# Exit status: 0 all PASS/SKIP, 1 any FAIL, 3 no FAIL but something INCONCLUSIVE
finish_suite() {
    local pass=0 fail=0 skip=0 inconc=0 i
    : > "$RESULTS_DIR/summary.tsv"
    for i in "${!T_NAMES[@]}"; do
        printf '%s\t%s\t%s\t%s\n' "${T_NAMES[$i]}" "${T_STATUS[$i]}" "${T_SECS[$i]}" "${T_NOTE[$i]}" >> "$RESULTS_DIR/summary.tsv"
        case ${T_STATUS[$i]} in PASS) ((pass++)) ;; FAIL) ((fail++)) ;; SKIP) ((skip++)) ;; INCONCLUSIVE) ((inconc++)) ;; esac
    done
    echo
    echo "=============== $SUITE summary ==============="
    printf '%-36s %-12s %8s\n' TEST STATUS SECONDS
    for i in "${!T_NAMES[@]}"; do printf '%-36s %-12s %8s\n' "${T_NAMES[$i]}" "${T_STATUS[$i]}" "${T_SECS[$i]}"; done
    echo "----------------------------------------------"
    echo "pass=$pass fail=$fail inconclusive=$inconc skip=$skip   logs and outputs: $RESULTS_DIR"
    if (( fail )); then return 1; fi
    if (( inconc )); then return 3; fi
    return 0
}

record_environment() {
    {
        echo "date:        $(date -Is)"
        echo "host:        $(hostname)"
        echo "slurm job:   ${SLURM_JOB_ID:-none}  nodelist=${SLURM_JOB_NODELIST:-}  gpus_on_node=${SLURM_GPUS_ON_NODE:-}"
        echo "singularity: $(singularity --version)"
        echo "image:       $SIF ($(stat -c '%s bytes, %y' "$SIF" 2>/dev/null))"
        echo "cache:       $OPENFOLD_CACHE"
        echo "extra args:  ${OF3_EXTRA_ARGS:-}"
        echo "smi command: $SMI_CMD"
    } | tee "$RESULTS_DIR/environment.txt"
}

require_image() {
    [[ -f "$SIF" ]] || { echo "Image not found: $SIF. Run 'bash prepare.sh' on a node with internet access first."; exit 2; }
}

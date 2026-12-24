#!/bin/bash -l
#SBATCH --job-name=of3-multi-gpu
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:4
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out
#
# Multi-GPU tests: does OpenFold3 really use all GPUs of a node?
#   cd tests && sbatch -A ${PAWSEYPROJECT}-gpu run_multi_gpu.sh      (run 'bash prepare.sh' first)
# For another GPU count change --gres, --ntasks-per-node and --cpus-per-task*GPUs together (NGPUS is read from Slurm).
#
# OpenFold3 parallelises over queries (PyTorch Lightning DDP): one query always runs on one GPU,
# so each case below submits several queries:
#   even    2*N queries on N GPUs        uneven  N+1 queries (padding on some ranks)
#   single  1 query on N devices (every rank starts, only one has real work)
# Every run goes through py/of3_gpu_probe.py, a passive callback that records on each rank which
# physical GPU ran which query. py/multi_gpu_evidence.py turns that into PASS / FAIL / INCONCLUSIVE;
# rank start-up alone never counts as proof. The job ends with a "multi-GPU verdict" block.
# LAUNCH_MODES (default "srun"): how the N processes are started
#   srun    one Slurm task per GPU, Lightning reads the world size from Slurm  (recommended on Setonix)
#   single  one task, Lightning spawns the ranks itself (SLURM_NTASKS is unset inside the container)
# Other variables: ONLY, SKIP, MULTI_SAMPLES (default 5), RUN_BASELINE (default 1), MONITOR_INTERVAL (default 3 s)

TEST_ROOT="${TEST_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}}"
[[ -f "$TEST_ROOT/common.sh" ]] || { echo "common.sh not found in $TEST_ROOT. Submit from the tests/ directory: cd tests && sbatch run_multi_gpu.sh"; exit 2; }
SUITE=multi_gpu
source "$TEST_ROOT/common.sh"
require_image
record_environment

NGPUS="${NGPUS:-${SLURM_GPUS_ON_NODE:-4}}"
NGPUS="${NGPUS##*:}"
LAUNCH_MODES="${LAUNCH_MODES:-srun}"
MULTI_SAMPLES="${MULTI_SAMPLES:-5}"
echo "GPUs under test: $NGPUS"
if (( NGPUS < 2 )); then
    echo "Fewer than 2 GPUs in the allocation; nothing to test."
    exit 0
fi

t_gpus_visible() { run_gpus "$NGPUS" "$PY" "$TEST_ROOT/py/env_check.py" gpu --expect-gpus "$NGPUS"; }

t_rccl_collectives() {
    run_gpus "$NGPUS" torchrun --standalone --nproc_per_node="$NGPUS" "$TEST_ROOT/py/rccl_allreduce.py"
}

# One Slurm task per GPU: every task must see every GPU and the Slurm variables Lightning needs
t_srun_rank_layout() {
    local show='echo "procid=$SLURM_PROCID localid=$SLURM_LOCALID ntasks=$SLURM_NTASKS ntasks_per_node=$SLURM_NTASKS_PER_NODE rocr=${ROCR_VISIBLE_DEVICES:-unset} hip=${HIP_VISIBLE_DEVICES:-unset}"'
    run_ranks "$NGPUS" bash -c "$show" || return 1
    run_ranks "$NGPUS" "$PY" "$TEST_ROOT/py/env_check.py" gpu --expect-gpus "$NGPUS"
}

# t_multi MODE CASE
t_multi() {
    local mode=$1 case_=$2 n=$NGPUS q rc evidence_rc check_rc d t0
    case $case_ in
        even)   q=$((2 * n)) ;;
        uneven) q=$((n + 1)) ;;
        single) q=1 ;;
    esac
    d="$RESULTS_DIR/multi_${mode}_${case_}"
    rm -rf "$d"; mkdir -p "$d/probe"
    py_tool query_tools.py make --count "$q" --out "$d/queries.json" || return 1
    py_tool query_tools.py runner --devices "$n" --out "$d/runner.yml" || return 1

    # run_openfold predict, wrapped so every rank records which GPU ran which query
    local -a predict=(env OF3_PROBE_DIR="$d/probe" "$PY" "$TEST_ROOT/py/of3_gpu_probe.py" predict
                      --query-json="$d/queries.json" --output-dir="$d/out" --runner-yaml="$d/runner.yml"
                      --use-msa-server=False --use-templates=False --num-diffusion-samples "$MULTI_SAMPLES")
    # shellcheck disable=SC2206
    predict+=(${OF3_EXTRA_ARGS:-})
    local launcher
    case $mode in
        srun)   launcher=run_ranks ;;
        single) launcher=run_spawn ;;
        *)      echo "unknown launch mode $mode"; return 1 ;;
    esac
    echo "== $mode launch, $q queries on $n devices"
    start_gpu_monitor "$d/gpu_monitor.txt"
    t0=$SECONDS
    "$launcher" "$n" "${predict[@]}" 2>&1 | tee "$d/predict.log"
    rc=${PIPESTATUS[0]}
    echo $((SECONDS - t0)) > "$d/wall_seconds"
    stop_gpu_monitor
    echo "== predict exit code $rc, wall time $((SECONDS - t0))s"

    echo "== evidence that the predictions ran on $n GPUs"
    py_tool multi_gpu_evidence.py --probe-dir "$d/probe" --query-json "$d/queries.json" --ngpus "$n" \
        --log "$d/predict.log" --monitor "$d/gpu_monitor.txt" --label "multi_${mode}_${case_}" \
        --verdict-file "$RESULTS_DIR/multi_gpu_verdicts.txt"
    evidence_rc=$?

    echo "== output checks"
    check_out --out "$d/out" --query-json "$d/queries.json" --num-samples "$MULTI_SAMPLES"
    check_rc=$?
    if [[ $rc -ne 0 || $check_rc -ne 0 || $evidence_rc -eq 1 ]]; then
        return 1
    fi
    if [[ $evidence_rc -ne 0 ]]; then
        echo "INCONCLUSIVE: predictions finished, but the probe could not tie them to each GPU (see the evidence above)"
        return 78
    fi
}

# Same 2N queries on one GPU: the multi-GPU wall time should be clearly shorter (informational only)
t_baseline_single_gpu() {
    [[ "${RUN_BASELINE:-1}" == 1 ]] || { skip "RUN_BASELINE=0"; return; }
    local n=$NGPUS q=$((2 * NGPUS)) d="$RESULTS_DIR/baseline_1gpu" t0 t1 tn ref="$RESULTS_DIR/multi_srun_even/wall_seconds"
    rm -rf "$d"; mkdir -p "$d"
    py_tool query_tools.py make --count "$q" --out "$d/queries.json" || return 1
    t0=$SECONDS
    of3_predict "$d/out" "$d/queries.json" --num-diffusion-samples "$MULTI_SAMPLES" || return 1
    t1=$((SECONDS - t0))
    check_out --out "$d/out" --query-json "$d/queries.json" --num-samples "$MULTI_SAMPLES" || return 1
    echo "1 GPU:  ${t1}s for $q queries (includes model loading)"
    if [[ -s "$ref" ]]; then
        tn="$(cat "$ref")"
        echo "$n GPUs: ${tn}s for the same $q queries (multi_srun_even)"
        awk -v a="$t1" -v b="$tn" -v n="$n" 'BEGIN { printf "speedup %.2fx on %d GPUs\n", a / b, n }'
    else
        echo "no multi_srun_even timing available for a speedup figure"
    fi
}

: > "$RESULTS_DIR/multi_gpu_verdicts.txt"
run_test gpus_visible t_gpus_visible
run_test rccl_collectives t_rccl_collectives
run_test srun_rank_layout t_srun_rank_layout
for mode in $LAUNCH_MODES; do
    for case_ in even uneven single; do
        run_test "multi_${mode}_${case_}" t_multi "$mode" "$case_"
    done
done
run_test baseline_single_gpu t_baseline_single_gpu
finish_suite
suite_rc=$?

echo
echo "=============== multi-GPU verdict (from the per-rank GPU probe) ==============="
if [[ -s "$RESULTS_DIR/multi_gpu_verdicts.txt" ]]; then
    cat "$RESULTS_DIR/multi_gpu_verdicts.txt"
else
    echo "no multi_* prediction test produced a verdict"
fi
exit $suite_rc

#!/bin/bash -l
#SBATCH --job-name=bc2-capacity
#SBATCH --account=pawsey1463-gpu
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --gres=gpu:8
#SBATCH --exclusive
#SBATCH --time=1-00:00:00
#SBATCH --output=bc2-capacity-%j.log

# How large an input fits on one MI250X GCD (64 GB), how many design workers pack onto a GCD, and how
# throughput scales over GCDs. Needs the whole node, like the sample bindcraft script.
#
#   sbatch -A <account> bc2_capacity.sbatch                       # all modes
#   sbatch -A <account> bc2_capacity.sbatch ladder-target packing # chosen modes
#   bash bc2_capacity.sbatch --plan                               # sizes and planner estimates, no GPU
#
# Modes (run in this order):
#   ladder-target   synthetic tiled target of N-96 residues with an 80-residue binder: "how large a target"
#   ladder-binder   real hPDL1 with a binder of N-128 residues: "how long a binder"
#   packing         workers per GCD at small and large sizes
#   scaling         1, 2, 4 and 8 GCDs
# Ladder modes run the full pipeline (trajectory, MPNN redesign, refold); add BC2_DESIGN_ONLY=1 for the trajectory stage only.
#
# Environment overrides: BC2_IMAGE, BC2_SINGULARITY_MODULE, BC2_SINGULARITY_ARGS, BC2_RESULTS_ROOT, BC2_RUN_ID,
# BC2_BASELINE_ROOT, BC2_TEST_DIR (see bc2_regression.sbatch), plus
#   BC2_MAX_N                    largest padded size the ladder will climb to (default 2048)
#   BC2_RUNG_TIMEOUT_MIN         per-wave time limit in minutes (default 150)
#   BC2_MAX_WAVES                refinement waves after the first (default 4 in total)
#   BC2_BINDER_FIXED             binder length held fixed on the target axis (default 80)

set -euo pipefail
export LC_ALL=C

here=$(dirname "$(realpath "${BASH_SOURCE[0]}")")
table_dir=${BC2_TEST_DIR:-${SLURM_SUBMIT_DIR:-$here}}
# shellcheck source=bc2_lib.sh
source "$table_dir/bc2_lib.sh" 2>/dev/null || { printf 'ERROR: cannot read %s/bc2_lib.sh (submit from tests/ or set BC2_TEST_DIR)\n' "$table_dir" >&2; exit 1; }

all_modes=(ladder-target ladder-binder packing scaling)
if [[ ${1:-} == --plan ]]; then
    cd "$table_dir"
    PYTHONPATH=$table_dir python3 -m bc2test capacity plan --axis target --binder "${BC2_BINDER_FIXED:-80}" 2>/dev/null ||
        echo 'host python could not import bc2test; inside the container: singularity exec <sif> python -m bc2test capacity plan'
    exit 0
fi
modes=("$@")
(( ${#modes[@]} )) || modes=("${all_modes[@]}")
for mode in "${modes[@]}"; do
    [[ " ${all_modes[*]} " == *" $mode "* ]] || bc2_fail "Unknown mode $mode (choose from: ${all_modes[*]})"
done

bc2_resolve_runtime "$table_dir"
[[ ${SLURM_GPUS_ON_NODE:-8} == 8 ]] || bc2_fail "Capacity runs need all 8 GCDs; this job has ${SLURM_GPUS_ON_NODE}"
run_id=${BC2_RUN_ID:-${SLURM_JOB_ID:?Submit with sbatch}}
results_root=$(realpath -m "${BC2_RESULTS_ROOT:-$test_dir/results}")
run_dir=$results_root/$run_id
mkdir -p "$results_root"
mkdir "$run_dir" || bc2_fail "Refusing to reuse run directory: $run_dir"
echo "Capacity run; results: $run_dir; modes: ${modes[*]}"
bc2_capture_env "$run_dir"

read -r -a extra_args <<< "${BC2_SINGULARITY_ARGS:-}"
container=("$runtime" exec "${extra_args[@]}" --bind "$test_dir:$test_dir:ro" --bind "$run_dir:$run_dir" "$image")
design_only=()
[[ ${BC2_DESIGN_ONLY:-} != 1 ]] || design_only=(--design-only)
common=(--max-n "${BC2_MAX_N:-2048}" --rung-timeout-min "${BC2_RUNG_TIMEOUT_MIN:-150}" --max-waves "${BC2_MAX_WAVES:-4}" --binder "${BC2_BINDER_FIXED:-80}")

status=0
run_mode() {
    local dir=$1
    shift
    echo "== $dir"
    srun --ntasks=1 --cpus-per-task=64 --gres=gpu:8 "${container[@]}" python -m bc2test capacity "$@" --out "$run_dir/$dir" || status=$?
}
for mode in "${modes[@]}"; do
    case $mode in
        ladder-target) run_mode "capacity_ladder_target${design_only:+_design}" ladder --axis target "${common[@]}" "${design_only[@]}" ;;
        ladder-binder) run_mode "capacity_ladder_binder${design_only:+_design}" ladder --axis binder "${common[@]}" "${design_only[@]}" ;;
        packing)       run_mode capacity_packing packing --rung-timeout-min "${BC2_RUNG_TIMEOUT_MIN:-120}" ;;
        scaling)       run_mode capacity_scaling scaling --rung-timeout-min "${BC2_SCALING_TIMEOUT_MIN:-60}" ;;
    esac
done

"${container[@]}" python -m bc2test report "$run_dir" | tee "$run_dir/report.txt" || true
if [[ -n ${BC2_BASELINE_ROOT:-} ]]; then
    "${container[@]}" python -m bc2test compare --baseline "$BC2_BASELINE_ROOT" --current "$run_dir" || status=$?
fi
exit "$status"

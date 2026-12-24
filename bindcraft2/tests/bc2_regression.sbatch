#!/bin/bash -l
#SBATCH --job-name=bc2-regression
#SBATCH --account=pawsey1463-gpu
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --time=2:00:00
#SBATCH --output=bc2-regression-%A_%a.log

# One BindCraft2 regression case per array task; the case is row $SLURM_ARRAY_TASK_ID of cases.tsv.
# Use submit_suite.sh to submit with each case's own GPU count, CPUs and time limit, or by hand:
#   sbatch -A <account> --array=5 --gres=gpu:1 -c 8 --time=1:30:00 bc2_regression.sbatch
#   bash bc2_regression.sbatch --list        # index, case, tier, resources
#
# Environment overrides (all optional):
#   BC2_IMAGE                    container image; relative paths resolve from the parent of tests/
#   BC2_SINGULARITY_MODULE       module to load (default singularity/4.3.5-nompi)
#   BC2_SINGULARITY_ARGS         extra `singularity exec` arguments, e.g. "--rocm" if your site needs it
#   BC2_RESULTS_ROOT             where results go (default <tests>/results); layout <root>/<run id>/<case>/
#   BC2_RUN_ID                   groups the cases of one suite run (default: the Slurm array job id)
#   BC2_BASELINE_ROOT            baseline directory; when set, the case is compared to <root>/<case>/metrics.json
#   BC2_TOLERANCE_PERCENT, BC2_MIN_DELTA_SECONDS, BC2_MEMORY_TOLERANCE_PERCENT, BC2_MEMORY_MIN_DELTA_GIB,
#   BC2_THROUGHPUT_TOLERANCE_PERCENT, BC2_QUALITY_ABS_TOL, BC2_STRICT_ENV=1   comparison tolerances
#   BC2_PROFILE                  quick (default) or modality (keep each modality's own design models and recycles)
#   BC2_WARM_CACHE               a shared JAX compile cache; unset gives every case a cold cache (comparable timings)
#   BC2_KEEP_CACHE=1             keep each campaign's compile_cache directory
#   BC2_TEST_DIR                 the tests/ directory (default: the submit directory)

set -euo pipefail
export LC_ALL=C

here=$(dirname "$(realpath "${BASH_SOURCE[0]}")")
table_dir=${BC2_TEST_DIR:-${SLURM_SUBMIT_DIR:-$here}}

if [[ ${1:-} == --list ]]; then
    awk -F'\t' '!/^#/ && NF >= 5 { printf "%d\t%s\t%s\tgpus=%s\tcpus=%s\t%smin\n", n++, $1, $2, $3, $4, $5 }' "$table_dir/cases.tsv"
    exit 0
fi

# shellcheck source=bc2_lib.sh
source "$table_dir/bc2_lib.sh" 2>/dev/null || { printf 'ERROR: cannot read %s/bc2_lib.sh (submit from tests/ or set BC2_TEST_DIR)\n' "$table_dir" >&2; exit 1; }
task=${SLURM_ARRAY_TASK_ID:-}
[[ $task =~ ^[0-9]+$ ]] || bc2_fail 'Submit with --array=<index> (see: bash bc2_regression.sbatch --list), or use submit_suite.sh.'
bc2_resolve_runtime "$table_dir"
IFS=$'\t' read -r case_name tier gpus cpus _ < <(
    awk -F'\t' -v want="$task" '!/^#/ && NF >= 5 { if (n++ == want) { print; exit } }' "$test_dir/cases.tsv"
) || true
[[ -n ${case_name:-} ]] || bc2_fail "No case at index $task in $test_dir/cases.tsv"

allocated=${SLURM_GPUS_ON_NODE:-}
if [[ $allocated =~ ^[0-9]+$ ]] && (( allocated < gpus )); then
    bc2_fail "$case_name needs $gpus GCDs but this job has $allocated (use submit_suite.sh or --gres=gpu:$gpus)"
fi

run_id=${BC2_RUN_ID:-${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:?Submit with sbatch}}}
results_root=$(realpath -m "${BC2_RESULTS_ROOT:-$test_dir/results}")
out=$results_root/$run_id/$case_name
mkdir -p "$(dirname "$out")"
mkdir "$out" || bc2_fail "Refusing to reuse run directory: $out"
echo "Running $case_name ($tier); results: $out"
bc2_capture_env "$out"

read -r -a extra_args <<< "${BC2_SINGULARITY_ARGS:-}"
container=("$runtime" exec "${extra_args[@]}" --bind "$test_dir:$test_dir:ro" --bind "$out:$out" "$image")

status=0
srun --ntasks=1 --cpus-per-task="$cpus" --gres="gpu:$gpus" "${container[@]}" \
    python -m bc2test run "$case_name" --out "$out" || status=$?

if [[ -n ${BC2_BASELINE_ROOT:-} ]]; then
    "${container[@]}" python -m bc2test compare --baseline "$BC2_BASELINE_ROOT" --current "$results_root/$run_id" \
        --case "$case_name" || status=$?
fi
exit "$status"

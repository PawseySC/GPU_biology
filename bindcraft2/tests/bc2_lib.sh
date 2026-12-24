#!/bin/bash
# Shared by bc2_regression.sbatch and bc2_capacity.sbatch (sourced, not executed).

default_singularity_module=singularity/4.3.5-nompi
default_image=bindcraft2_v1.0.4_rocm7.14.1.sif

bc2_fail() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

# Sets: test_dir image runtime singularity_module
bc2_resolve_runtime() {
    local requested_image path
    test_dir=$(realpath -e "$1") || bc2_fail "Tests directory not found: $1 (run from tests/ or set BC2_TEST_DIR)"
    [[ -r $test_dir/cases.tsv && -d $test_dir/bc2test ]] || bc2_fail "Not a tests directory: $test_dir"
    requested_image=${BC2_IMAGE:-$default_image}
    [[ $requested_image == /* ]] || requested_image=$test_dir/../$requested_image
    image=$(realpath -e "$requested_image") || bc2_fail "Container image not found: $requested_image"
    for path in "$test_dir" "$image"; do
        if [[ $path == /container/* && ${BC2_ALLOW_CONTAINER_PATH:-} != 1 ]]; then
            bc2_fail "$path is on /container, which compute nodes cannot see; copy tests/ and the .sif to /scratch or /software first (BC2_ALLOW_CONTAINER_PATH=1 overrides)."
        fi
    done
    singularity_module=${BC2_SINGULARITY_MODULE:-$default_singularity_module}
    command -v module >/dev/null || bc2_fail 'Environment Modules is not available in this shell.'
    module load "$singularity_module" || bc2_fail "Could not load module: $singularity_module"
    runtime=$(type -P singularity) || bc2_fail "No singularity executable after loading $singularity_module"
}

# bc2_capture_env <out dir>: facts that explain a timing or memory change between two runs.
bc2_capture_env() {
    local out=$1
    stat -Lc '%n %s %Y' "$image" > "$out/image.txt"
    printf '%s\n' "$singularity_module" > "$out/singularity-module.txt"
    "$runtime" --version > "$out/runtime.txt"
    uname -r > "$out/kernel.txt"
    awk -F ': *' '/^model name[[:space:]]*:/ { print $2; exit }' /proc/cpuinfo > "$out/cpu.txt"
    { scontrol show job "${SLURM_JOB_ID:-}" 2>&1 || true; } > "$out/slurm-job.txt"
    { command -v amd-smi >/dev/null && amd-smi version; command -v rocm-smi >/dev/null && rocm-smi --showdriverversion --showproductname; } > "$out/host-rocm.txt" 2>&1 || true
    export BC2_IMAGE=$image
    BC2_IMAGE_BYTES=$(stat -Lc '%s' "$image"); export BC2_IMAGE_BYTES
    BC2_IMAGE_MTIME=$(stat -Lc '%Y' "$image"); export BC2_IMAGE_MTIME
    export SINGULARITYENV_PYTHONPATH=$test_dir
}

#!/bin/bash -l
#SBATCH --job-name=of3-single-gpu
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out
#
# Single-GPU functional tests for the OpenFold3 container.
#   cd tests && sbatch -A ${PAWSEYPROJECT}-gpu run_single_gpu.sh      (run 'bash prepare.sh' first)
# Select tests:  ONLY=env_cpu,predict_homomer sbatch ...      SKIP=kernels_agree sbatch ...
# Opt-in extras: RUN_NETWORK_TESTS=1  RUN_UPSTREAM_PYTEST=1  RUN_UPSTREAM_SLOW=1
# See README.md for all environment variables.

TEST_ROOT="${TEST_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}}"
[[ -f "$TEST_ROOT/common.sh" ]] || { echo "common.sh not found in $TEST_ROOT. Submit from the tests/ directory: cd tests && sbatch run_single_gpu.sh"; exit 2; }
SUITE=single_gpu
source "$TEST_ROOT/common.sh"
require_image
record_environment

IN="$TEST_ROOT/inputs"
RY="$TEST_ROOT/runner_yamls"

# predict_and_check NAME QUERY_JSON NSAMPLES "extra predict args" "extra check_outputs args"
predict_and_check() {
    local name=$1 q=$2 ns=$3 pargs=$4 cargs=$5 d="$RESULTS_DIR/$1"
    # shellcheck disable=SC2086
    of3_predict "$d" "$q" --num-diffusion-samples "$ns" $pargs || { echo "predict failed"; return 1; }
    # shellcheck disable=SC2086
    check_out --out "$d" --query-json "$q" --num-samples "$ns" $cargs
}

# --------------------------------------------------------------- environment
t_env_cpu() { py_tool env_check.py cpu; }

t_cli_help() {
    local help="$RESULTS_DIR/predict_help.txt" opt
    run_cpu run_openfold --help >/dev/null || return 1
    run_cpu run_openfold predict --help > "$help" || return 1
    for opt in --query-json --output-dir --num-diffusion-samples --num-model-seeds --runner-yaml --use-msa-server --use-templates; do
        grep -q -- "$opt" "$help" || { echo "predict --help does not list $opt"; return 1; }
    done
    run_cpu run_openfold align-msa-server --help >/dev/null || return 1
    run_cpu setup_openfold --help >/dev/null
}

t_query_valid() {
    local f rc=0
    for f in ubiquitin homomer heteromer ligands nucleic_acids; do
        echo "== $f"; py_tool query_tools.py validate "$IN/$f.json" || rc=1
    done
    return $rc
}

t_query_invalid() {
    local f rc=0
    for f in "$IN"/invalid/*.json; do
        echo "== $f"; py_tool query_tools.py validate "$f" --expect-invalid || rc=1
    done
    return $rc
}

t_weights_present() {
    local found
    found="$(find "$OPENFOLD_CACHE" -name '*.pt' -size +100M)"
    echo "$found"
    [[ -n "$found" ]] || { echo "no checkpoint under $OPENFOLD_CACHE; run 'bash prepare.sh' on a node with internet access"; return 1; }
}

t_gpu_env() { run_gpu1 "$PY" "$TEST_ROOT/py/env_check.py" gpu --expect-gpus 1; }

t_validate_rocm() { run_gpu1 validate-openfold3-rocm; }

t_cli_rejects_invalid() {
    local d="$RESULTS_DIR/cli_rejects_invalid"
    mkdir -p "$d"
    if run_gpu1 run_openfold predict --query-json="$IN/invalid/bad_molecule_type.json" --output-dir="$d" \
            --use-msa-server=False --use-templates=False; then
        echo "run_openfold accepted an invalid query"; return 1
    fi
    echo "run_openfold exited non-zero on an invalid query, as expected"
}

# ----------------------------------------------------------------- predictions
t_predict_monomer_accuracy() {
    local ref="${REF_UBQ_CIF:-}" cargs=""
    if [[ -z "$ref" ]]; then
        ref="$(run_cpu "$PY" -c "import pathlib, openfold3; print(pathlib.Path(openfold3.__file__).parent / 'tests/test_data/mmcifs/1ubq.cif')" | tail -n1)"
    fi
    if run_cpu test -f "$ref"; then
        cargs="--ref-cif $ref --ref-chain A --max-rmsd ${MAX_RMSD:-2.5} --min-plddt ${MIN_PLDDT:-60} --min-ptm ${MIN_PTM:-0.4}"
    else
        echo "WARNING: reference structure $ref not found (set REF_UBQ_CIF); RMSD check skipped"
    fi
    predict_and_check predict_monomer_accuracy "$IN/ubiquitin.json" 8 "" "$cargs"
}
t_predict_homomer()       { predict_and_check predict_homomer "$IN/homomer.json" 2 "" ""; }
t_predict_heteromer()     { predict_and_check predict_heteromer "$IN/heteromer.json" 2 "" ""; }
t_predict_ligands()       { predict_and_check predict_ligands "$IN/ligands.json" 2 "" ""; }
t_predict_nucleic_acids() { predict_and_check predict_nucleic_acids "$IN/nucleic_acids.json" 2 "" ""; }

t_predict_multi_seed() {
    predict_and_check predict_multi_seed "$IN/ubiquitin.json" 2 "--num-model-seeds 2" "--num-seeds 2"
}

t_output_options() {
    predict_and_check output_options "$IN/ubiquitin.json" 1 "--runner-yaml $RY/output_options.yml" \
        "--format pdb --no-full-confidences --expect-latent"
}

t_skip_existing() {
    local d="$RESULTS_DIR/skip_existing" f
    of3_predict "$d" "$IN/ubiquitin.json" --num-diffusion-samples 1 --runner-yaml "$RY/skip_existing.yml" || return 1
    f="$(ls "$d"/ubiquitin/seed_*/ubiquitin_seed_*_sample_1_model.cif | head -n1)"
    [[ -s "$f" ]] || { echo "first run wrote no structure"; return 1; }
    local before; before="$(stat -c %Y "$f")"
    sleep 2
    run_gpu1 run_openfold predict --query-json="$IN/ubiquitin.json" --output-dir="$d" \
        --use-msa-server=False --use-templates=False --num-diffusion-samples 1 \
        --runner-yaml "$RY/skip_existing.yml" 2>&1 | tee "$d/second_run.log"
    grep -q "All structures have completed" "$d/second_run.log" || { echo "second run did not report skipping"; return 1; }
    [[ "$(stat -c %Y "$f")" == "$before" ]] || { echo "existing structure was rewritten"; return 1; }
}

t_kernels_pytorch()        { predict_and_check kernels_pytorch "$IN/ubiquitin.json" 8 "--runner-yaml $RY/kernels_pytorch.yml" ""; }
t_kernels_triton_low_mem() { predict_and_check kernels_triton_low_mem "$IN/ubiquitin.json" 8 "--runner-yaml $RY/kernels_triton_low_mem.yml" ""; }

t_kernels_agree() {
    local d
    for d in predict_monomer_accuracy kernels_pytorch kernels_triton_low_mem; do
        [[ -d "$RESULTS_DIR/$d/ubiquitin" ]] || { skip "needs the output of $d"; return; }
    done
    py_tool compare_runs.py --query ubiquitin --ref "$RESULTS_DIR/predict_monomer_accuracy" \
        "$RESULTS_DIR/kernels_pytorch" "$RESULTS_DIR/kernels_triton_low_mem"
}

# ------------------------------------------------------------- opt-in extras
t_online_msa() {
    [[ "${RUN_NETWORK_TESTS:-0}" == 1 ]] || { skip "set RUN_NETWORK_TESTS=1 (needs internet from the compute node)"; return; }
    local d="$RESULTS_DIR/online_msa"
    rm -rf "$d"; mkdir -p "$d"
    run_gpu1 run_openfold predict --query-json="$IN/ubiquitin.json" --output-dir="$d" \
        --use-msa-server=True --use-templates=False --num-diffusion-samples 1 || return 1
    find "$d" -path '*msa*' -type f -size +0 | grep -q . || { echo "no MSA files were written"; return 1; }
    check_out --out "$d" --query-json "$IN/ubiquitin.json" --num-samples 1
}

t_align_msa_server() {
    [[ "${RUN_NETWORK_TESTS:-0}" == 1 ]] || { skip "set RUN_NETWORK_TESTS=1 (needs internet from the compute node)"; return; }
    local d="$RESULTS_DIR/align_msa_server"
    rm -rf "$d"; mkdir -p "$d"
    run_gpu1 run_openfold align-msa-server --query-json="$IN/ubiquitin.json" --output-dir="$d" || return 1
    [[ -s "$d/query_msa.json" ]] || { echo "query_msa.json missing"; return 1; }
}

upstream_pytest() { # upstream_pytest MARKER_EXPRESSION
    local overlay="$OPENFOLD_CACHE/pytest_overlay"
    [[ -d "$overlay" ]] || { skip "run 'bash prepare.sh --with-pytest' first"; return; }
    run_gpu1 env PYTHONPATH="$overlay" "$PY" -m pytest --pyargs openfold3 -m "$1" -p no:cacheprovider \
        --basetemp="$RESULTS_DIR/pytest_tmp" -ra ${PYTEST_ARGS:-}
}
t_upstream_pytest_fast() {
    [[ "${RUN_UPSTREAM_PYTEST:-0}" == 1 ]] || { skip "set RUN_UPSTREAM_PYTEST=1"; return; }
    upstream_pytest "not slow and not inference_verification"
}
t_upstream_pytest_slow() {
    [[ "${RUN_UPSTREAM_SLOW:-0}" == 1 ]] || { skip "set RUN_UPSTREAM_SLOW=1"; return; }
    upstream_pytest "slow or inference_verification"
}

for t in env_cpu cli_help query_valid query_invalid weights_present gpu_env validate_rocm cli_rejects_invalid \
         predict_monomer_accuracy predict_homomer predict_heteromer predict_ligands predict_nucleic_acids \
         predict_multi_seed output_options skip_existing kernels_pytorch kernels_triton_low_mem kernels_agree \
         online_msa align_msa_server upstream_pytest_fast upstream_pytest_slow; do
    run_test "$t" "t_$t"
done
finish_suite

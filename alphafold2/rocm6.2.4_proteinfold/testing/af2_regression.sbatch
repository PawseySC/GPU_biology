#!/bin/bash -l
#SBATCH --job-name=af2-regression
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --time=8:00:00
#SBATCH --array=0-7%1
#SBATCH --output=af2-regression-%A_%a.log
#SBATCH --account=pawsey0012-gpu

set -euo pipefail
export LC_ALL=C

# Defaults; override at submission, e.g.
#   AF2_IMAGE=/path/to/other.sif AF2_SINGULARITY_MODULE=singularity/4.3.5-nompi sbatch ...
default_singularity_module=singularity/4.3.5-nompi
default_image=af2_mini.sif  # relative paths are resolved from the job's working directory

cases=(
    native-monomer native-casp14 native-ptm native-multimer
    split-monomer split-casp14 split-ptm split-multimer
)
if [[ ${1:-} == --list ]]; then
    for i in "${!cases[@]}"; do printf '%s\t%s\n' "$i" "${cases[i]}"; done
    exit 0
fi

fail() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
task=${SLURM_ARRAY_TASK_ID:-}
[[ $task =~ ^[0-7]$ ]] || fail 'Use sbatch with array indices 0-7 (see --list).'
case_name=${cases[task]}
test_dir=$(realpath "${AF2_TEST_DIR:-${SLURM_SUBMIT_DIR:?Submit with sbatch}}")
validator=$test_dir/check_af2.py
[[ -r $validator ]] || fail 'Submit from testing/ or set AF2_TEST_DIR.'
requested_image=${AF2_IMAGE:-$default_image}
image=$(realpath -e "$requested_image") || fail "Container image not found: $requested_image"
ref=$(realpath -e "${AF2_REF_DIR:-/data/references/alphafold_feb2024/databases}")
singularity_module=${AF2_SINGULARITY_MODULE:-$default_singularity_module}
command -v module >/dev/null || fail 'Environment Modules is not available in this shell.'
module load "$singularity_module" || fail "Could not load module: $singularity_module"
runtime=$(type -P singularity) || fail "No singularity executable after loading $singularity_module"
command -v python3 >/dev/null || fail 'Host python3 is required.'

# Cover the mode branches without repeating every expensive database/relax combination.
fixture=ubiquitin
replicates=1
case "$case_name" in
    native-monomer)   preset=monomer;        db=reduced_dbs; relax=best ;;
    native-casp14)    preset=monomer_casp14; db=reduced_dbs; relax=none ;;
    native-ptm)       preset=monomer_ptm;    db=full_dbs;    relax=all ;;
    native-multimer)  preset=multimer;       db=full_dbs;    relax=none
                      fixture=ubiquitin_gb1; replicates=2 ;;
    split-monomer)    preset=monomer;        db=full_dbs;    relax=all ;;
    split-casp14)     preset=monomer_casp14; db=reduced_dbs; relax=none ;;
    split-ptm)        preset=monomer_ptm;    db=reduced_dbs; relax=all ;;
    split-multimer)   preset=multimer;       db=reduced_dbs; relax=none
                      fixture=10aa_dimer ;;
esac
fasta=$(realpath -e "${AF2_FASTA:-$test_dir/$fixture.fasta}")
fixture=$(basename "${fasta%.*}")
max_template_date=2023-05-14
seed=42
cpus=8
job=${SLURM_ARRAY_JOB_ID:?}
out=$(realpath -m "${AF2_RESULTS_ROOT:-$test_dir/af2-results}/$job/$case_name")
baseline_args=()
if [[ -n ${AF2_BASELINE_ROOT:-} ]]; then
    baseline=$AF2_BASELINE_ROOT/$case_name/metrics.json
    [[ -r $baseline ]] || fail "Cannot read baseline: $baseline"
    baseline_args=(--baseline "$baseline")
fi

uniref90=$ref/uniref90/uniref90.fasta
mgnify=$ref/mgnify/mgy_clusters_2022_05.fa
obsolete=$ref/pdb_mmcif/obsolete.dat
mmcif=$ref/pdb_mmcif/mmcif_files
refs=("$uniref90" "$mgnify" "$obsolete" "$mmcif")
search_args=(
    "--uniref90_database_path=$uniref90" "--mgnify_database_path=$mgnify"
    "--obsolete_pdbs_path=$obsolete" "--template_mmcif_dir=$mmcif"
    "--max_template_date=$max_template_date" "--db_preset=$db"
)
add_hh_database() {
    local prefix=$1 format
    for format in a3m cs219 hhm; do
        refs+=("${prefix}_${format}.ffdata" "${prefix}_${format}.ffindex")
    done
}
if [[ $db == reduced_dbs ]]; then
    small_bfd=$ref/small_bfd/bfd-first_non_consensus_sequences.fasta
    refs+=("$small_bfd")
    search_args+=("--small_bfd_database_path=$small_bfd")
else
    bfd=$ref/bfd/bfd_metaclust_clu_complete_id30_c90_final_seq.sorted_opt
    uniref30=$ref/uniref30/UniRef30_2021_03
    add_hh_database "$bfd"
    add_hh_database "$uniref30"
    search_args+=("--bfd_database_path=$bfd" "--uniref30_database_path=$uniref30")
fi
case "$preset" in
    multimer)
        seqres=$ref/pdb_seqres/pdb_seqres.txt
        uniprot=$ref/uniprot/uniprot.fasta
        refs+=("$seqres" "$uniprot")
        search_args+=("--pdb_seqres_database_path=$seqres" "--uniprot_database_path=$uniprot")
        model_suffix=_multimer_v3 ;;
    *)
        pdb70=$ref/pdb70/pdb70
        add_hh_database "$pdb70"
        search_args+=("--pdb70_database_path=$pdb70")
        model_suffix=
        if [[ $preset == monomer_ptm ]]; then model_suffix=_ptm; fi ;;
esac
for model in {1..5}; do refs+=("$ref/params/params_model_${model}${model_suffix}.npz"); done
for path in "$image" "$fasta" "${refs[@]}"; do
    [[ -r $path ]] || fail "Cannot read $path"
done

mkdir -p "$(dirname "$out")"
mkdir "$out" || fail "Refusing to reuse run directory: $out"
echo "Running $case_name; results: $out"
stat -Lc '%n %s %Y' "${refs[@]}" > "$out/references.txt"
stat -Lc '%n %s %Y' "$image" > "$out/image.txt"
printf '%s\n' "$singularity_module" > "$out/singularity-module.txt"
"$runtime" --version > "$out/runtime.txt"
uname -r > "$out/kernel.txt"
awk -F ': *' '/^model name[[:space:]]*:/ { print $2; exit }' /proc/cpuinfo > "$out/cpu.txt"

container=(
    srun --cpus-per-task="$cpus" --cpu-bind=cores "$runtime" exec --cleanenv --pwd /app/alphafold
    --bind "$fasta:$fasta:ro" --bind "$ref:$ref:ro" --bind "$out:$out"
)
# OpenMM minimizes on HIP; Amber explicitly checks violations on JAX CPU afterwards.
gpu=(--rocm "$image" env "JAX_PLATFORMS=rocm,cpu")
cpu=(--env JAX_PLATFORMS=cpu "$image")
cli=("--data_dir=$ref" "--fasta_paths=$fasta" "--model_preset=$preset")
predict_args=("--benchmark=true" "--random_seed=$seed" "--num_multimer_predictions_per_model=$replicates")
gpu_relax=false
if [[ $relax != none ]]; then gpu_relax=true; fi

"${container[@]}" "${gpu[@]}" python -c '
import jax
devices = jax.devices()
if len(devices) != 1 or devices[0].platform not in ("gpu", "rocm"):
    raise RuntimeError(f"Expected one default ROCm device, got {devices}")
if not jax.local_devices(backend="cpu"):
    raise RuntimeError("No local JAX CPU device for Amber violation checks")
print(devices[0].device_kind)
' > "$out/gpu.txt" 2> "$out/gpu.log" || fail "JAX device check failed; see $out/gpu.log"

run_stage() {
    local stage=$1
    shift
    echo "  $stage"
    local TIMEFORMAT='%3R'
    if ! { time "$@" > "$out/$stage.log" 2>&1; } 2> "$out/$stage.seconds"; then
        tail -n 40 "$out/$stage.log" >&2
        fail "$stage failed; see $out/$stage.log"
    fi
}

if [[ $case_name == split-* ]]; then
    run_stage msa "${container[@]}" "${cpu[@]}" python run_msa.py \
        "${cli[@]}" "${search_args[@]}" "--output_dir=$out/msa"
    run_stage predict "${container[@]}" "${gpu[@]}" python run_predict.py \
        "${cli[@]}" "${predict_args[@]}" "--output_dir=$out/predict" \
        "--msa_path=$out/msa/$fixture/features.pkl" \
        "--run_relax=$gpu_relax" "--use_gpu_relax=$gpu_relax"
else
    run_stage native "${container[@]}" "${gpu[@]}" python run_alphafold.py \
        "${cli[@]}" "${search_args[@]}" "${predict_args[@]}" "--output_dir=$out/native" \
        "--models_to_relax=$relax" "--use_gpu_relax=$gpu_relax"

    if [[ $case_name == native-monomer ]]; then
        # Seed only the MSA cache, so the second invocation must produce every prediction artifact.
        original=$out/native/$fixture/msas
        cached=$out/reuse/$fixture/msas
        mkdir -p "$cached"
        for file in uniref90_hits.sto mgnify_hits.sto small_bfd_hits.sto; do
            cp -p "$original/$file" "$cached/$file"
        done
        run_stage reuse "${container[@]}" "${gpu[@]}" python run_alphafold.py \
            "${cli[@]}" "${search_args[@]}" "${predict_args[@]}" "--output_dir=$out/reuse" \
            --models_to_relax=none --use_gpu_relax=false --use_precomputed_msas=true
        for file in uniref90_hits.sto mgnify_hits.sto small_bfd_hits.sto; do
            grep -Fq "Reading MSA from file $cached/$file" "$out/reuse.log" ||
                fail "Missing cache-hit message for $file"
            cmp "$original/$file" "$cached/$file"
        done
    fi
fi

python3 "$validator" "$out" "$case_name" "$fasta" "$preset" "$db" "$relax" \
    "$replicates" "$cpus" "$seed" "$max_template_date" "${baseline_args[@]}" \
    --tolerance-percent "${AF2_TOLERANCE_PERCENT:-20}" \
    --min-delta-seconds "${AF2_MIN_DELTA_SECONDS:-1}"

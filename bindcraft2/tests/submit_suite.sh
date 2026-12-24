#!/bin/bash
# Submit regression cases with each case's own GPU count, CPUs and time limit (from cases.tsv).
#
#   bash submit_suite.sh --list
#   bash submit_suite.sh --tier cli --tier func -A pawsey0012-gpu
#   bash submit_suite.sh --case vhh --case binder_default --dry-run
#   BC2_BASELINE_ROOT=/scratch/.../baseline bash submit_suite.sh --all
#
# Options: --all | --tier T | --case NAME (repeatable); -A/--account ACCOUNT; --partition P; --margin MIN (default 20);
#          --run-id ID (default: a timestamp; the results land in <BC2_RESULTS_ROOT>/<run id>/); --dry-run; --list
set -euo pipefail

here=$(dirname "$(realpath "${BASH_SOURCE[0]}")")
table=$here/cases.tsv
account=; partition=; margin=20; run_id=; dry=0; list=0
tiers=(); names=(); all=0
usage() { sed -n '2,10p' "${BASH_SOURCE[0]}"; exit "${1:-0}"; }
while (( $# )); do
    case $1 in
        --all) all=1 ;;
        --tier) tiers+=("$2"); shift ;;
        --case) names+=("$2"); shift ;;
        -A|--account) account=$2; shift ;;
        --partition) partition=$2; shift ;;
        --margin) margin=$2; shift ;;
        --run-id) run_id=$2; shift ;;
        --dry-run) dry=1 ;;
        --list) list=1 ;;
        -h|--help) usage ;;
        *) echo "unknown option: $1" >&2; usage 2 ;;
    esac
    shift
done

if (( list )); then
    bash "$here/bc2_regression.sbatch" --list
    exit 0
fi
(( all || ${#tiers[@]} || ${#names[@]} )) || { echo 'choose --all, --tier or --case (see --list)' >&2; usage 2; }
run_id=${run_id:-$(date +%Y%m%d-%H%M%S)}
export BC2_RUN_ID=$run_id BC2_TEST_DIR=$here

selected=0
index=0
while IFS=$'\t' read -r name tier gpus cpus minutes _; do
    [[ -z $name || $name == \#* ]] && continue
    this=$index; index=$((index + 1))
    pick=$all
    [[ " ${tiers[*]-} " == *" $tier "* ]] && pick=1
    [[ " ${names[*]-} " == *" $name "* ]] && pick=1
    (( pick )) || continue
    total=$(awk -v m="$minutes" -v g="$margin" 'BEGIN { t = m + g; printf "%d:%02d:00", t / 60, t % 60 }')
    command=(sbatch --parsable --array="$this" --job-name="bc2-$name" --gres="gpu:$gpus" --cpus-per-task="$cpus" --time="$total"
             --output="$here/bc2-$name-%A.log" --chdir="$here")
    [[ -z $account ]] || command+=(--account="$account")
    [[ -z $partition ]] || command+=(--partition="$partition")
    command+=("$here/bc2_regression.sbatch")
    selected=$((selected + 1))
    if (( dry )); then
        printf '%q ' "${command[@]}"; printf '\n'
    else
        printf '%s -> job %s\n' "$name" "$("${command[@]}")"
    fi
done < "$table"
(( selected )) || { echo 'no case matched' >&2; exit 1; }
echo "run id: $run_id (results in \${BC2_RESULTS_ROOT:-$here/results}/$run_id)"

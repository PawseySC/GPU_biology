# BindCraft2 test suite

Regression tests for `bindcraft2_v1.0.4_rocm7.14.1.sif` on Setonix (MI250X), plus a capacity ladder that finds
the largest input one GCD can hold. Modelled on [`../example_script.sh`](../example_script.sh).

> **Status.** Everything that can run on a CPU was run: the CLI cases, preflight of all 32 campaign specs, the
> `--list`/`--plan`/`--dry-run` modes, `shellcheck`, and the unit tests. **No case has run on a GPU, nothing was
> submitted to Slurm, and the capacity ladder, packing and scaling code has never been executed.** Expect to fix
> small things on the first GPU run. The synthetic tiled target (see below) has not been loaded by BindCraft yet.

## Layout

| Path | Purpose |
|---|---|
| `cases.tsv` | The 37 cases: name, tier, GCDs, CPUs, minutes, description. `submit_suite.sh` reads it. |
| `bc2test/` | Python harness. It runs **inside the image**: `python -m bc2test ...`. |
| `bc2_regression.sbatch` | One case per Slurm array task (task index = row of `cases.tsv`). |
| `bc2_capacity.sbatch` | Whole-node job: input-size ladders, worker packing, multi-GCD scaling. |
| `submit_suite.sh` | Submits chosen cases, each with its own GCD, CPU and time request. |
| `bc2_lib.sh` | Shared shell code (module load, image check, environment capture). |
| `expected_registry.json` | Targets, modalities, properties and settings the image must list. |
| `unit/` | Unit tests of the harness (no GPU). |

Tiers: `cli` (3, no GPU needed), `gpu` (2, device and planner), `func` (21, modalities, targets, features),
`prop` (9, design properties), `scale` (2, packing and fan-out).

## Before you submit

`/container` is local to the login node and compute nodes most likely cannot see it. The scripts refuse a
`/container` path (override with `BC2_ALLOW_CONTAINER_PATH=1`). Copy both to Lustre first:

```bash
mkdir -p /scratch/pawsey0012/$USER/bc2 && cd /scratch/pawsey0012/$USER/bc2
cp -r /container/sbeecroft/bindcraft2/tests .
cp /container/sbeecroft/bindcraft2/bindcraft2_v1.0.4_rocm7.14.1.sif .      # 8.5 GB
cd tests
```

The account defaults to `pawsey1463-gpu` (as in the sample script); pass `-A` for another. The AF2 parameters are
read from `/data/references`, which the Setonix singularity module binds.
If your site needs it, `BC2_SINGULARITY_ARGS="--rocm"` adds arguments to `singularity exec`.

## Run

```bash
bash submit_suite.sh --list                                        # index, case, tier, resources
bash submit_suite.sh --tier cli --tier gpu --dry-run -A pawsey0012-gpu   # show the sbatch commands only
bash submit_suite.sh --tier cli --tier gpu -A pawsey0012-gpu       # smoke test first
bash submit_suite.sh --all -A pawsey0012-gpu                       # everything (37 jobs)
bash submit_suite.sh --case binder_default --case vhh -A pawsey0012-gpu

sbatch -A pawsey0012-gpu bc2_capacity.sbatch                       # ladders + packing + scaling (whole node, up to 1 day)
sbatch -A pawsey0012-gpu bc2_capacity.sbatch ladder-target         # one mode
BC2_DESIGN_ONLY=1 sbatch -A pawsey0012-gpu bc2_capacity.sbatch ladder-target ladder-binder   # trajectory stage only, faster
bash bc2_capacity.sbatch --plan                                    # rungs and planner estimates, no GPU
```

Results go to `$BC2_RESULTS_ROOT/<run id>/<case>/` (default `tests/results/`). Each case writes `metrics.json`
and `case.log`; `report` prints one screen: `python -m bc2test report <run dir>` inside the image.

Without Slurm: `singularity exec <sif> env PYTHONPATH=$PWD python -m bc2test run <case> --out <dir>`.
`python -m bc2test preflight` checks on a CPU that every campaign is accepted by BindCraft2 before any GPU time is spent.

## Regression baselines

```bash
# keep the metrics of a good run as the baseline
python -m bc2test baseline --from results/<good run> --baseline /scratch/.../bc2-baseline
# compare any later run (exit 1 on regression), or set BC2_BASELINE_ROOT so each job compares itself
python -m bc2test compare --baseline /scratch/.../bc2-baseline --current results/<new run> [--allow-missing] [--strict-env]
BC2_BASELINE_ROOT=/scratch/.../bc2-baseline bash submit_suite.sh --all -A pawsey0012-gpu
```

Metrics are grouped by how they are compared (tolerances are environment variables; the defaults are guesses
until you have run the suite twice on the same node and seen the real run-to-run spread):

| Group | Rule | Knobs |
|---|---|---|
| `workload` | identical, otherwise the baseline is stale | |
| `exact` | identical (exit codes, planner worker counts, output layout, checkpoint hashes) | |
| `floor` | must not fall (largest input that ran) | |
| `counts` | identical, only when both runs are deterministic | |
| `timing` | regression if it rises by more than **both** the percent and the absolute delta | `BC2_TOLERANCE_PERCENT`=20, `BC2_MIN_DELTA_SECONDS`=5 |
| `memory` | same, in GiB | `BC2_MEMORY_TOLERANCE_PERCENT`=10, `BC2_MEMORY_MIN_DELTA_GIB`=0.5 |
| `throughput` | regression if it falls by more than the percent | `BC2_THROUGHPUT_TOLERANCE_PERCENT`=20, `BC2_MIN_DELTA_RATE`=0.5 |
| `quality` (pTM, pLDDT, ...) | absolute difference, only when deterministic | `BC2_QUALITY_ABS_TOL`=0.05 |
| environment (image, JAX, GPU, CPU model) | warning; failure with `BC2_STRICT_ENV=1` | |

Case statuses: `PASS`, `FAIL`, `XFAIL` (known defect still present), `XPASS` (known defect fixed: remove the
`xfail` in `bc2test/cases.py` and re-baseline). Timings use a cold JAX compile cache per case so runs are
comparable; `BC2_WARM_CACHE=<dir>` shares one, `BC2_PROFILE=modality` keeps each modality's own models and recycles.

## Reading the capacity results

`<run dir>/capacity_ladder_target/` and `capacity_ladder_binder/` contain:

* `capacity_rungs.csv`: one row per size tried: outcome (`OK`, `OOM`, `ERROR`, `TIMEOUT`), memory route (`native`,
  `subbatch`, `chunked`), peak VRAM, the planner's estimate, time to the first trajectory.
* `capacity.json`: the rungs plus a `summary` with `largest_ok_n`, `largest_refolded_n`, `largest_native_n`,
  `first_failing_n`, `planner_ceiling_n`, `max_target_residues_by_binder_length` and `max_binder_length_by_target_residues`.
* `vram.csv`: per-GCD memory sampled every 2 s.

`N` is the padded size: the target rounded up to 32 plus the binder rounded up to 32 (times the copies). The two axes
are *target size* with an 80-residue binder, and *binder length* against the real hPDL1 target.
Each wave runs 8 sizes at once, one per GCD, with 2 trajectories each. The coarse sizes are
256, 384, 512, 640, 768, 896, 1024 and 1280; the ladder then refines to one 32-residue bucket and climbs to `BC2_MAX_N`.
It assumes pass/fail is monotonic in size and reports an anomaly if not.

The planner in the image estimates `2 × (3.4 + 38000 N² / 1e9)` GB and keeps 4 GB headroom, which gives a ceiling of
N = 832 on one 64 GB GCD. It never plans zero workers, so the real limit has to be measured, which is what the
ladder is for. BindCraft2 also falls back to a smaller attention sub-batch and then chunked attention, so the largest
size that *runs* can exceed the planner's figure; the `route` column shows where each size ran.

**Caveat:** the target axis tiles hPDL1 along x to reach the required length. It tests memory only and has no
biological meaning; interface metrics from those runs should not be read as design quality.

## Known BindCraft2 defect (XFAIL)

In v1.0.4 (revision `ab73805`) the `induced_fit` and `fold_switch` modalities are refused even with a minimal
config, before any GPU work:

```
campaign refused: unrecognized campaign settings: losses.induced_fit_interface.params.confidence_floor, ...
```

The loader injects `confidence_floor` into the loss and filter parameters (`bindcraft/settings.py` line 522) and then
rejects it as unrecognized, because `metric_parameter_names` (line 442) leaves it out of the accepted names. The two cases are marked `xfail` so the suite stays
green until it is fixed; they report `XPASS` once it is.

## Unit tests (no GPU)

```bash
cd ..   # bindcraft2/
python3 -m unittest discover -s tests/unit -v
singularity exec <sif> env PYTHONPATH=$PWD/tests python -m unittest discover -s tests/unit -v   # also tiles the real hPDL1
```

They cover result collection (on a trimmed real project in `unit/data/`), every comparison rule, the XFAIL/XPASS logic,
the permissive-gate overrides, the `cases.tsv` / implementation match, and the capacity-ladder arithmetic.

# AlphaFold2 ROCm container regression tests

Submit [the regression array](af2_regression.sbatch) from this directory on
Setonix. It uses `af2_cleanup.sif` from this directory and the site's February 2024 AlphaFold
references by default. The job loads `singularity/4.3.5-nompi` itself; there
is no need to load it before submitting. Use your allocated GPU account.

```bash
bash af2_regression.sbatch --list
sbatch -A <gpu-account> --array=0 af2_regression.sbatch  # first GPU smoke test
sbatch -A <gpu-account> af2_regression.sbatch            # all cases, one at a time
```

Set `AF2_IMAGE` to a different SIF, `AF2_SINGULARITY_MODULE` to a different
versioned module from `module avail singularity`, or both:

```bash
AF2_IMAGE=/absolute/path/to/alphafold.sif \
AF2_SINGULARITY_MODULE=singularity/4.3.5-nompi \
    sbatch -A <gpu-account> --array=0 af2_regression.sbatch
```

A relative `AF2_IMAGE` is resolved from the directory you submit from. To change
the defaults permanently, edit `default_image` and `default_singularity_module`
at the top of the script.
The `run_af2_*.sh` example jobs accept the same two variables. Their image
defaults are unchanged and are relative to the directory you submit from.

| Index | Case | Databases | Relaxation | Additional coverage |
|---|---|---|---|---|
| 0 | Native monomer | Reduced | Best on GPU | Cold database search, then reuse the three cached MSAs in a fresh prediction directory |
| 1 | Native CASP14 | Reduced | Off | Eight-ensemble preset |
| 2 | Native pTM | Full | All on GPU | pTM preset and HHblits |
| 3 | Native multimer | Full | Off | Two different chains, UniProt pairing path, two predictions per model |
| 4 | Split monomer | Full | All on GPU | CPU-only `run_msa.py` followed by ROCm `run_predict.py` |
| 5 | Split CASP14 | Reduced | Off | Eight-ensemble preset with the split runner |
| 6 | Split pTM | Reduced | All on GPU | pTM preset with the split runner |
| 7 | Split multimer | Reduced | Off | Existing [10aa dimer](10aa_dimer.fasta), homomer path |

When relaxation is enabled, OpenMM minimizes on the GPU (HIP), with no CPU
fallback. Amber explicitly uses JAX on the CPU to check structural violations
after each minimization step. The job verifies that ROCm is the default JAX
backend and that the CPU backend is available for those checks.
All cases use a fixed seed and enable AlphaFold's warm inference benchmark.
They check the ROCm device, expected alignments and feature files, model and
relaxation counts, ranking/confidence output, and chain lengths and finite
coordinates in the PDBs. Native tests also check mmCIF output. The split
prediction runner uses the `features.pkl` produced by `run_msa.py`; its
`use_precomputed_msas` flag does not control that handoff. These tests exercise
container functionality, not prediction accuracy. The heteromer is a software
test fixture, not a known interaction.

Full database searches and relaxing all models can be expensive. Allow extra
walltime or memory with `sbatch --time=... --mem=...` if the site allocation
requires it. Set `AF2_REF_DIR` or `AF2_RESULTS_ROOT` to override
the reference root or results root. If submitting from another
directory, set `AF2_TEST_DIR` to the absolute path of this directory.
For a larger workload, select a single case and set `AF2_FASTA` to a matching
plain FASTA (for example the existing [1280aa input](1280aa.fasta) with case 0);
keep separate baselines for different inputs.

## Capture and compare performance

The output is `af2-results/<array-job-id>/<case>/` by default. Keep a passing
pre-maintenance run and point a post-maintenance job at its array directory:

```bash
AF2_BASELINE_ROOT="$PWD/af2-results/<baseline-array-job-id>" \
    sbatch -A <gpu-account> af2_regression.sbatch
```

Each passing functional run writes `metrics.json`, with seconds for stage wall
time, MSA/feature generation, summed model feature processing,
compile-plus-inference, warm inference, and relaxation wherever applicable.
Compile-plus-inference is not pure compilation time; repeated multimer
predictions can share compiled code. Raw per-model `timings.json`, command
logs, and image, reference, Singularity module/version, CPU, and GPU metadata
are retained.
The `reuse.features` metric includes work that is not cached, such as template
search. For Slurm elapsed time and host memory, check the job steps after
completion, for example:

```bash
sacct -j <array-job-id> --format=JobID,State,ExitCode,Elapsed,MaxRSS,AllocTRES
```

A comparison exits nonzero if any metric increases by more than **both** 20%
and 1 second by default. Override with `AF2_TOLERANCE_PERCENT` and
`AF2_MIN_DELTA_SECONDS`. The measured JSON is still saved if a regression is
reported. Workload metadata must match (including input bytes, selected
reference paths/sizes/mtimes, CPU and GPU model, and CPU count); image and
runtime changes are recorded but allowed. Use comparable allocations and
repeat borderline runs before attributing changes to maintenance: shared
filesystem caching and node load can move database and wall times independently
of GPU inference.

For ReFrame integration, use one case per test, `PASS: <case>` and the job exit
status for sanity, and the `seconds` mapping in `metrics.json` for performance
variables. Job-specific paths and model-level timing files are retained for
diagnosis.

# OpenFold3 container tests

Functional tests for the `quay.io/pawsey/openfold3:v0.4.5_rocm7.2.3` image (see [../Dockerfile](../Dockerfile) and
[../example.sh](../example.sh)), plus a multi-GPU check. They run as Slurm jobs and call the image through
Singularity, like `example.sh` does.

**Status: written but not yet run on a GPU node.** The checkers and job drivers were self-tested against synthetic
outputs and stub `srun`/`singularity`; the multi-GPU probe was run under real Lightning 4-rank DDP on CPU (both
launch modes) with a mock model, and the evidence checker against 17 synthetic cases. The numeric thresholds (RMSD, pLDDT) come from upstream's numbers and may need
calibrating after the first real run.

## Quick start

```bash
cd tests

# 1. On a node with internet (login node): pull the image, download the weights (~GBs), optionally build pytest
bash prepare.sh                      # add --with-pytest to enable the upstream test suite

# 2. Single-GPU functional tests (about 1 h)
sbatch -A ${PAWSEYPROJECT}-gpu run_single_gpu.sh

# 3. Multi-GPU test on 4 GPUs (about 1 h)
sbatch -A ${PAWSEYPROJECT}-gpu run_multi_gpu.sh
```

Submit from `tests/` (Slurm runs a spooled copy of the script, so the scripts locate their files through
`$SLURM_SUBMIT_DIR`). Results go to `tests/results/<suite>_<jobid>/`: `logs/<test>.log`, `summary.tsv`, and one
directory per test with the predictions. Each test is PASS, FAIL, SKIP or INCONCLUSIVE (it ran, but the evidence
was not enough to decide). The job exits 1 if any test FAILs, 3 if none failed but some were INCONCLUSIVE, else 0.

Compute nodes usually have no internet, so every prediction runs with `--use-msa-server=False --use-templates=False`
and the weights come from `$OPENFOLD_CACHE`. Tests that need the network are opt-in.

## Single-GPU tests ([run_single_gpu.sh](run_single_gpu.sh))

| Test | What it checks |
|---|---|
| `env_cpu` | Python, `openfold3` == 0.4.5, torch is a ROCm 7.2 build, deps import, entry points on PATH |
| `cli_help` | `run_openfold predict/align-msa-server`, `setup_openfold` help; expected options exist |
| `query_valid` / `query_invalid` | Inputs parse with OpenFold3's own `InferenceQuerySet`; a bad `molecule_type`, a misspelt chain field and a pocket constraint naming a non-existent ligand chain are rejected |
| `weights_present` | A checkpoint (`*.pt`) is in `$OPENFOLD_CACHE` |
| `gpu_env` | torch sees the GPU, fp32/bf16 matmul matches CPU, a Triton kernel compiles and runs |
| `validate_rocm` | Upstream's `validate-openfold3-rocm` |
| `cli_rejects_invalid` | `run_openfold predict` exits non-zero on an invalid query |
| `predict_monomer_accuracy` | Ubiquitin, 8 samples: mean CA-RMSD to 1UBQ (shipped in the wheel) ≤ 2.5 Å, mean pLDDT ≥ 60, mean pTM ≥ 0.4 |
| `predict_homomer`, `predict_heteromer` | Chain counts and residue counts match the input |
| `predict_ligands` | Protein + SMILES ligand and protein + CCD (ATP) ligand |
| `predict_nucleic_acids` | DNA duplex (2 chains) and RNA hairpin |
| `predict_multi_seed` | `--num-model-seeds 2` gives 2 seed directories × samples |
| `output_options` | Runner YAML: PDB output, no full confidences, latent outputs written |
| `skip_existing` | Second run on the same output dir skips and does not rewrite the structure |
| `kernels_pytorch`, `kernels_triton_low_mem` | Pure-PyTorch kernels, and Triton kernels with the `low_mem` preset |
| `kernels_agree` | Mean pLDDT/pTM of the three kernel settings agree (5 pLDDT, 0.1 pTM) |
| `online_msa`, `align_msa_server` | `RUN_NETWORK_TESTS=1` only (ColabFold MSA server) |
| `upstream_pytest_fast`, `upstream_pytest_slow` | `RUN_UPSTREAM_PYTEST=1` / `RUN_UPSTREAM_SLOW=1` (needs `prepare.sh --with-pytest`); runs `pytest --pyargs openfold3` |

Every prediction goes through [py/check_outputs.py](py/check_outputs.py): file layout, `summary.txt`
(0 failed queries), the structure parses with the expected chains and residues, finite coordinates and CA–CA
spacing ≈ 3.8 Å, aggregated confidences finite and in range, `confidences.json` (pLDDT/PAE) finite, `timing.json`.

## Multi-GPU tests ([run_multi_gpu.sh](run_multi_gpu.sh))

OpenFold3 parallelises **over queries** (PyTorch Lightning DDP). One query always runs on one GPU, so a
multi-GPU run only helps with several queries. The tests use equal-size ubiquitin variants:

| Test | What it checks |
|---|---|
| `gpus_visible` | One task sees all N GPUs |
| `rccl_collectives` | `torchrun` across N GPUs: all_reduce, broadcast, all_gather, one rank per GPU, bus bandwidth (info) |
| `srun_rank_layout` | N Slurm tasks each see all N GPUs and `SLURM_NTASKS_PER_NODE` |
| `multi_<mode>_even` | 2N queries on N GPUs |
| `multi_<mode>_uneven` | N+1 queries (padding on some ranks) |
| `multi_<mode>_single` | 1 query on N devices: all ranks start, one has work |
| `baseline_single_gpu` | The 2N queries on 1 GPU; prints the speedup (informational) |

Ranks starting up is not evidence that the GPUs did any work. Each `multi_*` run goes through
[py/of3_gpu_probe.py](py/of3_gpu_probe.py), which adds a passive Lightning callback to `run_openfold`. Every rank
writes `probe/rank<r>_pid<pid>.jsonl` with its world size, its physical GPU (PCI address, else UUID, else the node
GPU index from `ROCR/HIP_VISIBLE_DEVICES`) and, for every predicted query/seed, the device the model ran on and
whether an output was produced. [py/multi_gpu_evidence.py](py/multi_gpu_evidence.py) reads these files:

* **PASS**: N ranks with world size N on N distinct physical GPUs, at least `min(N, queries × seeds)` distinct GPUs
  produced real (non-padding) predictions on the GPU, and every query/seed was predicted.
* **FAIL**: a contradiction, e.g. world size ≠ N, two ranks on the same GPU, work on too few GPUs, model on CPU,
  predictions without output.
* **INCONCLUSIVE**: probe files missing, a rank missing or truncated, or GPU identity not determinable.

The Lightning log can only add a FAIL (wrong world size). rocm-smi ([gpu_monitor.sh](gpu_monitor.sh), `--showbus`,
matched to ranks by PCI address) is informational. The test prints a per-rank table, and the job ends by printing
`multi_gpu_verdicts.txt`. Per-run `predict.log`, `gpu_monitor.txt`, `probe/` and `out/` stay in
`results/.../multi_<mode>_<case>/`.

Launch modes (`LAUNCH_MODES="srun single"`, default `srun`):

* `srun`: one Slurm task per GPU, `--ntasks-per-node=N`, every task sees all N GPUs. Lightning takes the world size
  from Slurm. This is the mode to use in production. Do not add `--gpus-per-task` or `--gpu-bind`: Lightning picks the
  device by local rank.
* `single`: one task; Lightning spawns the ranks itself. `SLURM_NTASKS` is unset inside the container, otherwise
  `devices: N` would silently run with world size 1.

To use multiple GPUs in your own jobs, put `pl_trainer_args: {devices: N, num_nodes: 1}` in a runner YAML
(`--runner-yaml`) and launch with N tasks as in `run_ranks` in [common.sh](common.sh).

## Environment variables

| Variable | Default |
|---|---|
| `SIF` | `../openfold3_v0.4.5_rocm7.2.3.sif` |
| `IMAGE_URI` | `docker://quay.io/pawsey/openfold3:v0.4.5_rocm7.2.3` |
| `SINGULARITY_MODULE` | `singularity/3.11.4-nompi` |
| `OPENFOLD_CACHE` | `${MYSCRATCH:-$HOME}/openfold3_cache` (weights, Triton cache, pytest overlay) |
| `RESULTS_DIR` | `tests/results/<suite>_<jobid>` |
| `ONLY`, `SKIP` | Comma-separated test names to run or leave out |
| `OF3_EXTRA_ARGS` | Extra `run_openfold predict` arguments for every prediction |
| `MAX_RMSD`, `MIN_PLDDT`, `MIN_PTM` | `2.5`, `60`, `0.4` (ubiquitin accuracy test) |
| `REF_UBQ_CIF` | 1UBQ from the `openfold3` wheel |
| `NGPUS`, `MULTI_SAMPLES`, `RUN_BASELINE`, `MONITOR_INTERVAL` | from Slurm, `5`, `1`, `3` |
| `EXTRA_BIND`, `SMI_CMD`, `CPUS_PER_GPU` | extra bind paths, rocm-smi command, `8` |

## Assumptions to confirm on the first run

* The accuracy limits: upstream measured mean CA-RMSD 1.2 Å (limit 1.8) for ubiquitin on Apple MPS, not ROCm.
* `single` launch mode and the rocm-smi JSON key names (matched loosely: "VRAM … Used", "GPU use", "PCI Bus").
* ROCm torch exposes `pci_bus_id`/`pci_domain_id` or `uuid` in the device properties; otherwise the probe falls back
  to the node GPU index from `ROCR_VISIBLE_DEVICES`/`HIP_VISIBLE_DEVICES`, and without either the result is INCONCLUSIVE.
* OpenFold3 0.4.5 does not check that a ligand has only one of `smiles`/`ccd_codes` (TODO upstream), so this is not tested.
* `setup_openfold` also refreshes a Biotite CCD file inside site-packages. `prepare.sh` runs it with
  `--writable-tmpfs` because the `.sif` is read-only.

## Problems noticed in `example.sh` and the Dockerfile (not changed)

* `#SBATCH --account=${PAWSEYPROJECT}-gpu` is not expanded by Slurm; use `sbatch -A` or `SBATCH_ACCOUNT`.
* `example.sh` runs `--gres=gpu:1` only, with no weights cache, and compute nodes usually cannot download weights.
* Dockerfile: `mamba clean -afy` follows the `uv` install, but nothing installs mamba and `rocm/dev-ubuntu-24.04` does not
  ship it, so that `RUN` would fail on a rebuild.
* `uv pip install openfold3` installs the latest release from PyPI, not the 0.4.5 clone in `/app/openfold-3`.
* The label says Python 3.13, but Ubuntu 24.04's `python3` is 3.12; `ARG PYTAG=cp313` is unused.

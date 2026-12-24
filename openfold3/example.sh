#!/bin/bash -l
#SBATCH --account=${PAWSEYPROJECT}-gpu
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --time=4:00:00

# Load required module
module load singularity/4.3.5-nompi 

# Pull container
singularity pull docker://quay.io/pawsey/openfold3:v0.4.5_rocm7.2.3

srun -N 1 -n 1 -c 8 --gres=gpu:1 \
  singularity exec \
  openfold3_v0.4.5_rocm7.2.3.sif \
  run_openfold predict --query-json=<query_json>
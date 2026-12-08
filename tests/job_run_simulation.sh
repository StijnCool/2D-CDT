#!/bin/bash
#SBATCH --job-name=cdt
#SBATCH --partition=hefstud
#SBATCH --array=0-27%4
#SBATCH --time=12:00:00
#SBATCH --mem=2G
#SBATCH --output=logs/cdt_%A_%a.out

cd ~/2D-CDT
source ~/cdt-venv/bin/activate

# Line SLURM_ARRAY_TASK_ID of parameters.txt (counted from 0) holds N, T and seed for this run.
read N T SEED SWEEPS_PER_MEASUREMENT <<< $(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" tests/parameters.txt)

# Each job gets its own numba cache, so jobs compiling at the same time never write the same cache files.
export NUMBA_CACHE_DIR=/tmp/numba_cache_${SLURM_JOB_ID}

source ~/cdt-venv/bin/activate

mkdir -p data
python -m tests.run_simulation --N $N --T $T --seed $SEED --sweeps_per_measurement $SWEEPS_PER_MEASUREMENT --output data/cdt_N${N}_T${T}_seed${SEED}.h5 --resume
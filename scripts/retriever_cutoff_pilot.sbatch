#!/bin/bash -l
#SBATCH --job-name=CDs_cutoff_pilot
#SBATCH --partition=researchshort
#SBATCH --exclude=alarm,album
#SBATCH --qos=research-1-qos
#SBATCH --gres=gpu:1
#SBATCH --constraint=a40|l40|l40s|a100
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#SBATCH --output=run_logs/%x.%j.out
#SBATCH --requeue
set -eo pipefail
module load CUDA/12.4.0
source /opt/apps/software/Anaconda3/2024.06-1/etc/profile.d/conda.sh
conda activate rrec
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
checkpoint="$HOME/scratchDirectory/R3/output_dir/motiverec/CDs_and_Vinyl/reference_368133/retconfbal_405032"
exec python -u src/motiverec/retriever_cutoff_pilot.py "$checkpoint" ../IntuRec/.claude/worktrees/motiverec/data \
    "$checkpoint/retriever_cutoff_pilot_$SLURM_JOB_ID" --histories 128 --seed 42

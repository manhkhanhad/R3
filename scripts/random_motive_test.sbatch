#!/bin/bash -l
#SBATCH --job-name=MotiveRec_random_motives
#SBATCH --partition=hadylauwresearch
#SBATCH --qos=hadylauwresearch-priority
#SBATCH --gres=gpu:1
#SBATCH --constraint=a40|l40|l40s|a100
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#SBATCH --output=run_logs/%x.%A_%a.out
#SBATCH --array=0-2
set -eo pipefail
module load CUDA/12.4.0
source /opt/apps/software/Anaconda3/2024.06-1/etc/profile.d/conda.sh
conda activate rrec
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
runs=(retrain_396375 curriculum_397508 retconfbal_405032)
run="$HOME/scratchDirectory/R3/output_dir/motiverec/CDs_and_Vinyl/reference_368133/${runs[$SLURM_ARRAY_TASK_ID]}"
checkpoint="$run/epoch_2"
control="$run/ablation_epoch2_401360/normal/meta.json"
if [[ "$SLURM_ARRAY_TASK_ID" == 2 ]]; then
    checkpoint="$run/epoch_3"
    control="$run/result/standard/meta.json"
fi
exec python -u src/motiverec/ablate_motives.py "$checkpoint" ../IntuRec/.claude/worktrees/motiverec/data \
    "$run/random_motives_$SLURM_ARRAY_JOB_ID" --random-motives-control "$control"

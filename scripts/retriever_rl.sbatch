#!/bin/bash -l
#SBATCH --job-name=CDs_retriever_RL
#SBATCH --partition=researchshort
#SBATCH --exclude=alarm,album
#SBATCH --qos=research-1-qos
#SBATCH --gres=gpu:2
#SBATCH --constraint=a40|l40|l40s|a100
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=2-00:00:00
#SBATCH --signal=B:USR1@300
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=run_logs/%x.%j.out
set -eo pipefail
module load CUDA/12.4.0
source /opt/apps/software/Anaconda3/2024.06-1/etc/profile.d/conda.sh
conda activate rrec
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
root="$HOME/scratchDirectory/R3/output_dir/motiverec/CDs_and_Vinyl/reference_368133"
data=$(realpath ../IntuRec/.claude/worktrees/motiverec/data)
features=/common/scratch/users/m/mk.ngohuu.2024/IntuRec/CDs_and_Vinyl/MotiveRec_staged/text-motivev6-micro2-ins1.0to0-mh0.1-ratt_k3_beta0_rs1_lr0.0003_job382391
reward=${1:-ntp}
run_id=${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}
output="$root/retriever_rl_${reward}_$run_id"
export OMP_NUM_THREADS=3
export WANDB_RUN_ID="retriever-rl-$reward-$run_id"
trap 'scontrol requeue "$SLURM_JOB_ID"' USR1
torchrun --standalone --nproc-per-node=2 src/motiverec/train_retriever_rl.py \
    "$root/retconfbal_405032" "$data" "$features" "$output" --reward "$reward" &
wait $!

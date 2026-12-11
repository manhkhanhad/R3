#!/bin/bash -l
#SBATCH --job-name=retconfbal_grpo_CDs
#SBATCH --partition=researchshort
#SBATCH --exclude=alarm,album
#SBATCH --qos=research-1-qos
#SBATCH --gres=gpu:2
#SBATCH --constraint=a40|l40|l40s|a100
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=2-00:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=run_logs/%x.%j.out
set -eo pipefail
module load CUDA/12.4.0
source /opt/apps/software/Anaconda3/2024.06-1/etc/profile.d/conda.sh
conda activate rrec
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
root="$HOME/scratchDirectory/R3/output_dir/motiverec"
dataset=CDs_and_Vinyl
data=$(realpath ../IntuRec/.claude/worktrees/motiverec/data)
corpus=motive_corpus_v6/P1000
perturbation=${1:-latent}
run=retconfbal_grpo_${perturbation}_$SLURM_JOB_ID
output="$root/$dataset/reference_368133/$run"
if [[ ! -f "$output/.training_complete" ]]; then
    torchrun --standalone --nproc-per-node=2 src/motiverec/train_grpo.py \
        "$root/$dataset/reference_368133/retconfbal_405032" "$data" "$output" --perturbation "$perturbation"
fi
exec python -u src/motiverec/train.py --train_or_test test --dataset "$dataset" --data_path "$data" \
    --support_dir "$data/$dataset/collab/$corpus/stage2" --support_mode text --support_k 3 \
    --motive_corpus "$corpus" --ckpt_root "$root" --experiment reference_368133 --run_name "$run" \
    --eval_split test --eval_motives top --decode_method standard --topk 10 --eval_batch_size 2 \
    --length_penalty 1 --temperature 1

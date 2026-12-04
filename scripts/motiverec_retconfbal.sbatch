#!/bin/bash -l
#SBATCH --job-name=MotiveRec_retconfbal
#SBATCH --partition=hadylauwresearch
#SBATCH --qos=hadylauwresearch-priority
#SBATCH --gres=gpu:1
#SBATCH --constraint=a40|l40|l40s|a100
#SBATCH --cpus-per-task=20
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH --output=run_logs/%x.%j.out
set -eo pipefail
module load CUDA/12.4.0
source /opt/apps/software/Anaconda3/2024.06-1/etc/profile.d/conda.sh
conda activate rrec
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
data_root="$(realpath ../IntuRec/.claude/worktrees/motiverec/data)"
dataset=${1:-CDs_and_Vinyl}
corpus=motive_corpus_v6/P1000
exec python -u src/motiverec/train.py --dataset "$dataset" --data_path "$data_root" \
    --base_model Qwen/Qwen2.5-1.5B --seed 0 --sample -1 --num_workers 4 \
    --support_dir "$data_root/$dataset/collab/$corpus/stage2" --motive_corpus "$corpus" \
    --support_mode text --support_k 3 --motive_pool inject --readout inject --reason_step 1 \
    --beta 0 --gamma 0 --thought_compose retconfbal --motive_head_weight 0.1 --insert_p 0 --insert_p_start 1 --save_last --noisy_precision -1 \
    --grad_clip 0 --lr 0.0003 --nums_epoch 3 --train_batch_size 128 --train_micro_batch_size 2 \
    --eval_batch_size 2 --eval_split test --eval_motives top --decode_method standard \
    --topk 10 --temperature 1 --length_penalty 1 --train_or_test train \
    --ckpt_root "$HOME/scratchDirectory/R3/output_dir/motiverec" --experiment reference_368133 \
    --run_name "retconfbal_$SLURM_JOB_ID"

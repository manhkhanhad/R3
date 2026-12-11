#!/bin/bash -l
#SBATCH --job-name=MotiveRec_retconfbal
#SBATCH --partition=hadylauwresearch
#SBATCH --qos=hadylauwresearch-priority
#SBATCH --requeue
#SBATCH --open-mode=append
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
variant=${2:-full}
reader_variant=full
head_weight=0.1
insert_start=1
run_name="retconfbal_$SLURM_JOB_ID"
case "$variant" in
    full) ;;
    fixed_half|no_confidence|no_norm_balance|no_ratt) reader_variant=$variant ;;
    no_head) head_weight=0 ;;
    no_insertion) insert_start=0 ;;
    *) echo "Unknown RetConfBal variant: $variant" >&2; exit 2 ;;
esac
if [[ "$variant" != full ]]; then
    run_name="retconfbal_${variant}_$SLURM_JOB_ID"
fi
corpus=${MOTIVE_CORPUS:-motive_corpus_v6/P1000}
experiment=reference_368133
if [[ "$corpus" != motive_corpus_v6/P1000 ]]; then
    experiment=${corpus//\//_}
fi
ckpt_root="$HOME/scratchDirectory/R3/output_dir/motiverec"
mode=train
eval_args=(--save_last)
if [[ -n ${3:-} ]]; then
    run_name=$3
    eval_args=()
    if [[ -n ${4:-} ]]; then
        eval_args=(--eval_ckpt "$4")
    fi
    mode=test
elif [[ -f "$ckpt_root/$dataset/$experiment/$run_name/.training_complete" ]]; then
    mode=test
    # New ordinary runs export the final epoch at the run root.
    eval_args=()
fi
exec python -u src/motiverec/train.py --dataset "$dataset" --data_path "$data_root" \
    --base_model Qwen/Qwen2.5-1.5B --seed 0 --sample -1 --num_workers 4 \
    --support_dir "$data_root/$dataset/collab/$corpus/stage2" --motive_corpus "$corpus" \
    --support_mode text --support_k 3 --motive_pool inject --readout inject --reason_step 1 \
    --beta 0 --gamma 0 --thought_compose retconfbal --retconfbal_ablation "$reader_variant" --motive_head_weight "$head_weight" --insert_p 0 --insert_p_start "$insert_start" "${eval_args[@]}" --noisy_precision -1 \
    --grad_clip 0 --lr 0.0003 --nums_epoch 3 --keep_epochs "${KEEP_EPOCHS:-2}" --train_batch_size 128 --train_micro_batch_size 2 \
    --eval_batch_size 2 --eval_split test --eval_motives top --decode_method standard \
    --topk 10 --temperature 1 --length_penalty 1 --train_or_test "$mode" \
    --ckpt_root "$ckpt_root" --experiment "$experiment" \
    --run_name "$run_name"

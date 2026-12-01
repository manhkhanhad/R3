#!/usr/bin/env bash
# Run in the R3 rrec environment on a GPU. DATA_ROOT contains the R3 category directories.
set -euo pipefail
# Parse the full pipeline before training so later edits cannot change a running job.
{
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
category=${CATEGORY:-CDs_and_Vinyl}
k=${SUPPORT_K:-10}
beta=${BETA:-0.1}
micro=${MICRO:-8}
if [[ ${REASON_STEP:-1} != 1 ]]; then
    echo 'The R3 model supports one thought slot (REASON_STEP=1).' >&2
    exit 2
fi
common=$(git -C "$root" rev-parse --path-format=absolute --git-common-dir)
data="${DATA_ROOT:-$(dirname "$common")/data}/$category"
train=("$data/train/${category}_5_"*.csv)
valid=("$data/valid/${category}_5_"*.csv)
test=("$data/test/${category}_5_"*.csv)
info=("$data/info/${category}_5_"*.txt)
for inputs in train valid test info; do
    declare -n paths="$inputs"
    if (( ${#paths[@]} != 1 )) || [[ ! -f ${paths[0]} ]]; then
        echo "Expected one $inputs file under $data/$inputs" >&2
        exit 2
    fi
done
curriculum=()
suffix=""
if [[ ${MOTIVE_INSERTION:-0} == 1 ]]; then
    curriculum=(--support_source motive --motive_insertion True)
    suffix="_motive_insertion"
fi
out=${OUTPUT_DIR:-$root/output_dir/motiverec/${category}_k${k}_beta${beta}${suffix}}
collab=${COLLAB_DIR:-$(dirname "$(dirname "$common")")/IntuRec/data/$category/collab}
if [[ ${EVAL_ONLY:-0} == 1 ]]; then
    : "${OUTPUT_DIR:?EVAL_ONLY requires the saved model directory}"
    if [[ -z ${WANDB_RUN_ID:-} && -f "$out/wandb_run_id" ]]; then
        export WANDB_RUN_ID="$(cat "$out/wandb_run_id")"
    fi
    if [[ -z ${WANDB_RUN_ID:-} && ${WANDB_DISABLED:-false} != true ]]; then
        echo 'Set WANDB_RUN_ID to the original training run for evaluation.' >&2
        exit 2
    fi
else
    mkdir -p "$out"
    export WANDB_RUN_ID="${WANDB_RUN_ID:-$(python -c 'import secrets; print(secrets.token_hex(4))')}"
    printf '%s\n' "$WANDB_RUN_ID" > "$out/wandb_run_id"
    python "$root/src/latent/collab_rec_train.py" \
        --base_model "${BASE_MODEL:-Qwen/Qwen2.5-1.5B}" --category "$category" \
        --train_file "${train[0]}" --eval_file "${valid[0]}" --output_dir "$out" \
        "${curriculum[@]}" --collab_dir "$collab" --support_k "$k" --rationale_beta "$beta" \
        --save_total_limit 2 --batch_size 128 --micro_batch_size "$micro" --learning_rate 3e-4 \
        --target_format end_predict --loss_average micro_batch --max_grad_norm 0
fi
python "$root/src/latent/collab_rec_eval.py" --base_model "$out" --category "$category" \
    --test_data_path "${test[0]}" --info_file "${info[0]}" --sample -1 \
    --batch_size "$micro" --result_json_data "$out/ranking.json"
python "$root/src/utils/calc.py" --path "$out/ranking.json" --item_path "${info[0]}"
}

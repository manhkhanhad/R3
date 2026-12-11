#!/bin/bash -l
set -eo pipefail
dataset=CDs_and_Vinyl
run=retconfbal_$1
base="$HOME/scratchDirectory/R3/output_dir/motiverec/$dataset/motive_corpus_v8_T051"
export MOTIVE_CORPUS=motive_corpus_v8/T051 WANDB_DISABLED=true
for epoch in epoch_2 epoch_3; do
    if [[ ! -s "$base/$run/result/standard/$epoch/meta.json" ]]; then
        bash -l scripts/motiverec_retconfbal.sbatch "$dataset" full "$run" "$epoch"
    fi
done
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python - "$base" "$run" <<'PY'
import json
import sys
from pathlib import Path
from utils.ranking_metrics import calculate_ranking_metrics

base, run = Path(sys.argv[1]), sys.argv[2]
info, = Path('../IntuRec/.claude/worktrees/motiverec/data/CDs_and_Vinyl/info').glob('*.txt')
results = {}
reference = None
for label, folder, epoch in [('original_epoch_2', 'retconfbal_425387', ''),
                             ('retrain_epoch_2', run, 'epoch_2'), ('retrain_epoch_3', run, 'epoch_3')]:
    path = base / folder / 'result/standard' / epoch / 'meta.json'
    rows = json.loads(path.read_text())
    keys = [(r['his_items'], r['tgt_item']) for r in rows]
    if reference is None:
        reference = keys
    elif reference != keys:
        raise ValueError('Test rows differ between checkpoints')
    results[label] = calculate_ranking_metrics((dict(r, output=r['tgt_item']) for r in rows),
                                                str(info), top_k=(1, 3, 5, 10))
results['epoch_2_retrain_minus_original'] = {
    k: v-results['original_epoch_2'][k] for k,v in results['retrain_epoch_2'].items() if '@' in k}
output = base / run / 'result' / 'checkpoint_comparison.json'
output.write_text(json.dumps(results, indent=2))
print(output, json.dumps(results, indent=2), flush=True)
PY

"""Compare top-10, top-50 and top-100 item rewards for sampled motive triples."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoTokenizer, GenerationConfig, LogitsProcessorList

from dataset import CollabRecDataset
from logits import IntuRecLogitsProcessor
from metrics import get_hash, get_prefix_data_inturec_f2
from reader import CollabRecF2


def sample_actions(baseline, logits, rng):
    actions = [list(map(int, baseline))]
    seen = {tuple(sorted(actions[0]))}
    # Gumbel top-k samples from the retriever softmax without replacement.
    for _ in range(1000):
        ranking = np.argsort(-(logits.astype(np.float64) + rng.gumbel(size=len(logits))))
        action = ranking[:3].tolist()
        key = tuple(sorted(action))
        if key not in seen:
            actions.append(action)
            seen.add(key)
            if len(actions) == 8:
                return actions
    raise ValueError("Could not sample seven distinct alternative motive sets")


def summarize(records):
    result = {}
    for k in (10, 50, 100):
        rewards = np.array([[1 / math.log2(rank + 1) if rank is not None and rank <= k else 0.0
                             for rank in row["target_ranks"]] for row in records])
        best_gain = rewards.max(axis=1) - rewards[:, 0]
        result[k] = dict(distinguished_histories=int((np.ptp(rewards, axis=1) > 0).sum()),
                         fraction_distinguished=float((np.ptp(rewards, axis=1) > 0).mean()),
                         fraction_improved=float((best_gain > 0).mean()),
                         baseline_ndcg=float(rewards[:, 0].mean()), mean_oracle_gain=float(best_gain.mean()))
    n50, n100 = (result[k]["distinguished_histories"] for k in (50, 100))
    return dict(histories=len(records), cutoffs=result,
                fraction_of_100_signal_at_50=n50 / n100 if n100 else None,
                suggested_starting_cutoff=(50 if n50 >= 0.9 * n100 else 100) if n100 else None)


def publish(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2))
    temp.replace(path)


@torch.inference_mode()
def decode_rank(model, tok, ds, ids, target, action, z, prefixes, beam):
    cfg = GenerationConfig(num_beams=beam, num_return_sequences=beam, length_penalty=1.0,
                           do_sample=False, use_cache=True, max_new_tokens=128,
                           pad_token_id=model.config.pad_token_id, eos_token_id=model.config.eos_token_id)
    tokens = torch.as_tensor(ds.support_table[action], device=model.device).unsqueeze(0)
    # Compose once before expanding the item beam. Each action uses the baseline z.
    embeds, _, _ = model.generate_embs(ids, support_tokens=tokens, motive_conf=z)
    processor = IntuRecLogitsProcessor(tok, model, lambda _, seq: prefixes.get(get_hash(seq), []),
                                       num_beams=beam, guide_token="<|StartPredict|>")
    seqs = model.generate(input_ids=ids, inputs_embeds=embeds, attention_mask=torch.ones_like(ids),
                          generation_config=cfg, logits_processor=LogitsProcessorList([processor]))
    titles = tok.batch_decode(seqs[:, ids.shape[1]:], skip_special_tokens=True)
    return next((j for j, title in enumerate(titles, 1) if title.strip(' "\n') == target), None)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "data_root", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--histories", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.histories < 1:
        parser.error("--histories must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint = args.checkpoint.resolve()
    tok = AutoTokenizer.from_pretrained(checkpoint)
    model = CollabRecF2.from_pretrained(checkpoint, torch_dtype=torch.bfloat16).eval().to("cuda")
    if model.thought_compose != "retconfbal" or model.retconfbal_ablation != "full":
        raise ValueError("Expected a full RetConfBal ranker")
    with safe_open(checkpoint / "model.safetensors", framework="pt") as weights:
        for name in ("conf_scale", "conf_bias"):
            getattr(model, name).data = weights.get_tensor(name).float().to(model.device)
    category = "CDs_and_Vinyl"
    corpus = "motive_corpus_v6/P1000"
    folder = args.data_root / category / "collab" / corpus
    ds = CollabRecDataset(str(args.data_root), category, tok, dataset_type="train", decode_format=True,
                          sample=args.histories, seed=args.seed, support_mode="text", support_k=3,
                          support_dir=folder / "stage2", motive_corpus=corpus, motive_conf=True)
    scores = np.load(folder / "retriever/cls/scores_train.npy", mmap_mode="r")
    if scores.shape != (len(ds.support_rows), len(ds.support_table)):
        raise ValueError("Retriever logits and support table do not align")
    info, = (args.data_root / category / "info").glob("*.txt")
    prefixes = get_prefix_data_inturec_f2(info, tok)
    records = []
    for i, row in enumerate(ds.row_ids):
        path = args.output / f"row_{row}.json"
        actions = sample_actions(ds.support_rows[row], scores[row], np.random.default_rng([args.seed, row]))
        z = torch.as_tensor(ds.motive_conf[row], device=model.device).view(1)
        identity = dict(row_id=row, checkpoint=str(checkpoint), seed=args.seed, actions=actions,
                        gate=float(torch.sigmoid(model.conf_scale * z + model.conf_bias).item()))
        record = json.loads(path.read_text()) if path.exists() else dict(identity, target_ranks=[])
        if any(record[key] != val for key, val in identity.items()):
            raise ValueError(f"Saved experiment does not match row {row}")
        sample = ds.data_output[i]
        ids = torch.as_tensor(sample["input_ids"][sample["attention_mask"].astype(bool)],
                              device=model.device).view(1, -1)
        target = ds.data[i]["tgt_item"].strip(' "\n')
        for action in actions[len(record["target_ranks"]):]:
            rank = decode_rank(model, tok, ds, ids, target, action, z, prefixes, 100)
            record["target_ranks"].append(rank)
            publish(path, record)
        records.append(record)
        print(f"Histories {i+1}/{len(ds)}; row {row}; target ranks {record['target_ranks']}", flush=True)
    report = summarize(records)
    publish(args.output / "summary.json", report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()

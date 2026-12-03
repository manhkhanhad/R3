"""Paired test decoding on a retained reference checkpoint."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from transformers import AutoTokenizer

from dataset import CollabRecDataset
from reader import CollabRecF2
from train import evaluate
from utils.ranking_metrics import calculate_ranking_metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("data_root", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint)
    model = CollabRecF2.from_pretrained(args.checkpoint, torch_dtype=torch.bfloat16).to("cuda").eval()
    model.reason_step = 1
    category = "CDs_and_Vinyl"
    corpus = "motive_corpus_v6/P1000"
    ds = CollabRecDataset(str(args.data_root), category, tokenizer, dataset_type="test",
                          support_dir=args.data_root/category/"collab"/corpus/"stage2",
                          support_mode="text", support_k=3, motive_corpus=corpus, seed=0)
    info, = (args.data_root/category/"info").glob("*.txt")
    original = ds.support_rows.copy()
    order = np.random.default_rng(0).permutation(len(ds))
    shuffled = original.copy()
    shuffled[order] = original[np.roll(order, 1)]
    directions = torch.nn.functional.normalize(torch.randn(
        len(ds), model.config.hidden_size, generator=torch.Generator().manual_seed(0)), dim=1)
    summary = {}
    for mode in ("normal", "random_latent", "shuffled_motives"):
        folder = args.output_dir/mode
        folder.mkdir(parents=True, exist_ok=True)
        ds.support_rows = shuffled if mode == "shuffled_motives" else original
        cfg = SimpleNamespace(topk=10, temperature=1., length_penalty=1., eval_batch_size=2,
                              data_result_meta_dir_path=str(folder))
        evaluate(model, tokenizer, ds, str(info), cfg,
                 latent_directions=directions if mode == "random_latent" else None)
        metrics = calculate_ranking_metrics((dict(r, output=r["tgt_item"]) for r in ds.data),
                                           str(info), top_k=(1, 3, 5, 10))
        summary[mode] = metrics
        if mode != "normal":
            summary[mode + "_minus_normal"] = {k: v - summary["normal"][k]
                                               for k, v in metrics.items() if "@" in k}
        (args.output_dir/"comparison.json").write_text(json.dumps(summary, indent=2))
        print(mode, metrics, flush=True)


if __name__ == "__main__":
    main()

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


def compare_gates(model, tokenizer, dataset, info, args):
    if model.thought_compose != "retconfbal" or model.retconfbal_ablation != "full":
        raise ValueError("Gate comparison requires a full RetConfBal checkpoint")
    confidence = torch.sigmoid(
        model.conf_scale.detach().cpu() * torch.from_numpy(dataset.motive_conf)
        + model.conf_bias.detach().cpu()
    ).numpy()
    order = np.argsort(confidence)
    groups = [("all", np.arange(len(dataset)))]
    groups.extend((f"quintile_{i}", ids) for i, ids in enumerate(np.array_split(order, 5), 1))
    result = {"checkpoint": str(args.checkpoint), "groups": {}}
    for variant in ("full", "fixed_half"):
        model.retconfbal_ablation = variant
        folder = args.output_dir / variant
        folder.mkdir(parents=True, exist_ok=True)
        cfg = SimpleNamespace(topk=10, temperature=1., length_penalty=1., eval_batch_size=2,
                              data_result_meta_dir_path=str(folder))
        evaluate(model, tokenizer, dataset, str(info), cfg)
        for name, ids in groups:
            group = result["groups"].setdefault(name, {
                "count": len(ids), "gate_min": float(confidence[ids].min()),
                "gate_max": float(confidence[ids].max())})
            rows = (dict(dataset.data[i], output=dataset.data[i]["tgt_item"]) for i in ids)
            group[variant] = calculate_ranking_metrics(rows, str(info), top_k=(1, 3, 5, 10))
            if variant == "fixed_half":
                group["fixed_minus_full"] = {k: v - group["full"][k]
                                             for k, v in group[variant].items() if "@" in k}
        (args.output_dir / "comparison.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("data_root", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--random-motives-control", type=Path,
                        help="Normal predictions from this exact checkpoint, for a uniform random-motive test")
    parser.add_argument("--compare-gates", action="store_true")
    args = parser.parse_args()
    if args.compare_gates and args.random_motives_control:
        parser.error("Gate comparison uses retrieved motives in both conditions")
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint)
    model = CollabRecF2.from_pretrained(args.checkpoint, torch_dtype=torch.bfloat16).to("cuda").eval()
    model.reason_step = 1
    retconfbal = model.thought_compose == "retconfbal"
    if retconfbal:
        from safetensors import safe_open
        with safe_open(args.checkpoint / "model.safetensors", framework="pt") as weights:
            for name in ("conf_scale", "conf_bias"):
                getattr(model, name).data = weights.get_tensor(name).float().to(model.device)
    category = "CDs_and_Vinyl"
    corpus = "motive_corpus_v6/P1000"
    ds = CollabRecDataset(str(args.data_root), category, tokenizer, dataset_type="test",
                          support_dir=args.data_root/category/"collab"/corpus/"stage2",
                          support_mode="text", support_k=3, motive_corpus=corpus, seed=0, motive_conf=retconfbal,
                          eval_motives="random" if args.random_motives_control else "top")
    info, = (args.data_root/category/"info").glob("*.txt")
    if args.compare_gates:
        compare_gates(model, tokenizer, ds, info, args)
        return
    if args.random_motives_control:
        with args.random_motives_control.open() as f:
            control = json.load(f)
        if len(control) != len(ds) or any((a["his_items"], a["tgt_item"]) != (b["his_items"], b["tgt_item"])
                                         for a,b in zip(control, ds.data)):
            raise ValueError("Normal control does not match test histories and targets")
        args.output_dir.mkdir(parents=True, exist_ok=True)
        cfg = SimpleNamespace(topk=10, temperature=1., length_penalty=1., eval_batch_size=2,
                              data_result_meta_dir_path=str(args.output_dir))
        evaluate(model, tokenizer, ds, str(info), cfg)
        def score(rows):
            return calculate_ranking_metrics((dict(r, output=r["tgt_item"]) for r in rows),
                                             str(info), top_k=(1, 3, 5, 10))
        normal, random = score(control), score(ds.data)
        result = {"checkpoint": str(args.checkpoint), "control_file": str(args.random_motives_control),
                  "seed": 0, "normal": normal, "random_motives": random,
                  "random_minus_normal": {k: v - normal[k] for k,v in random.items() if "@" in k}}
        (args.output_dir/"comparison.json").write_text(json.dumps(result, indent=2))
        print(result, flush=True)
        return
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

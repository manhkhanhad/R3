"""On-policy training of the CDs motive retriever with a frozen item-ranker reward."""
import argparse
import copy
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from safetensors import safe_open
from transformers import AutoTokenizer

from dataset import CollabRecDataset
from experiment_tracking import init_training_run
from metrics import get_prefix_data_inturec_f2
from reader import CollabRecF2
from retriever_cutoff_pilot import decode_rank, publish

CATEGORY = "CDs_and_Vinyl"
CORPUS = "motive_corpus_v6/P1000"
SEED = 42
BATCH = 16
SEGMENT = 4096


class Retriever(nn.Module):
    def __init__(self, saved):
        super().__init__()
        w = saved["state_dict"]
        hidden, width = w["query.0.weight"].shape
        self.query = nn.Sequential(nn.Linear(width, hidden), nn.GELU(), nn.Dropout(saved["args"]["dropout"]),
                                   nn.Linear(hidden, len(w["query.3.bias"])))
        self.load_state_dict(w)

    def forward(self, features):
        return self.query(features)


def sample_triples(logits, generator):
    # Independent ordered samples without replacement inside each triple.
    return torch.multinomial(logits.detach().softmax(-1).expand(7, -1), 3, generator=generator)


def policy_loss(logits, reference, actions, advantages, beta):
    available = torch.ones_like(logits).expand(len(actions), -1).clone().bool()
    log_prob = logits.new_zeros(len(actions))
    kl = logits.new_zeros(len(actions))
    for selected in actions.T:
        policy = logits.masked_fill(~available, -torch.inf).log_softmax(-1)
        prior = reference.masked_fill(~available, -torch.inf).log_softmax(-1)
        diff = policy.masked_fill(~available, 0) - prior.masked_fill(~available, 0)
        kl = kl + (policy.exp() * diff).sum(-1)
        log_prob = log_prob + policy.gather(1, selected[:, None]).flatten()
        available = available.scatter(1, selected[:, None], False)
    return -(advantages * log_prob).mean() + beta * kl.mean()


def save_torch(path, data):
    tmp = path.with_suffix(".tmp")
    torch.save(data, tmp)
    tmp.replace(path)


class Rewards:
    def __init__(self, args, device):
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(args.checkpoint)
        self.ranker = CollabRecF2.from_pretrained(args.checkpoint, torch_dtype=torch.bfloat16).eval().to(device)
        self.ranker.requires_grad_(False)
        if self.ranker.thought_compose != "retconfbal" or self.ranker.retconfbal_ablation != "full":
            raise ValueError("Expected a full RetConfBal ranker")
        with safe_open(args.checkpoint / "model.safetensors", framework="pt") as f:
            for key in ("conf_scale", "conf_bias"):
                getattr(self.ranker, key).data = f.get_tensor(key).to(device).float()
        self.folder = args.data / CATEGORY / "collab" / CORPUS
        self.data = args.data
        info, = (args.data / CATEGORY / "info").glob("*.txt")
        self.prefixes = get_prefix_data_inturec_f2(info, self.tok)
        self.datasets = {}

    def dataset(self, split):
        if split not in self.datasets:
            self.datasets[split] = CollabRecDataset(str(self.data), CATEGORY, self.tok, dataset_type=split,
                decode_format=True, support_mode="text", support_k=3, support_dir=self.folder / "stage2",
                motive_corpus=CORPUS, motive_conf=True)
        return self.datasets[split]

    def rank(self, ds, row, action, beam):
        sample = ds.data_output[row]
        ids = torch.as_tensor(sample["input_ids"][sample["attention_mask"].astype(bool)],
                              device=self.device).view(1, -1)
        z = torch.as_tensor(ds.motive_conf[row], device=self.device).view(1)
        return decode_rank(self.ranker, self.tok, ds, ids, ds.data[row]["tgt_item"].strip(' "\n'),
                           action, z, self.prefixes, beam) or 0


    @torch.inference_mode()
    def ntp(self, ds, row, actions):
        """Mean target-token log probability for each motive triple at fixed confidence."""
        sample = ds.data_output[row]
        prompt = torch.as_tensor(sample["input_ids"][sample["attention_mask"].astype(bool)],
                                 device=self.device).view(1, -1)
        target_ids = ds.tokenizer.encode(ds.data[row]["tgt_item"], bos=False, eos=False) + ds.end_token
        target = torch.tensor(target_ids, device=self.device)
        z = torch.as_tensor(ds.motive_conf[row], device=self.device).view(1)
        supports = torch.as_tensor(ds.support_table[actions], device=self.device)
        return score_target(self.ranker, prompt, target, supports, z)


def score_target(model, prompt, target, supports, z):
    # History and gate are identical across actions. Only the motive-dependent thought changes.
    embeds, _, _ = model.generate_embs(prompt)
    pos = (prompt[0] == model.config.vocab_size - 3).nonzero().item()
    latent = embeds[:, pos].expand(len(supports), -1)
    thoughts = model.mix_motives(latent, latent[:, None], supports, z.expand(len(supports)))
    teacher_inputs = model.model.embed_tokens(target[:-1])[None]
    inputs = torch.cat((embeds, teacher_inputs), dim=1).expand(len(supports), -1, -1).clone()
    inputs[:, pos] = thoughts.to(inputs.dtype)
    hidden = model.model(inputs_embeds=inputs, use_cache=False).last_hidden_state
    logits = model.lm_head(hidden[:, -len(target):]).float()
    return -torch.nn.functional.cross_entropy(logits.transpose(1, 2),
                target.expand(len(supports), -1), reduction="none").mean(dim=1)


def ndcg(rank):
    return 1 / math.log2(rank + 1) if rank else 0.


def features(args, saved, split):
    with np.load(args.features / f"ext_features_{split}.npz") as z:
        x = torch.from_numpy(np.concatenate([z[k] for k in saved["keys"]], axis=1)).float()
    return x.sub_(saved["mu"]).div_(saved["sd"])


@torch.no_grad()
def evaluate(split, policy, x, rewards, original=False):
    ds = rewards.dataset(split)
    if len(ds) != len(x):
        raise ValueError("Feature and ranking rows do not match")
    sums = torch.zeros(8, device=rewards.device, dtype=torch.float64)
    for row in range(dist.get_rank(), len(ds), dist.get_world_size()):
        action = ds.support_rows[row] if original else policy(x[row].to(rewards.device)).topk(3).indices.tolist()
        rank = rewards.rank(ds, row, action, 10)
        for j, k in enumerate((1, 3, 5, 10)):
            if 0 < rank <= k:
                sums[j] += 1
                sums[j+4] += ndcg(rank)
    dist.all_reduce(sums)
    names = [f"{metric}@{k}" for metric in ("hr", "ndcg") for k in (1, 3, 5, 10)]
    return dict(zip(names, (sums / len(ds)).tolist()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "data", "features", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--reward", choices=("ndcg100", "ntp"), default="ndcg100")
    args = p.parse_args()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    device = torch.device("cuda", torch.cuda.current_device())
    from datetime import timedelta
    dist.init_process_group("nccl", timeout=timedelta(hours=2))
    me, world = dist.get_rank(), dist.get_world_size()
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "test.json").exists():
        if me == 0 and (args.output / "best.pt").is_file():
            (args.output / "latest.pt").unlink(missing_ok=True)
        dist.destroy_process_group()
        return
    torch.manual_seed(SEED)
    rewards = Rewards(args, device)
    cls = rewards.folder / "retriever/cls"
    saved = torch.load(cls / "mlp.pt", map_location="cpu", weights_only=False)
    policy = Retriever(saved).eval().to(device)  # Disable dropout while sampling and scoring the same policy.
    prior = copy.deepcopy(policy).requires_grad_(False)
    opt = torch.optim.AdamW(policy.parameters(), lr=1e-5, weight_decay=0.)
    train = rewards.dataset("train")
    x = features(args, saved, "train")
    valid = features(args, saved, "valid")
    oof = np.load(cls / "scores_train.npy", mmap_mode="r")
    if len(x) != len(train) or oof.shape != (len(x), len(train.support_table)):
        raise ValueError("Cross-fitted logits and training rows do not match")
    order = np.random.default_rng(SEED).permutation(len(x))
    state_path = args.output / "latest.pt"
    best_path = args.output / "best.pt"
    cursor, evaluated, best = 0, -1, -1.
    if state_path.exists():
        state = torch.load(state_path, map_location="cpu", weights_only=False)
        if state.get("reward", "ndcg100") != args.reward:
            raise ValueError("Checkpoint uses a different training reward")
        policy.load_state_dict(state["policy"])
        opt.load_state_dict(state["optimizer"])
        cursor, evaluated, best = state["cursor"], state["evaluated"], state["best"]
        del state
    tracking = init_training_run(dataset=CATEGORY, run_name=args.output.name, config={
        "lr":1e-5, "kl_weight":0.01, "batch":BATCH, "training_histories":len(x),
        "training_reward":args.reward, "selection_cutoff":10, "seed":SEED}) if me == 0 else None

    def log(values):
        if me == 0:
            print(json.dumps(dict(histories=cursor, **values)), flush=True)
            if tracking is not None:
                tracking.log(dict(histories=cursor, **values))

    def persist():
        if me == 0:
            save_torch(state_path, dict(policy=policy.state_dict(), optimizer=opt.state_dict(),
                                        cursor=cursor, evaluated=evaluated, best=best, reward=args.reward))
        dist.barrier()

    def validate():
        nonlocal best, evaluated
        scores = evaluate("valid", policy, valid, rewards, original=(cursor == 0))
        if me == 0:
            publish(args.output / f"validation_{cursor}.json", scores)
        if scores["ndcg@10"] > best:
            best = scores["ndcg@10"]
            if me == 0:
                save_torch(best_path, dict(saved, state_dict={k:v.cpu() for k,v in policy.state_dict().items()},
                                          histories=cursor, valid_ndcg10=best, training_reward=args.reward))
        evaluated = cursor
        log({f"valid/{k}":v for k,v in scores.items()})
        persist()

    def validation_due():
        return cursor != evaluated and (cursor % (3 * SEGMENT) == 0 or cursor == len(x))

    if validation_due():
        validate()
    stop = min((cursor // SEGMENT + 1) * SEGMENT, len(x))
    if args.reward == "ntp":
        stop = len(x)
    while cursor < stop:
        rows = order[cursor:min(cursor + BATCH, stop)]
        opt.zero_grad(set_to_none=True)
        stats = torch.zeros(2, device=device)
        for row in rows[me::world]:
            feat = x[row].to(device)
            reference = torch.tensor(oof[row], device=device, dtype=torch.float32)
            # Start each training row at its out-of-fold logits; learn a change to the saved MLP.
            logits = reference + (policy(feat) - prior(feat))
            gen = torch.Generator(device=device).manual_seed(SEED + int(row))
            acts = sample_triples(logits, gen)
            if args.reward == "ntp":
                triples = np.vstack((train.support_rows[row], acts.cpu().numpy()))
                scores = rewards.ntp(train, row, triples)
                baseline, observed = scores[0], scores[1:]
            else:
                baseline = ndcg(rewards.rank(train, row, train.support_rows[row], 100))
                observed = logits.new_tensor([ndcg(rewards.rank(train, row, a, 100)) for a in acts.tolist()])
            advantage = observed - baseline
            (policy_loss(logits, reference, acts, advantage, .01) / len(rows)).backward()
            stats += torch.stack((observed.mean(), advantage.mean()))
        for param in policy.parameters():
            if param.grad is None:
                param.grad = torch.zeros_like(param)
            dist.all_reduce(param.grad)
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        cursor += len(rows)
        dist.all_reduce(stats)
        log({f"train_mean_{args.reward}": stats[0].item()/len(rows),
             "train_mean_advantage": stats[1].item()/len(rows)})
        if cursor % 128 == 0 or cursor == stop:
            persist()
        if validation_due():
            validate()
    if cursor == len(x):
        if me == 0:
            save_torch(args.output / "last.pt", dict(saved,
                state_dict={k:v.cpu() for k,v in policy.state_dict().items()},
                histories=cursor, training_reward=args.reward))
        test = features(args, saved, "test")
        baseline = evaluate("test", prior, test, rewards, original=True)
        final = evaluate("test", policy, test, rewards)
        if me == 0:
            publish(args.output / "test.json", dict(checkpoint="last.pt", histories=cursor, original=baseline,
                last=final, delta={k:final[k]-v for k,v in baseline.items()}))
            state_path.unlink(missing_ok=True)
        log({f"test/{k}":v for k,v in final.items()})
    if tracking is not None:
        tracking.finish()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()

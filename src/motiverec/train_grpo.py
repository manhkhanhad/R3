"""R3 latent- and motive-noise GRPO for the pretrained RetConfBal reader."""
import argparse
import os
import sys
from pathlib import Path

import torch
from accelerate.utils import gather
from safetensors import safe_open
from transformers import AutoTokenizer, set_seed
from trl import GRPOConfig
from trl.trainer.grpo_trainer import selective_log_softmax

from dataset import CollabRecDataset
from reader import CollabRecF2
from experiment_tracking import init_training_run, wandb_report_to

sys.path.append(str(Path(__file__).resolve().parents[1] / "grpo_attention_tuning"))
from grpo_trainer import NoiseGRPORecTrainer


class RetConfBalPolicy(CollabRecF2):
    def forward(self, input_ids, attention_mask, support_tokens, motive_conf, noise, logits_to_keep, extra_motives=None):
        thought_pos = (input_ids[0] == self.config.vocab_size - 3).nonzero().item()
        if extra_motives is None:
            embeds, _, _ = self.generate_embs(input_ids, support_tokens=support_tokens, motive_conf=motive_conf)
            thoughts = embeds[:, thought_pos].float() + noise
        else:
            # Without supports, the stage-1 reader returns the RATT history latent.
            embeds, _, _ = self.generate_embs(input_ids)
            latent = embeds[:, thought_pos]
            clean = self.mix_motives(latent, latent[:, None], support_tokens, motive_conf)
            n = len(extra_motives)
            augmented = torch.cat((support_tokens.expand(n, -1, -1), extra_motives[:, None]), dim=1)
            history = latent.expand(n, -1)
            perturbed = self.mix_motives(history, history[:, None], augmented, motive_conf.expand(n))
            thoughts = torch.cat((clean, perturbed), dim=0)
        embeds = embeds.expand(len(thoughts), -1, -1).clone()
        embeds[:, thought_pos] = thoughts.to(embeds.dtype)
        hidden = self.model(inputs_embeds=embeds, attention_mask=attention_mask.expand(len(thoughts), -1),
                            use_cache=False).last_hidden_state
        return self.lm_head(hidden[:, -logits_to_keep:])


def collate_group(rows):
    first = rows[0]
    if len(rows) != 8 or any(r["row_id"] != first["row_id"] for r in rows):
        raise ValueError("Expected eight R3 perturbations of one training example per device")
    keep = first["attention_mask"].astype(bool)
    return {k: torch.as_tensor(first[k][keep] if k in ("input_ids", "attention_mask", "labels")
                               else first[k]).unsqueeze(0)
            for k in ("input_ids", "attention_mask", "labels", "support_tokens", "motive_conf", "support_ids")}


class RetrievedTrainingRows(CollabRecDataset):
    def __getitem__(self, idx):
        # The GRPO reward uses only the target title. Use the deployed top-k reader.
        row = self.row_ids[idx]
        return dict(self.data_output[idx], row_id=row, support_ids=self.support_rows[row], support_tokens=self.support_table[self.support_rows[row]],
                    motive_conf=self.motive_conf[row])


class RetConfBalTrainer(NoiseGRPORecTrainer):
    def __init__(self, *args, perturbation="latent", **kwargs):
        super().__init__(*args, **kwargs)
        self.perturbation = perturbation
        if perturbation != "latent":
            self.motive_bank = torch.as_tensor(self.train_dataset.support_table, device=self.accelerator.device)


    def logps(self, model, batch, noise):
        labels = batch["labels"]
        targets = labels[labels != -100].unsqueeze(0)
        outputs = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                        support_tokens=batch["support_tokens"], motive_conf=batch["motive_conf"], noise=noise,
                        logits_to_keep=targets.shape[1] + 1, extra_motives=batch.get("extra_motives"))
        logits = outputs[:, :-1].float()
        return selective_log_softmax(logits, targets.expand(self.num_generations, -1))

    @torch.no_grad()
    def _generate_and_score_completions(self, inputs):
        batch = {k: v.to(self.accelerator.device) for k, v in inputs.items()}
        mode = self.perturbation
        if mode == "alternating":
            mode = "latent" if self._step % 2 == 0 else "motive"
        noise = None
        if mode == "latent":
            noise = torch.randn(self.num_generations, self.model.config.hidden_size, device=self.accelerator.device) * 1.5
            noise[0].zero_()
        else:
            candidates = torch.randperm(len(self.motive_bank), device=self.accelerator.device)
            selected = candidates[~torch.isin(candidates, batch["support_ids"].flatten())][:self.num_generations - 1]
            if len(selected) != self.num_generations - 1:
                raise ValueError("Too few distinct non-retrieved motive prototypes")
            batch["extra_motives"] = self.motive_bank[selected]
        old = self.logps(self.model, batch, noise)
        ref = self.logps(self.ref_model, batch, noise)
        rewards = gather(-torch.exp(-old.mean(dim=1)))
        # R3 subtracts the global mean of the unperturbed rewards, then L2-normalizes.
        advantage = rewards - rewards[::self.num_generations].mean()
        advantage /= advantage.norm() + 1e-6
        start = self.accelerator.process_index * self.num_generations
        self._metrics["train"][f"{mode}_reward"].append(rewards.mean().item())
        self._metrics["train"]["reward"].append(rewards.mean().item())
        return dict(batch=batch, noise=noise, old_per_token_logps=old, ref_per_token_logps=ref,
                    advantages=advantage[start:start + self.num_generations])

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        logps = self.logps(model, inputs["batch"], inputs["noise"])
        return self.policy_loss(inputs, logps, torch.ones_like(logps))


def negative_perplexity(completions, **kwargs):
    """Reward computed from title token log probabilities in the R3 rollout."""
    raise RuntimeError("Use RetConfBalTrainer's latent-noise rollout")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("data_root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--dataset", default="CDs_and_Vinyl")
    parser.add_argument("--perturbation", choices=("latent", "motive", "alternating"), default="latent")
    args = parser.parse_args()
    set_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint)
    model = RetConfBalPolicy.from_pretrained(args.checkpoint, torch_dtype=torch.bfloat16)
    if model.thought_compose != "retconfbal" or model.retconfbal_ablation != "full":
        raise ValueError("Expected a full RetConfBal stage 1 checkpoint")
    assert tokenizer.convert_tokens_to_ids("<|Thought|>") == model.config.vocab_size - 3
    with safe_open(args.checkpoint / "model.safetensors", framework="pt") as f:
        for name in ("conf_scale", "conf_bias"):
            getattr(model, name).data = f.get_tensor(name).float()
    model.requires_grad_(False)
    model.ratt.requires_grad_(True)
    corpus = "motive_corpus_v6/P1000"
    ds = RetrievedTrainingRows(str(args.data_root), args.dataset, tokenizer, dataset_type="train",
                               support_dir=args.data_root / args.dataset / "collab" / corpus / "stage2",
                               support_mode="text", support_k=3, motive_corpus=corpus, motive_conf=True)
    world = int(os.environ.get("WORLD_SIZE", 1))
    if 256 % (8 * world):
        raise ValueError("Effective batch size must be divisible by the global microbatch")
    cfg = GRPOConfig(output_dir=str(args.output), run_name=args.output.name, learning_rate=1e-4,
                     warmup_steps=200, lr_scheduler_type="cosine", num_train_epochs=1, seed=42,
                     per_device_train_batch_size=8, per_device_eval_batch_size=8, num_generations=8,
                     gradient_accumulation_steps=256 // (8 * world), beta=0.01, epsilon=0.2,
                     epsilon_high=0.28, temperature=1.0, num_iterations=1, bf16=True, logging_steps=1, save_steps=100,
                     save_total_limit=2, remove_unused_columns=False, ddp_find_unused_parameters=False,
                     report_to=wandb_report_to())
    init_training_run(dataset=args.dataset, run_name=args.output.name,
                      config={"stage1": str(args.checkpoint), "trainable": "ratt", "support_k": 3, "perturbation": args.perturbation})
    trainer = RetConfBalTrainer(prefix_allowed_tokens_fn=None, model=model, args=cfg, reward_funcs=negative_perplexity,
                                train_dataset=ds, processing_class=tokenizer, perturbation=args.perturbation)
    trainer.data_collator = collate_group
    # Trainer writes trainer_state.json after model and optimizer files. A preemption
    # can leave a newer directory with only a partial checkpoint.
    complete = [state.parent for state in args.output.glob("checkpoint-*/trainer_state.json")]
    last = max(complete, key=lambda p: int(p.name.split("-")[-1]), default=None)
    trainer.train(resume_from_checkpoint=str(last) if last else None)
    trainer.save_model(str(args.output))
    if trainer.is_world_process_zero():
        tokenizer.save_pretrained(args.output)
        (args.output / ".training_complete").touch()


if __name__ == "__main__":
    main()

# R3 and MotiveRec

Run these commands from the worktree root in the R3 environment. Set `DATA_ROOT` to the directory containing the prepared category splits.

```bash
conda activate rrec
export DATA_ROOT=../R3/data

# Original R3: supervised training, then GRPO training and evaluation
bash scripts/latent_train.sh
bash scripts/attention_grpo.sh
bash scripts/grpo_eval.sh

# MotiveRec: train and evaluate with retrieved rationale supports
./run_collabrec.sh
```

The MotiveRec launcher defaults to CDs_and_Vinyl, 10 supports, and rationale alignment weight 0.1. Set `COLLAB_DIR` to use a different directory of prepared IntuRec collaboration artifacts.

If you find our paper or code helpful to your work, please cite it.

```
@article{latentr3,
  title={Reinforced latent reasoning for llm-based recommendation},
  author={Zhang, Yang and Xu, Wenxin and Zhao, Xiaoyan and Wang, Wenjie and Feng, Fuli and He, Xiangnan and Chua, Tat-Seng},
  journal={arXiv preprint arXiv:2505.19092},
  year={2025}
}
```

To reproduce the CDs MotiveRec baseline from IntuRec job 368133, submit from the
worktree root with `mkdir -p run_logs && sbatch scripts/motiverec_368133.sbatch`.
This entry point uses the reference reader, prompt tokens, batching, optimizer
loop and constrained decoding from the IntuRec source snapshot `ad1f510`.
The archived job records its settings but does not record a Git revision.
It reads the original v6/P1000 retrieval files from the adjacent IntuRec
worktree and writes fresh checkpoints under `reference_368133/retrain_<job id>`.
The reported test ranking uses the last epoch; checkpoint retention additionally
preserves the two epochs with the lowest validation NTP loss.

MotiveRec training exposes the epoch with the lowest validation next-token loss at `<run_dir>/best/` (earlier epoch wins ties). Use `--eval_ckpt best` to decode it. Ordinary training exports the last epoch at the run root and uses it for primary test rankings. Explicit comparison runs can request validation-best evaluation with `--use_best` or evaluate named epoch checkpoints. Retriever RL reports the final policy in `last.pt`, retains `best.pt` by validation NDCG@10, and removes the temporary resume state after publishing test results.

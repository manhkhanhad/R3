"""History attention used by the MotiveRec retconfbal reader."""
import torch
import torch.nn as nn
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

from rope import VanillaRoPE


class RATT(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size
        self.query = nn.Linear(hidden_size, hidden_size)
        self.key = nn.Linear(hidden_size, hidden_size)
        self.value = nn.Linear(hidden_size, hidden_size)
        self.rope = VanillaRoPE(hidden_size)

    def forward(self, hidden_states, attention_mask, thought_idx, ref_norm=None):
        # hidden_states [bsz, seqlen, dim], attention_mask [bsz, seqlen], thought_idx [bsz] -> [bsz, dim]
        bsz, seqlen, _ = hidden_states.shape
        hidden_states = hidden_states.to(self.query.weight.dtype)
        pos = torch.arange(seqlen, device=hidden_states.device)
        cos, sin = self.rope(pos.unsqueeze(0))
        cos, sin = cos.to(hidden_states.dtype), sin.to(hidden_states.dtype)
        q, k = apply_rotary_pos_emb(self.query(hidden_states), self.key(hidden_states),
                                    cos.squeeze(0), sin.squeeze(0), unsqueeze_dim=0)
        v = self.value(hidden_states)
        rows = torch.arange(bsz, device=hidden_states.device)
        q_sel = q[rows, thought_idx - 1].unsqueeze(1)  # [bsz, 1, dim]
        scores = (q_sel @ k.transpose(-2, -1)).squeeze(1).float() / self.hidden_size ** 0.5  # [bsz, seqlen]
        keep = attention_mask.bool() & (pos.unsqueeze(0) < thought_idx.unsqueeze(1))
        attn = torch.softmax(scores.masked_fill(~keep, float("-inf")), dim=-1)
        self.last_attn = attn.detach()
        return (attn.to(v.dtype).unsqueeze(1) @ v).squeeze(1)

import os
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
from typing import Optional, Tuple, Union
import torch
from transformers import Qwen2ForCausalLM
from transformers.modeling_outputs import CausalLMOutputWithPast
import torch.nn as nn
from rope import VanillaRoPE


class InjectNet(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size
        self.W_q = nn.Linear(hidden_size, hidden_size)
        self.W_k = nn.Linear(hidden_size, hidden_size)
        self.W_v = nn.Linear(hidden_size, hidden_size)
        self.rope = VanillaRoPE(hidden_size)
        self.W_q_2 = nn.Linear(hidden_size, hidden_size)
        self.W_k_2 = nn.Linear(hidden_size, hidden_size)
        self.W_v_2 = nn.Linear(hidden_size, hidden_size)

    def apply_rotary_pos_emb(self, Q, K, costheta, sintheta):
        # Q: [bsz, seqlen, dim], K: [bsz, seqlen, dim], costheta: [bsz, seqlen, seqlen], sintheta: [bsz, seqlen, seqlen]
        Q_negrotary = torch.cat([
                -Q[..., Q.shape[-1] // 2:],
                Q[..., :Q.shape[-1] // 2]
            ],
            dim=-1
        )
        K_negrotary = torch.cat([
                -K[..., K.shape[-1] // 2:],
                K[..., :K.shape[-1] // 2]
            ],
            dim=-1
        )
        Q = Q * costheta + Q_negrotary * sintheta
        K = K * costheta + K_negrotary * sintheta
        return Q, K
    
    def forward(self, query, x, attention_mask):
        # query: [bsz, 1, dim], x: [bsz, N, seqlen, dim], attention_mask: [bsz, N, seqlen]
        bsz, N, seqlen, dim = x.shape
        
        x_ = x.reshape(-1, seqlen, dim)
        attention_mask_ = attention_mask.reshape(-1, seqlen)

        arange = torch.arange(seqlen, device=attention_mask.device).unsqueeze(0)  # [1, seqlen]

        Q = self.W_q(x_)
        K = self.W_k(x_)
        V = self.W_v(x_)

        costheta, sintheta = self.rope(
            torch.arange(0, seqlen, device=x.device)[None, :].float().expand(bsz*N, -1)
        )
        costheta = costheta.to(Q.dtype)
        sintheta = sintheta.to(Q.dtype)
        Q, K = self.apply_rotary_pos_emb(Q, K, costheta, sintheta)

        Q_selected = Q[:, -1:, :] # [bsz*N, 1, dim]

        attn_scores = Q_selected @ K.transpose(-2, -1) / (dim ** 0.5) # [bsz*N, 1, seqlen]
        attn_scores = attn_scores.masked_fill(attention_mask_.unsqueeze(1) == 0, float('-inf'))

        attn_probs = torch.softmax(attn_scores, dim=-1) # [bsz*N, 1, seqlen]

        output_selected = torch.matmul(attn_probs, V)  # [bsz*N, 1, dim]
        output = output_selected.squeeze(1).reshape(-1, N, dim) # [bsz, N, dim]

        Q_ = self.W_q_2(query)  # [bsz, 1, dim]
        K_ = self.W_k_2(output) # [bsz, N, dim]
        V_ = self.W_v_2(output) # [bsz, N, dim]

        attn_scores_ = Q_ @ K_.transpose(-2, -1) / (dim ** 0.5) # [bsz, 1, N]
        attn_probs_ = torch.softmax(attn_scores_, dim=-1) # [bsz, 1, N]
        res = torch.matmul(attn_probs_, V_).squeeze(1)  # [bsz, dim]

        return res

    def convertseq2emb(self,x, attention_mask):
        # x: [bsz, seqlen, dim], attention_mask: [bsz, seqlen]
        bsz, seqlen, dim = x.shape
        Q = self.W_q(x)
        K = self.W_k(x)
        V = self.W_v(x)

        costheta, sintheta = self.rope(
            torch.arange(0, seqlen, device=x.device)[None, :].float().expand(bsz, -1)
        )
        costheta = costheta.to(Q.dtype)
        sintheta = sintheta.to(Q.dtype)
        Q, K = self.apply_rotary_pos_emb(Q, K, costheta, sintheta)

        Q_selected = Q[:, -1:, :] # [bsz, 1, dim]

        attn_scores = Q_selected @ K.transpose(-2, -1) / (dim ** 0.5) # [bsz, 1, seqlen]
        attn_scores = attn_scores.masked_fill(attention_mask.unsqueeze(1) == 0, float('-inf'))

        attn_probs = torch.softmax(attn_scores, dim=-1) # [bsz, 1, seqlen]

        output_selected = torch.matmul(attn_probs, V)  # [bsz, 1, dim]
        output = output_selected.squeeze(1) # [bsz, dim]
        return output

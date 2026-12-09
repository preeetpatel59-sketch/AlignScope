"""Attention supporting MHA/MQA/GQA (Q2) with a choice of positional scheme: RoPE applied
to q/k inside attention, or none (if positions are handled by sinusoidal PE at the input,
as in Q1)."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from rope import build_rope_cache, apply_rope

_MASK_FILL = torch.finfo(torch.float32).min


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model, n_heads, n_kv_heads, max_seq_len, dropout=0.0,
                 use_rope=False, attention_scale=None):
        super().__init__()
        assert d_model % n_heads == 0 and n_heads % n_kv_heads == 0
        self.n_heads, self.n_kv_heads = n_heads, n_kv_heads
        self.n_rep = n_heads // n_kv_heads          # query heads sharing each kv head
        self.d_head = d_model // n_heads
        self.use_rope = use_rope
        # Preserve the Q1.4 scaling hook. None -> standard 1/sqrt(d_head).
        self.attention_scale = (1.0 / math.sqrt(self.d_head)) if attention_scale is None else float(attention_scale)

        self.q_proj = nn.Linear(d_model, n_heads * self.d_head, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv_heads * self.d_head, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv_heads * self.d_head, bias=False)
        self.out_proj = nn.Linear(n_heads * self.d_head, d_model, bias=False)
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

        mask = torch.tril(torch.ones(max_seq_len, max_seq_len, dtype=torch.bool))
        self.register_buffer("causal_mask", mask, persistent=False)

        if use_rope:
            cos, sin = build_rope_cache(max_seq_len, self.d_head)
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)

    def _split_heads(self, t, n):
        return torch.movedim(t.unflatten(-1, (n, self.d_head)), 1, 2)

    def forward(self, x):
        B, T, C = x.shape
        q = self._split_heads(self.q_proj(x), self.n_heads)     # (B, H,   T, d_head)
        k = self._split_heads(self.k_proj(x), self.n_kv_heads)  # (B, Hkv, T, d_head)
        v = self._split_heads(self.v_proj(x), self.n_kv_heads)

        if self.use_rope:
            # Rotate queries and keys (never values) using the cached angles up to T.
            q = apply_rope(q, self.rope_cos[:T], self.rope_sin[:T])
            k = apply_rope(k, self.rope_cos[:T], self.rope_sin[:T])

        if self.n_rep > 1:
            shape = (B, self.n_kv_heads, self.n_rep, T, self.d_head)
            k = k.unsqueeze(2).expand(shape).reshape(B, self.n_heads, T, self.d_head)
            v = v.unsqueeze(2).expand(shape).reshape(B, self.n_heads, T, self.d_head)

        scores = (q @ k.transpose(-2, -1)) * self.attention_scale  # (B, H, T, T)
        allowed = self.causal_mask[:T, :T]                          # True where permitted
        scores = torch.where(allowed, scores, scores.new_full((), _MASK_FILL))
        weights = self.attn_dropout(torch.softmax(scores, dim=-1))
        context = weights @ v                                       # (B, H, T, d_head)

        merged = torch.movedim(context, 1, 2).flatten(-2)
        return self.resid_dropout(self.out_proj(merged))
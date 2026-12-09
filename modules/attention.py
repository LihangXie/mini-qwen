"""Scaled dot-product causal multi-head attention with RoPE."""

import torch
from torch import nn

from .rope import RotaryEmbedding


class MultiHeadAttention(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int):
        super().__init__()
        if hidden_size % num_heads != 0:
            raise ValueError("hidden_size must be divisible by num_heads")

        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads

        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.rope = RotaryEmbedding(self.head_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Accept [seq_len, hidden_size] or [batch, seq_len, hidden_size].
        unbatched = x.ndim == 2
        if unbatched:
            x = x.unsqueeze(0)
        elif x.ndim != 3:
            raise ValueError("x must have shape [seq, hidden] or [batch, seq, hidden]")

        batch_size, seq_len, hidden_size = x.shape
        if hidden_size != self.hidden_size:
            raise ValueError(f"Expected hidden size {self.hidden_size}, got {hidden_size}")

        # Project, then reshape to [batch, heads, sequence, head_dim].
        q = self.q_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        position_ids = torch.arange(seq_len, device=x.device).expand(batch_size, seq_len)
        q = self.rope(q, position_ids)
        k = self.rope(k, position_ids)

        # Scaled dot-product attention with a causal mask (no attending to future tokens).
        scores = torch.matmul(q, k.transpose(-2, -1)) * (self.head_dim ** -0.5)
        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, dtype=torch.bool, device=x.device),
            diagonal=1,
        )
        scores = scores.masked_fill(causal_mask, float("-inf"))
        attention_weights = torch.softmax(scores, dim=-1)
        output = torch.matmul(attention_weights, v)

        # Merge heads and apply the output projection.
        output = output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.hidden_size)
        output = self.o_proj(output)

        return output.squeeze(0) if unbatched else output

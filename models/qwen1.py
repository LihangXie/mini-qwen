"""Qwen1-style decoder layer with MHA, RoPE, RMSNorm, and SwiGLU."""

import torch
from torch import nn

from modules.attention import MultiHeadAttention
from modules.normalization import RMSNorm
from modules.ffn import SwiGLU
from modules.embedding import TokenEmbedding, LMHead


class Qwen1DecoderLayer(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        intermediate_size: int,
    ):
        super().__init__()

        self.input_layernorm = RMSNorm(hidden_size)
        self.self_attn = MultiHeadAttention(hidden_size, num_heads)
        self.post_attention_layernorm = RMSNorm(hidden_size)
        self.mlp = SwiGLU(hidden_size, intermediate_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x))
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class Qwen1(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        hidden_size: int,
        num_heads: int,
        intermediate_size: int,
        num_layers: int,
    ):
        super().__init__()

        self.token_embedding = TokenEmbedding(vocab_size, hidden_size)
        self.layers = nn.ModuleList(
            [
                Qwen1DecoderLayer(hidden_size, num_heads, intermediate_size)
                for _ in range(num_layers)
            ]
        )
        self.final_norm = RMSNorm(hidden_size)
        self.lm_head = LMHead(
            vocab_size,
            hidden_size,
            embedding=self.token_embedding,
        )

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.token_embedding(input_ids)

        for layer in self.layers:
            x = layer(x)

        x = self.final_norm(x)
        return self.lm_head(x)

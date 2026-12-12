"""Qwen3-style decoder with QK-Norm, GQA, and sparse MoE."""

import torch
from torch import nn

from modules.attention import GroupedQueryAttention
from modules.normalization import RMSNorm
from modules.moe import SparseMoE
from modules.embedding import TokenEmbedding, LMHead


class Qwen3DecoderLayer(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        intermediate_size: int,
        num_experts: int = 4,
        top_k: int = 2,
    ):
        super().__init__()

        self.input_layernorm = RMSNorm(hidden_size)
        self.self_attn = GroupedQueryAttention(
            hidden_size,
            num_heads,
            num_kv_heads,
            use_qk_norm=True,
        )
        self.post_attention_layernorm = RMSNorm(hidden_size)
        self.moe = SparseMoE(
            hidden_size,
            intermediate_size,
            num_experts=num_experts,
            top_k=top_k,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x))
        x = x + self.moe(self.post_attention_layernorm(x))
        return x


class Qwen3(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        intermediate_size: int,
        num_layers: int,
        num_experts: int = 4,
        top_k: int = 2,
    ):
        super().__init__()

        self.token_embedding = TokenEmbedding(vocab_size, hidden_size)
        self.layers = nn.ModuleList(
            [
                Qwen3DecoderLayer(
                    hidden_size=hidden_size,
                    num_heads=num_heads,
                    num_kv_heads=num_kv_heads,
                    intermediate_size=intermediate_size,
                    num_experts=num_experts,
                    top_k=top_k,
                )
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

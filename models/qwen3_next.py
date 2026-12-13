"""Qwen3-Next-style hybrid decoder with recurrent GDN and gated attention."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from modules.attention import GroupedQueryAttention
from modules.embedding import TokenEmbedding, LMHead
from modules.gdn import GatedDeltaNet
from modules.moe import SparseMoE
from modules.normalization import RMSNorm


@dataclass
class Qwen3NextLayerCache:
    recurrent: torch.Tensor | None = None
    conv: torch.Tensor | None = None


class GatedAttention(nn.Module):
    """Causal GQA over the current sequence, with an output gate."""

    def __init__(self, hidden_size: int, num_heads: int, num_kv_heads: int):
        super().__init__()
        self.attention = GroupedQueryAttention(
            hidden_size,
            num_heads,
            num_kv_heads,
        )
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.z_proj = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor):
        if x.ndim != 3:
            raise ValueError("x must have shape [B, T, hidden_size]")

        batch_size, seq_len, hidden_size = x.shape
        if hidden_size != self.hidden_size:
            raise ValueError(f"Expected hidden size {self.hidden_size}, got {hidden_size}")

        attention = self.attention
        q = attention.q_proj(x).view(
            batch_size, seq_len, self.num_heads, self.head_dim
        ).transpose(1, 2)
        k = attention.k_proj(x).view(
            batch_size, seq_len, attention.num_kv_heads, self.head_dim
        ).transpose(1, 2)
        v = attention.v_proj(x).view(
            batch_size, seq_len, attention.num_kv_heads, self.head_dim
        ).transpose(1, 2)

        position_ids = torch.arange(seq_len, device=x.device).expand(batch_size, seq_len)
        q = attention.rope(attention.q_norm(q), position_ids)
        k = attention.rope(attention.k_norm(k), position_ids)

        k = k.repeat_interleave(attention.groups, dim=1)
        v = v.repeat_interleave(attention.groups, dim=1)
        scores = torch.matmul(q, k.transpose(-2, -1)) * (self.head_dim ** -0.5)
        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, dtype=torch.bool, device=x.device),
            diagonal=1,
        )
        scores = scores.masked_fill(causal_mask[None, None, :, :], float("-inf"))
        attention_weights = torch.softmax(scores, dim=-1)
        output = torch.matmul(attention_weights, v)

        z = self.z_proj(x).view(
            batch_size, seq_len, self.num_heads, self.head_dim
        ).transpose(1, 2)
        output = output * F.silu(z)
        output = output.transpose(1, 2).contiguous().view(
            batch_size, seq_len, self.hidden_size
        )
        return attention.o_proj(output)


class Qwen3NextDecoderLayer(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        intermediate_size: int,
        layer_type: str,
        num_v_heads: int | None = None,
        num_experts: int = 4,
        top_k: int = 2,
        conv_kernel_size: int = 4,
    ):
        super().__init__()
        layer_type = layer_type.lower()
        if layer_type not in {"gdn", "attention"}:
            raise ValueError("layer_type must be 'gdn' or 'attention'")

        self.layer_type = layer_type
        self.pre_norm = RMSNorm(hidden_size)
        self.post_attention_norm = RMSNorm(hidden_size)
        if layer_type == "gdn":
            self.gdn = GatedDeltaNet(
                hidden_size,
                num_heads,
                num_v_heads=num_v_heads,
                conv_kernel_size=conv_kernel_size,
            )
        else:
            self.attention = GatedAttention(
                hidden_size,
                num_heads,
                num_kv_heads,
            )
        self.moe = SparseMoE(
            hidden_size,
            intermediate_size,
            num_experts=num_experts,
            top_k=top_k,
        )

    def forward(self, x: torch.Tensor, cache: Qwen3NextLayerCache | None = None):
        if cache is None:
            cache = Qwen3NextLayerCache()

        residual = x
        h = self.pre_norm(x)
        if self.layer_type == "gdn":
            h, recurrent, conv = self.gdn(h, cache.recurrent, cache.conv)
            new_cache = Qwen3NextLayerCache(recurrent=recurrent, conv=conv)
        else:
            h = self.attention(h)
            new_cache = Qwen3NextLayerCache()

        x = residual + h
        x = x + self.moe(self.post_attention_norm(x))
        return x, new_cache


class Qwen3Next(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        intermediate_size: int,
        num_layers: int,
        num_v_heads: int | None = None,
        layer_types: list[str] | None = None,
        num_experts: int = 4,
        top_k: int = 2,
        conv_kernel_size: int = 4,
    ):
        super().__init__()
        if layer_types is None:
            pattern = ("gdn", "gdn", "gdn", "attention")
            layer_types = [pattern[index % len(pattern)] for index in range(num_layers)]
        elif len(layer_types) != num_layers:
            raise ValueError("layer_types length must match num_layers")

        self.token_embedding = TokenEmbedding(vocab_size, hidden_size)
        self.layers = nn.ModuleList(
            [
                Qwen3NextDecoderLayer(
                    hidden_size=hidden_size,
                    num_heads=num_heads,
                    num_kv_heads=num_kv_heads,
                    intermediate_size=intermediate_size,
                    layer_type=layer_type,
                    num_v_heads=num_v_heads,
                    num_experts=num_experts,
                    top_k=top_k,
                    conv_kernel_size=conv_kernel_size,
                )
                for layer_type in layer_types
            ]
        )
        self.final_norm = RMSNorm(hidden_size)
        self.lm_head = LMHead(
            vocab_size,
            hidden_size,
            embedding=self.token_embedding,
        )

    def forward(self, token_ids: torch.Tensor, caches=None):
        if caches is None:
            caches = [Qwen3NextLayerCache() for _ in self.layers]
        elif len(caches) != len(self.layers):
            raise ValueError("caches length must match the number of layers")

        x = self.token_embedding(token_ids)
        new_caches = []
        for layer, cache in zip(self.layers, caches):
            x, cache = layer(x, cache)
            new_caches.append(cache)

        logits = self.lm_head(self.final_norm(x))
        return logits, new_caches

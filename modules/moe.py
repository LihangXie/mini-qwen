"""Sparse top-k mixture of SwiGLU experts."""

import torch
from torch import nn

from .ffn import SwiGLU


class SparseMoE(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        num_experts: int = 4,
        top_k: int = 2,
    ):
        super().__init__()
        if num_experts <= 0:
            raise ValueError("num_experts must be positive")
        if not 1 <= top_k <= num_experts:
            raise ValueError("top_k must be between 1 and num_experts")

        self.top_k = top_k
        self.router = nn.Linear(hidden_size, num_experts, bias=False)
        self.experts = nn.ModuleList(
            [
                SwiGLU(hidden_size, intermediate_size)
                for _ in range(num_experts)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        original_shape = x.shape
        x = x.reshape(-1, original_shape[-1])

        # Router logits and top-k expert assignments for each token.
        router_logits = self.router(x)
        topk_logits, topk_indices = torch.topk(
            router_logits,
            self.top_k,
            dim=-1,
        )
        topk_weights = torch.softmax(topk_logits, dim=-1)

        output = torch.zeros_like(x)

        # Run each expert only on tokens routed to it, then accumulate weighted outputs.
        for expert_idx, expert in enumerate(self.experts):
            token_indices, topk_positions = torch.where(topk_indices == expert_idx)
            if token_indices.numel() == 0:
                continue

            expert_input = x.index_select(0, token_indices)
            expert_output = expert(expert_input)
            expert_weights = topk_weights[
                token_indices,
                topk_positions,
            ].unsqueeze(-1)
            weighted_output = expert_output * expert_weights
            output = output.index_add(0, token_indices, weighted_output)

        return output.reshape(original_shape)

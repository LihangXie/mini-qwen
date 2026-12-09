"""Rotary position embeddings using split-half rotation."""

import torch
from torch import nn


class RotaryEmbedding(nn.Module):
    def __init__(
        self,
        head_dim: int,
        base: float = 50000.0,
    ):
        super().__init__()
        if head_dim <= 0 or head_dim % 2 != 0:
            raise ValueError("head_dim must be a positive even number")

        self.head_dim = head_dim
        frequencies = torch.arange(0, head_dim, 2, dtype=torch.float32)
        inv_freq = 1.0 / (base ** (frequencies / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(
        self,
        x: torch.Tensor,
        position_ids: torch.Tensor,
    ) -> torch.Tensor:
        if x.shape[-1] != self.head_dim:
            raise ValueError(f"Expected last dimension {self.head_dim}, got {x.shape[-1]}")
        if position_ids.shape[-1] != x.shape[-2]:
            raise ValueError("position_ids length must match x sequence dimension (-2)")

        inv_freq = self.inv_freq.to(device=x.device)
        positions = position_ids.to(device=x.device, dtype=inv_freq.dtype)
        angles = positions.unsqueeze(-1) * inv_freq
        cos = angles.cos()
        sin = angles.sin()

        # x is [..., sequence, head_dim]; add singleton dimensions for heads.
        while cos.ndim < x.ndim:
            cos = cos.unsqueeze(-3)
            sin = sin.unsqueeze(-3)

        cos = cos.to(dtype=x.dtype)
        sin = sin.to(dtype=x.dtype)
        first_half, second_half = x.chunk(2, dim=-1)

        rotated = torch.cat(
            (
                first_half * cos - second_half * sin,
                first_half * sin + second_half * cos,
            ),
            dim=-1,
        )
        return rotated

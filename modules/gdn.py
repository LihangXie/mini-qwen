"""Gated DeltaNet recurrent state and sequential reference update."""

import torch
from torch import nn

from .normalization import RMSNorm


def gated_delta_step(q, k, v, state, alpha, beta):
    """Apply one gated-delta recurrent update.

    Args:
        q, k: Tensors with shape [Dk].
        v: Tensor with shape [Dv].
        state: Tensor with shape [Dk, Dv].
        alpha, beta: Scalar decay and update-rate values.

    Returns:
        output: Tensor with shape [Dv].
        new_state: Tensor with shape [Dk, Dv].
    """
    decayed_state = alpha * state
    predicted_v = torch.matmul(k, decayed_state)
    delta_v = v - predicted_v
    new_state = decayed_state + beta * torch.outer(k, delta_v)
    output = torch.matmul(q, new_state)

    return output, new_state


def gated_delta_sequence(q, k, v, alpha, beta, state=None):
    """Apply gated-delta updates to a sequence in temporal order.

    Args:
        q, k: Tensors with shape [T, Dk].
        v: Tensor with shape [T, Dv].
        alpha, beta: Tensors with shape [T].
        state: Optional initial state with shape [Dk, Dv].

    Returns:
        outputs: Tensor with shape [T, Dv].
        state: Final state with shape [Dk, Dv].
    """
    if state is None:
        state = q.new_zeros((q.shape[-1], v.shape[-1]))

    outputs = []
    for timestep in range(q.shape[0]):
        output, state = gated_delta_step(
            q[timestep],
            k[timestep],
            v[timestep],
            state,
            alpha[timestep],
            beta[timestep],
        )
        outputs.append(output)

    if not outputs:
        return q.new_empty((0, v.shape[-1])), state

    return torch.stack(outputs, dim=0), state


def gated_delta_sequence_multihead(q, k, v, alpha, beta, state=None):
    """Apply recurrent gated-delta updates across a batch and multiple heads.

    Args:
        q, k: Tensors with shape [B, T, H, Dk].
        v: Tensor with shape [B, T, H, Dv].
        alpha, beta: Tensors with shape [B, T, H].
        state: Optional initial state with shape [B, H, Dk, Dv].

    Returns:
        outputs: Tensor with shape [B, T, H, Dv].
        state: Final state with shape [B, H, Dk, Dv].
    """
    if q.ndim != 4 or k.shape != q.shape:
        raise ValueError("q and k must have matching shape [B, T, H, Dk]")

    batch_size, seq_len, num_heads, key_dim = q.shape
    if v.shape[:3] != (batch_size, seq_len, num_heads):
        raise ValueError("v must have shape [B, T, H, Dv]")
    expected_gate_shape = (batch_size, seq_len, num_heads)
    if alpha.shape != expected_gate_shape or beta.shape != expected_gate_shape:
        raise ValueError("alpha and beta must have shape [B, T, H]")

    value_dim = v.shape[-1]
    if state is None:
        state = q.new_zeros((batch_size, num_heads, key_dim, value_dim))

    outputs = []
    for timestep in range(seq_len):
        q_t = q[:, timestep]
        k_t = k[:, timestep]
        v_t = v[:, timestep]

        decay = alpha[:, timestep, :, None, None]
        update_rate = beta[:, timestep, :, None, None]
        decayed_state = decay * state

        predicted_v = torch.einsum("bhd,bhdv->bhv", k_t, decayed_state)
        delta_v = v_t - predicted_v
        correction = update_rate * k_t.unsqueeze(-1) * delta_v.unsqueeze(-2)
        state = decayed_state + correction

        output = torch.einsum("bhd,bhdv->bhv", q_t, state)
        outputs.append(output)

    if not outputs:
        return q.new_empty((batch_size, 0, num_heads, value_dim)), state

    return torch.stack(outputs, dim=1), state


class CausalDepthwiseConv1d(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 4):
        super().__init__()
        if kernel_size <= 0:
            raise ValueError("kernel_size must be positive")

        self.channels = channels
        self.kernel_size = kernel_size
        self.conv = nn.Conv1d(
            channels,
            channels,
            kernel_size,
            groups=channels,
        )

    def forward(self, x: torch.Tensor, state=None):
        if x.ndim != 3 or x.shape[-1] != self.channels:
            raise ValueError("x must have shape [B, T, channels]")

        batch_size = x.shape[0]
        state_size = self.kernel_size - 1
        if state is None:
            state = x.new_zeros((batch_size, state_size, self.channels))
        elif state.shape != (batch_size, state_size, self.channels):
            raise ValueError("conv state must have shape [B, kernel_size - 1, channels]")

        history = torch.cat((state, x), dim=1)
        output = self.conv(history.transpose(1, 2)).transpose(1, 2)
        if state_size:
            new_state = history[:, -state_size:, :]
        else:
            new_state = history[:, :0, :]

        return output, new_state


class GatedDeltaNet(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_v_heads: int | None = None,
        conv_kernel_size: int = 4,
    ):
        super().__init__()
        if num_v_heads is None:
            num_v_heads = num_heads
        if num_heads <= 0 or num_v_heads <= 0:
            raise ValueError("num_heads and num_v_heads must be positive")
        if hidden_size % num_heads != 0 or hidden_size % num_v_heads != 0:
            raise ValueError("hidden_size must be divisible by both head counts")
        if num_v_heads % num_heads != 0:
            raise ValueError("num_v_heads must be divisible by num_heads")

        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.num_v_heads = num_v_heads
        self.key_head_dim = hidden_size // num_heads
        self.value_head_dim = hidden_size // num_v_heads
        self.head_groups = num_v_heads // num_heads

        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.z_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.alpha_proj = nn.Linear(hidden_size, num_v_heads, bias=False)
        self.beta_proj = nn.Linear(hidden_size, num_v_heads, bias=False)
        self.qkv_conv = CausalDepthwiseConv1d(
            3 * hidden_size,
            kernel_size=conv_kernel_size,
        )
        self.A_log = nn.Parameter(torch.zeros(num_v_heads))
        self.dt_bias = nn.Parameter(torch.zeros(num_v_heads))
        self.head_rms_norm = RMSNorm(self.value_head_dim)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor, recurrent_state=None, conv_state=None):
        if x.ndim != 3:
            raise ValueError("x must have shape [B, T, hidden_size]")

        batch_size, seq_len, hidden_size = x.shape
        if hidden_size != self.hidden_size:
            raise ValueError(f"Expected hidden size {self.hidden_size}, got {hidden_size}")

        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        z = self.z_proj(x).view(
            batch_size, seq_len, self.num_v_heads, self.value_head_dim
        )
        a = self.alpha_proj(x)
        b = self.beta_proj(x)

        qkv, new_conv_state = self.qkv_conv(
            torch.cat((q, k, v), dim=-1),
            conv_state,
        )
        q, k, v = torch.chunk(torch.nn.functional.silu(qkv), 3, dim=-1)

        q = q.view(batch_size, seq_len, self.num_heads, self.key_head_dim)
        k = k.view(batch_size, seq_len, self.num_heads, self.key_head_dim)
        v = v.view(batch_size, seq_len, self.num_v_heads, self.value_head_dim)

        if self.head_groups > 1:
            q = q.repeat_interleave(self.head_groups, dim=2)
            k = k.repeat_interleave(self.head_groups, dim=2)

        q = torch.nn.functional.normalize(q, p=2, dim=-1)
        k = torch.nn.functional.normalize(k, p=2, dim=-1)
        q = q / (self.key_head_dim ** 0.5)

        beta = torch.sigmoid(b)
        g = -torch.exp(self.A_log)[None, None, :] * torch.nn.functional.softplus(
            a + self.dt_bias[None, None, :]
        )
        alpha = torch.exp(g)

        output, recurrent_state = gated_delta_sequence_multihead(
            q,
            k,
            v,
            alpha,
            beta,
            recurrent_state,
        )
        output = self.head_rms_norm(output) * torch.nn.functional.silu(z)
        output = output.reshape(batch_size, seq_len, self.hidden_size)
        output = self.o_proj(output)

        return output, recurrent_state, new_conv_state

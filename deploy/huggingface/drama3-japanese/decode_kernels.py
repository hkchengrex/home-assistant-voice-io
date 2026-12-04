# Derived from fishaudio/fish-speech revision 541566932abbaebcb0a40e562a1f846738383f38
# (fish_speech/models/text2semantic/fish_omni/layers.py: ZeroCenteredRMSNorm,
# GatedRMSNorm and recurrent_gated_delta_rule), under the Fish Audio Community
# License (see LICENSE). Changes: each is one GPU kernel. Built with Fish Audio.
"""Fused kernels for the decode step.

A decode step runs thousands of small kernels; these replace the two most
repeated groups. Each computes what the model's module computes, in the same
order and precision, so only the rounding of the reductions can differ.
"""

from __future__ import annotations

import torch
from torch import Tensor

try:
    import triton
    import triton.language as tl
except ImportError:  # Triton ships only with the CUDA builds of torch.
    triton = None


def available(device: torch.device) -> bool:
    return triton is not None and device.type == "cuda"


if triton is not None:

    @triton.jit
    def rms_norm_kernel(x_ptr, weight_ptr, out_ptr, stride_x, dim, eps, BLOCK: tl.constexpr):
        """ZeroCenteredRMSNorm of one row: x * rsqrt(mean(x^2) + eps) * (1 + weight)."""
        row = tl.program_id(0).to(tl.int64)
        offsets = tl.arange(0, BLOCK)
        mask = offsets < dim
        x = tl.load(x_ptr + row * stride_x + offsets, mask=mask, other=0.0).to(tl.float32)
        scale = tl.rsqrt(tl.sum(x * x, axis=0) / dim + eps)
        weight = tl.load(weight_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        out = x * scale * (1.0 + weight)
        tl.store(out_ptr + row * dim + offsets, out.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def delta_step_kernel(
        qkv_ptr,
        gate_ptr,
        beta_ptr,
        decay_ptr,
        weight_ptr,
        state_ptr,
        out_ptr,
        key_heads,
        value_heads,
        eps,
        KEY_DIM: tl.constexpr,
        VALUE_DIM: tl.constexpr,
        GROUPS: tl.constexpr,
    ):
        """One token of the gated delta rule for one (row, value head), then its GatedRMSNorm.

        qkv [rows, (2 * key_heads) * KEY_DIM + value_heads * VALUE_DIM] holds the
        queries, keys and values; state [rows, value_heads, KEY_DIM, VALUE_DIM] is
        read and written once.
        """
        row = tl.program_id(0).to(tl.int64)
        head = tl.program_id(1).to(tl.int64)
        key_head = head // GROUPS
        keys = tl.arange(0, KEY_DIM)
        values = tl.arange(0, VALUE_DIM)
        width = 2 * key_heads * KEY_DIM + value_heads * VALUE_DIM
        base = qkv_ptr + row * width
        query = tl.load(base + key_head * KEY_DIM + keys).to(tl.float32)
        key = tl.load(base + (key_heads + key_head) * KEY_DIM + keys).to(tl.float32)
        value = tl.load(base + 2 * key_heads * KEY_DIM + head * VALUE_DIM + values)
        value = value.to(tl.float32)
        query = query * tl.rsqrt(tl.sum(query * query, axis=0) + 1e-6) * (KEY_DIM**-0.5)
        key = key * tl.rsqrt(tl.sum(key * key, axis=0) + 1e-6)
        beta = tl.load(beta_ptr + row * value_heads + head)
        decay = tl.load(decay_ptr + row * value_heads + head)

        slots = state_ptr + ((row * value_heads + head) * KEY_DIM + keys[:, None]) * VALUE_DIM
        slots = slots + values[None, :]
        state = tl.load(slots) * decay
        remembered = tl.sum(state * key[:, None], axis=0)
        delta = (value - remembered) * beta
        state = state + key[:, None] * delta[None, :]
        tl.store(slots, state)
        core = tl.sum(state * query[:, None], axis=0)

        # GatedRMSNorm rounds to the model dtype where the module does.
        dtype = out_ptr.dtype.element_ty
        core = core.to(dtype).to(tl.float32)
        normed = core * tl.rsqrt(tl.sum(core * core, axis=0) / VALUE_DIM + eps)
        weight = tl.load(weight_ptr + values).to(tl.float32)
        normed = (weight * normed.to(dtype).to(tl.float32)).to(dtype).to(tl.float32)
        gate = tl.load(gate_ptr + (row * value_heads + head) * VALUE_DIM + values)
        gate = gate.to(tl.float32)
        out = normed * (gate * tl.sigmoid(gate))
        tl.store(out_ptr + (row * value_heads + head) * VALUE_DIM + values, out.to(dtype))


def rms_norm(x: Tensor, weight: Tensor, eps: float, dtype: torch.dtype) -> Tensor:
    """ZeroCenteredRMSNorm.forward over the last dimension, stored as ``dtype``."""
    dim = x.shape[-1]
    rows = x.reshape(-1, dim)
    if rows.stride(1) != 1:
        rows = rows.contiguous()
    out = torch.empty((rows.shape[0], dim), dtype=dtype, device=x.device)
    block = triton.next_power_of_2(dim)
    rms_norm_kernel[(rows.shape[0],)](
        rows, weight, out, rows.stride(0), dim, eps, BLOCK=block,
        num_warps=4 if block >= 1024 else 1,
    )
    return out.view(x.shape)


def delta_step(
    qkv: Tensor,
    gate: Tensor,
    beta: Tensor,
    decay: Tensor,
    weight: Tensor,
    state: Tensor,
    eps: float,
    key_heads: int,
) -> Tensor:
    """Advance ``state`` by one token and return the normed, gated output [rows, values].

    qkv and gate are contiguous rows in the model dtype; beta and decay (already
    exponentiated) are float32 [rows, value_heads]; state is float32
    [rows, value_heads, key_dim, value_dim] and is updated in place.
    """
    rows, value_heads, key_dim, value_dim = state.shape
    out = torch.empty((rows, value_heads * value_dim), dtype=gate.dtype, device=gate.device)
    delta_step_kernel[(rows, value_heads)](
        qkv, gate, beta, decay, weight, state, out, key_heads, value_heads, eps,
        KEY_DIM=key_dim, VALUE_DIM=value_dim, GROUPS=value_heads // key_heads,
    )
    return out

# Derived from fishaudio/fish-speech revision 541566932abbaebcb0a40e562a1f846738383f38
# (fish_speech/models/text2semantic/fish_omni: generate.py, layers.py, tower.py), under
# the Fish Audio Community License (see LICENSE). Changes: every row of a batch has its
# own position, caches and seed, so several lines decode in one step; the rows of the
# prompt that all lines share are prefilled once. Built with Fish Audio.
"""Batched Drama 3 decoding.

The model's own forward passes decode one sequence. This module reads the same
weights and computes the same function for ``b`` sequences at once:

* The prompt rows every line shares (system turn, references) are prefilled once
  and copied to the other rows; they are kept for the next request with the same
  references.
* The remaining prompt rows differ in length, so they are right-padded. Padding
  never reaches a real row: attention is causal, padded cache slots are written
  again before they are attended, and the delta-rule state skips padded steps.
* One decode step (lm_head -> codebook tower -> backbone) runs for all rows, each
  at its own position, as a CUDA graph per (batch size, attended cache length).
  A request's first step runs eagerly and is then recorded, so capturing costs
  no extra steps.
* A row with nothing left to decode (its line ended, or it only fills the batch
  bucket) follows a line that is still decoding, so the two pick the same
  experts and the step reads those weights once.

Sampling noise is a pure function of (line seed, step, draw), so a line's take
does not depend on which other lines share its batch.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

import decode_kernels
import torch
import torch.nn.functional as F
from fish_speech.models.text2semantic.fish_omni import tower as tower_module
from fish_speech.models.text2semantic.fish_omni.layers import (
    chunk_gated_delta_rule,
    grouped_attention,
    recurrent_gated_delta_rule,
)
from torch import Tensor

BATCH_BUCKETS = (1, 4, 8, 16)
KV_BUCKETS = (1024, 2048, 4096, 8192)
# Cache slots (one per row of a sequence) shared by the lines of a batch: 16 lines
# of up to 1024 rows, 8 of 2048, 4 of 4096, or 1 of 8192. One slot holds about
# 47 KB of keys and values, and the GPU has about 5 GB to spare beside the model.
SLOT_BUDGET = 16384
PREFILL_CHUNK_ROWS = 512
# Sampling only ever keeps the top_k highest-ranked tokens, so the draw is made
# among this many; callers must keep top_k at or below it.
MAX_TOP_K = 100
# Quiet endings (generate's end_check): EOS ends a line once the power of its last
# 2 frames (93 ms) is this far below its loudest recent frame, and a line waits
# at most this many frames (0.74 s) past its first EOS for such an ending.
QUIET_TAIL_DB = -40.0
END_PATIENCE_FRAMES = 16

_MASK64 = (1 << 64) - 1


def _int64(value: int) -> int:
    value &= _MASK64
    return value - (1 << 64) if value >= 1 << 63 else value


_SEED_STRIDE = _int64(0x9E3779B97F4A7C15)
_MIX_1 = _int64(0xBF58476D1CE4E5B9)
_MIX_2 = _int64(0x94D049BB133111EB)


def exponential_noise(seeds: Tensor, step: Tensor, index: Tensor) -> Tensor:
    """Exp(1) noise [rows, len(index)]: a pure function of (seed, step, index).

    A splitmix64 finalizer over a per-row counter; ``step`` is a 0-dim int64
    tensor and ``index`` enumerates the draws of one step.
    """
    z = seeds[:, None] * _SEED_STRIDE + (step * index.numel() + index)
    z = (z ^ ((z >> 30) & ((1 << 34) - 1))) * _MIX_1
    z = (z ^ ((z >> 27) & ((1 << 37) - 1))) * _MIX_2
    z = z ^ ((z >> 31) & ((1 << 33) - 1))
    uniform = (((z >> 40) & 0xFFFFFF).float() + 0.5) * 2.0**-24
    return -uniform.log()


def pick(
    logits: Tensor,
    noise: Tensor,
    temperature: float | Tensor,
    top_k: int | Tensor,
    top_p: float | Tensor,
) -> Tensor:
    """One id per row, distributed like ``tower.sample_top_k_top_p``.

    Only the top_k highest-ranked tokens can be drawn, so this ranks MAX_TOP_K
    of them instead of sorting the vocabulary. ``noise`` is Exp(1), one value
    per rank.
    """
    scaled = logits.float() / temperature
    top, ids = scaled.topk(min(MAX_TOP_K, scaled.shape[-1]), dim=-1)
    probabilities = (top - scaled.logsumexp(-1, keepdim=True)).exp()
    ranks = torch.arange(top.shape[-1], device=top.device)
    dropped = (probabilities.cumsum(-1) > top_p) | (ranks >= top_k)
    dropped[..., 0] = False
    kept = probabilities.masked_fill(dropped, 0.0)
    choice = (kept / noise[..., : top.shape[-1]]).argmax(-1, keepdim=True)
    return ids.gather(-1, choice).squeeze(-1)


def shared_prefix_rows(prompts: list[Tensor]) -> int:
    """Leading prompt rows that are equal in every prompt."""
    shortest = min(len(prompt) for prompt in prompts)
    same = torch.ones(shortest, dtype=torch.bool)
    for prompt in prompts[1:]:
        same &= (prompt[:shortest] == prompts[0][:shortest]).all(-1)
    different = (~same).nonzero()
    return int(different[0]) if len(different) else shortest


@dataclass
class Span:
    """Geometry of the rows of one forward pass, for one stack of attention layers."""

    positions: Tensor  # [b, T]
    kv_len: int  # attended cache prefix
    mask: Tensor  # [b, 1, T, kv_len]: cache slots at or before each row
    cos: Tensor
    sin: Tensor


class BatchedDrama3:
    """Decode up to ``max(batch_buckets)`` Drama 3 sequences together.

    Owns its caches; the wrapped model's modules are only read. The key / value
    caches are one block of ``slot_budget`` slots per layer, laid out as fewer
    long lines or more short ones (see ``capacity``).
    """

    def __init__(
        self,
        model,
        *,
        batch_buckets: tuple[int, ...] = BATCH_BUCKETS,
        kv_buckets: tuple[int, ...] = KV_BUCKETS,
        slot_budget: int = SLOT_BUDGET,
        fused: bool | None = None,
    ) -> None:
        backbone, tower = model.backbone, model.audio_decoder
        devices = {p.device for p in backbone.parameters()} | {tower.device}
        if len(devices) != 1:
            raise ValueError("batched decoding needs the whole model on one device")
        self.model, self.backbone, self.tower = model, backbone, tower
        self.device = tower.device
        # Whether norms and delta-rule steps run as the kernels of decode_kernels.
        self.fused = decode_kernels.available(self.device) if fused is None else fused
        self.batch_buckets = tuple(sorted(batch_buckets))
        self.kv_buckets = tuple(sorted(kv_buckets))
        self.max_batch, self.slot_budget = self.batch_buckets[-1], slot_budget
        if self.capacity(self.max_batch) is None:
            raise ValueError("the slot budget is too small for the largest batch")
        text, audio = model.config.text, model.config.audio_decoder
        device, dtype, rows = self.device, backbone.dtype, self.max_batch

        def kv_cache(heads: int, head_dim: int) -> Tensor:
            return torch.zeros(slot_budget * heads * head_dim, dtype=dtype, device=device)

        self.layers = list(backbone.model.layers)
        # Flat storage; attention_k and the like are views of it for one layout.
        self.attention_storage: dict[int, tuple[Tensor, Tensor]] = {}
        self.attention_k: dict[int, Tensor] = {}
        self.attention_v: dict[int, Tensor] = {}
        self.conv_state: dict[int, Tensor] = {}
        self.delta_state: dict[int, Tensor] = {}
        for index, layer in enumerate(self.layers):
            if layer.layer_type == "full_attention":
                heads, head_dim = text.num_key_value_heads, text.head_dim
                self.attention_storage[index] = (
                    kv_cache(heads, head_dim),
                    kv_cache(heads, head_dim),
                )
            else:
                net = layer.linear_attn
                self.conv_state[index] = torch.zeros(
                    (rows, net.conv_dim, net.conv_kernel_size - 1),
                    dtype=dtype,
                    device=device,
                )
                self.delta_state[index] = torch.zeros(
                    (rows, net.num_v_heads, net.head_k_dim, net.head_v_dim),
                    dtype=torch.float32,
                    device=device,
                )
        self.tower_layers = [*tower.shared_layers, *tower.residual_layers]
        self.tower_storage = [
            (
                kv_cache(audio.n_local_heads, audio.head_dim),
                kv_cache(audio.n_local_heads, audio.head_dim),
            )
            for _ in self.tower_layers
        ]
        self.tower_k: list[Tensor] = []
        self.tower_v: list[Tensor] = []
        self.layout_capacity = 0

        exponents = torch.arange(
            0, text.rotary_dim, 2, dtype=torch.float32, device=device
        )
        self.frequencies = 1.0 / (text.rope_theta ** (exponents / text.rotary_dim))
        exponents = torch.arange(
            0, audio.rotary_dim, 2, dtype=torch.float32, device=device
        )
        self.tower_frequencies = audio.rope_base ** (-exponents / audio.rotary_dim)

        # The main token is drawn over eos and the semantic band only, so the
        # head is evaluated on those rows instead of the whole vocabulary.
        eos = torch.tensor([tower.eos_id], device=device)
        band = torch.arange(tower.semantic_begin, tower.semantic_end + 1, device=device)
        self.candidates = torch.cat((eos, band)).sort().values
        self.head_weight = backbone.lm_head.weight[self.candidates].contiguous()

        # Decode state, read and advanced by step().
        width = 1 + audio.num_codebooks
        self.width = width
        self.hidden = torch.zeros((rows, text.hidden_size), dtype=dtype, device=device)
        self.position = torch.zeros(rows, dtype=torch.long, device=device)
        self.frame = torch.zeros((rows, width), dtype=torch.long, device=device)
        self.history = torch.full(
            (rows, tower_module.RAS_WINDOW_FRAMES), -1, dtype=torch.long, device=device
        )
        self.seed = torch.zeros(rows, dtype=torch.long, device=device)
        self.step_index = torch.zeros((), dtype=torch.long, device=device)
        self.temperature = torch.ones((), dtype=torch.float32, device=device)
        self.top_k = torch.ones((), dtype=torch.long, device=device)
        self.top_p = torch.ones((), dtype=torch.float32, device=device)
        self.sampled = torch.zeros_like(self.frame)
        self.finite = torch.ones(rows, dtype=torch.bool, device=device)
        # Whether a row drew EOS this step, and whether it then continues with the
        # frame it would have drawn without EOS instead (see generate's end_check).
        self.wants_end = torch.zeros(rows, dtype=torch.bool, device=device)
        self.continue_past_eos = torch.zeros((), dtype=torch.bool, device=device)
        self.eos_candidate = self.candidates == tower.eos_id
        self.noise_index = torch.arange(width * MAX_TOP_K, device=device)

        self.use_graphs = device.type == "cuda"
        self.graphs: dict[tuple[int, int], torch.cuda.CUDAGraph] = {}
        self.pool = torch.cuda.graph_pool_handle() if self.use_graphs else None
        # The shared prompt rows held in the caches, and the delta-rule state after them.
        self.prefix: Tensor | None = None
        self.prefix_state: list[tuple[Tensor, Tensor]] = []

    # Cache layout -------------------------------------------------------------

    def capacity(self, batch: int) -> int | None:
        """Rows each line of a batch of this size can hold (prompt plus frames)."""
        fitting = [size for size in self.kv_buckets if size * batch <= self.slot_budget]
        return max(fitting) if fitting else None

    def lines_for(self, rows: int) -> int:
        """Most lines that can decode together when each needs this many rows."""
        fitting = [
            batch for batch in self.batch_buckets if (self.capacity(batch) or 0) >= rows
        ]
        if not fitting:
            raise ValueError(
                f"a line needs {rows} rows (prompt plus frames) but at most "
                f"{self.capacity(self.batch_buckets[0])} fit; use shorter references "
                "or fewer frames"
            )
        return max(fitting)

    def lay_out(self, capacity: int) -> None:
        """View the cache storage as lines of ``capacity`` slots."""
        if capacity == self.layout_capacity:
            return
        lines = self.slot_budget // capacity

        text, audio = self.model.config.text, self.model.config.audio_decoder

        def shaped(storage: Tensor, heads: int, head_dim: int) -> Tensor:
            return storage.view(lines, heads, capacity, head_dim)

        heads, head_dim = text.num_key_value_heads, text.head_dim
        self.attention_k = {
            index: shaped(k, heads, head_dim)
            for index, (k, _) in self.attention_storage.items()
        }
        self.attention_v = {
            index: shaped(v, heads, head_dim)
            for index, (_, v) in self.attention_storage.items()
        }
        heads, head_dim = audio.n_local_heads, audio.head_dim
        self.tower_k = [shaped(k, heads, head_dim) for k, _ in self.tower_storage]
        self.tower_v = [shaped(v, heads, head_dim) for _, v in self.tower_storage]
        self.layout_capacity = capacity
        self.prefix = None  # held under the previous layout

    # Geometry -----------------------------------------------------------------

    def mask(self, positions: Tensor, kv_len: int) -> Tensor:
        slots = torch.arange(kv_len, device=positions.device)
        return (slots <= positions[:, :, None])[:, None]

    def backbone_span(self, positions: Tensor, kv_len: int) -> Span:
        angles = positions.float()[..., None] * self.frequencies
        angles = torch.cat((angles, angles), dim=-1)[:, :, None]
        return Span(
            positions, kv_len, self.mask(positions, kv_len), angles.cos(), angles.sin()
        )

    def tower_span(self, positions: Tensor, kv_len: int) -> Span:
        angles = (positions.float()[..., None] * self.tower_frequencies)[:, :, None]
        return Span(
            positions, kv_len, self.mask(positions, kv_len), angles.cos(), angles.sin()
        )

    @staticmethod
    def attend(
        query: Tensor,
        key: Tensor,
        value: Tensor,
        k_cache: Tensor,
        v_cache: Tensor,
        span: Span,
        scale: float | None,
    ) -> Tensor:
        """Write the rows' keys / values at their positions, then attend the cache.

        query [b, T, heads, d], key / value [b, T, kv_heads, d] -> [b, T, heads * d].
        """
        batch, length, heads, head_dim = query.shape
        query, key, value = (t.transpose(1, 2) for t in (query, key, value))
        slots = span.positions[:, None, :, None].expand_as(key)
        k_cache[:batch].scatter_(2, slots, key)
        v_cache[:batch].scatter_(2, slots, value)
        out = grouped_attention(
            query,
            k_cache[:batch, :, : span.kv_len],
            v_cache[:batch, :, : span.kv_len],
            span.mask,
            scale=scale,
        )
        return out.transpose(1, 2).reshape(batch, length, heads * head_dim)

    # Backbone -----------------------------------------------------------------

    def norm(self, module, x: Tensor, dtype: torch.dtype | None = None) -> Tensor:
        """A ZeroCenteredRMSNorm module applied to x, as ``dtype`` (default: x's)."""
        dtype = dtype or x.dtype
        if self.fused:
            return decode_kernels.rms_norm(x, module.weight, module.eps, dtype)
        return module(x).to(dtype)

    def full_attention(self, index: int, attention, x: Tensor, span: Span) -> Tensor:
        batch, length, _ = x.shape
        heads, kv_heads = attention.num_heads, attention.num_kv_heads
        head_dim = attention.head_dim
        query, gate = (
            attention.q_proj(x).view(batch, length, heads, 2 * head_dim).chunk(2, -1)
        )
        gate = gate.reshape(batch, length, heads * head_dim)
        key = attention.k_proj(x).view(batch, length, kv_heads, head_dim)
        value = attention.v_proj(x).view(batch, length, kv_heads, head_dim)

        def rotate(t: Tensor) -> Tensor:
            width = span.cos.shape[-1]
            rotary, rest = t[..., :width].float(), t[..., width:]
            first, second = rotary.chunk(2, dim=-1)
            turned = torch.cat((-second, first), dim=-1)
            out = rotary * span.cos + turned * span.sin
            return torch.cat((out.to(t.dtype), rest), dim=-1)

        attended = self.attend(
            rotate(self.norm(attention.q_norm, query)),
            rotate(self.norm(attention.k_norm, key)),
            value,
            self.attention_k[index],
            self.attention_v[index],
            span,
            head_dim**-0.5,
        )
        return attention.o_proj(attended * torch.sigmoid(gate))

    def delta_net(
        self, index: int, net, x: Tensor, valid: Tensor | None, lengths: Tensor | None
    ) -> Tensor:
        """GatedDeltaNet.forward continuing each row's state.

        valid [b, T] marks real rows of a right-padded batch and lengths [b] counts
        them: padded steps neither decay nor update the state (beta = decay = 0,
        which is how the chunked rule pads itself), and the convolution history
        is taken at each row's own end.
        """
        batch, length, _ = x.shape
        conv_state, state = self.conv_state[index], self.delta_state[index]
        history = net.conv_kernel_size - 1
        mixed = net.in_proj_qkv(x).transpose(1, 2)
        padded = torch.cat((conv_state[:batch].to(mixed.dtype), mixed), dim=-1)
        if lengths is None:
            conv_state[:batch].copy_(padded[..., -history:])
        else:
            ends = lengths[:, None] + torch.arange(history, device=x.device)
            ends = ends[:, None, :].expand(-1, net.conv_dim, -1)
            conv_state[:batch].copy_(padded.gather(2, ends))
        mixed = F.silu(F.conv1d(padded, net.conv1d.weight, groups=net.conv_dim))
        z = net.in_proj_z(x).reshape(batch, length, net.num_v_heads, net.head_v_dim)
        beta = torch.sigmoid(net.in_proj_b(x).float())
        decay = -net.A_log.float().exp() * F.softplus(
            net.in_proj_a(x).float() + net.dt_bias.float()
        )
        if valid is not None:
            beta = beta * valid[..., None]
            decay = decay * valid[..., None]
        if length == 1 and self.fused:
            # One kernel reads and writes the state once (decode_kernels).
            core = decode_kernels.delta_step(
                mixed.reshape(batch, -1),
                z.reshape(batch, -1),
                beta.reshape(batch, -1),
                decay.exp().reshape(batch, -1),
                net.norm.weight,
                state[:batch],
                net.norm.eps,
                net.num_k_heads,
            )
            return net.out_proj(core[:, None])
        query, key, value = mixed.transpose(1, 2).split(
            [net.key_dim, net.key_dim, net.value_dim], dim=-1
        )
        query = query.reshape(batch, length, net.num_k_heads, net.head_k_dim)
        key = key.reshape(batch, length, net.num_k_heads, net.head_k_dim)
        value = value.reshape(batch, length, net.num_v_heads, net.head_v_dim)
        groups = net.num_v_heads // net.num_k_heads
        if groups > 1:
            query = query.repeat_interleave(groups, dim=2)
            key = key.repeat_interleave(groups, dim=2)
        rule = recurrent_gated_delta_rule if length == 1 else chunk_gated_delta_rule
        core, final_state = rule(query, key, value, decay, beta, state[:batch])
        state[:batch].copy_(final_state)
        core = net.norm(
            core.reshape(-1, net.head_v_dim), z.reshape(-1, net.head_v_dim)
        ).reshape(batch, length, net.value_dim)
        return net.out_proj(core)

    def backbone_rows(
        self,
        embeddings: Tensor,
        span: Span,
        valid: Tensor | None = None,
        lengths: Tensor | None = None,
    ) -> Tensor:
        """Final-norm hidden states [b, T, H] of rows continuing the cached sequences."""
        hidden = embeddings.to(self.backbone.residual_dtype)
        for index, layer in enumerate(self.layers):
            dtype = layer.input_layernorm.weight.dtype
            normed = self.norm(layer.input_layernorm, hidden, dtype)
            if layer.layer_type == "full_attention":
                mixed = self.full_attention(index, layer.self_attn, normed, span)
            else:
                mixed = self.delta_net(index, layer.linear_attn, normed, valid, lengths)
            hidden = hidden + mixed
            hidden = hidden + layer.mlp(
                self.norm(layer.post_attention_layernorm, hidden, dtype)
            )
        return self.norm(self.backbone.model.norm, hidden, self.backbone.dtype)

    def embed(self, frames: Tensor) -> Tensor:
        """Backbone input embeddings [b, T, H] of frame rows [b, T, width]."""
        flat = frames.reshape(-1, frames.shape[-1])
        embeddings = self.tower.embed_backbone(flat, self.backbone.embed(flat[:, 0]))
        return embeddings.view(*frames.shape[:-1], -1)

    # Codebook tower -----------------------------------------------------------

    def tower_attention(self, index: int, attention, x: Tensor, span: Span) -> Tensor:
        cfg = attention.config
        batch, length, _ = x.shape
        q_width, kv_width = cfg.n_head * cfg.head_dim, cfg.n_local_heads * cfg.head_dim
        query, gate, key, value = attention.wqkv(x).split(
            (q_width, q_width, kv_width, kv_width), -1
        )
        width = cfg.rotary_dim

        def rotate(t: Tensor) -> Tensor:
            even, odd = t[..., :width:2].float(), t[..., 1:width:2].float()
            turned = torch.stack(
                (even * span.cos - odd * span.sin, odd * span.cos + even * span.sin),
                dim=-1,
            )
            return torch.cat((turned.flatten(-2).to(t.dtype), t[..., width:]), dim=-1)

        query = query.reshape(batch, length, cfg.n_head, cfg.head_dim)
        key = key.reshape(batch, length, cfg.n_local_heads, cfg.head_dim)
        attended = self.attend(
            rotate(self.norm(attention.q_norm, query)),
            rotate(self.norm(attention.k_norm, key)),
            value.reshape(batch, length, cfg.n_local_heads, cfg.head_dim),
            self.tower_k[index],
            self.tower_v[index],
            span,
            None,
        )
        return attention.wo(attended * gate.sigmoid())

    def tower_layer(
        self,
        index: int,
        hidden: Tensor,
        codes: Tensor,
        semantic: Tensor,
        span: Span,
        shared_input: Tensor | None = None,
    ) -> Tensor:
        """TowerLayer.forward on [b, T] rows."""
        layer = self.tower_layers[index]
        embedding = layer.semantic_embedding if layer.shared else layer.codebook_embedding
        codes = codes.clamp(0, embedding.num_embeddings - 1)
        e = torch.where(semantic[..., None], embedding(codes), 0.0)
        if shared_input is not None:
            e = e + shared_input
        mixed = layer.eh_proj(
            torch.cat((self.norm(layer.enorm, e), self.norm(layer.hnorm, hidden)), dim=-1)
        )
        block = layer.transformer_layer
        dtype = block.attention.wqkv.weight.dtype
        residual = mixed.float() if dtype == torch.float16 else mixed
        residual = residual + self.tower_attention(
            index, block.attention, self.norm(block.attention_norm, residual, dtype), span
        )
        residual = residual + block.feed_forward(
            self.norm(block.ffn_norm, residual, dtype)
        )
        return self.norm(layer.final_layernorm, residual, mixed.dtype)

    def tower_shared(
        self, hidden: Tensor, c0: Tensor, semantic: Tensor, frames: Tensor, span: Span
    ) -> Tensor:
        tower, cfg = self.tower, self.tower.config
        flat = frames.reshape(-1, frames.shape[-1])
        # The first shared layer also sees the codes the backbone did not.
        unseen = tower.embedding_sum(
            flat, 1 + cfg.vq_backbone_codebooks, cfg.num_codebooks
        ).view(*frames.shape[:-1], -1)
        unseen = torch.where(tower.is_semantic(frames[..., 0])[..., None], unseen, 0.0)
        for index in range(len(tower.shared_layers)):
            hidden = self.tower_layer(
                index, hidden, c0, semantic, span, unseen if index == 0 else None
            )
        return hidden

    def tower_prefill(
        self, hidden: Tensor, frames: Tensor, next_frames: Tensor, span: Span
    ) -> None:
        """Teacher-force the tower caches; each row is labelled with its next frame."""
        semantic = self.tower.is_semantic(next_frames[..., 0])
        hidden = self.tower_shared(hidden, next_frames[..., 1], semantic, frames, span)
        shared = len(self.tower.shared_layers)
        for index in range(len(self.tower.residual_layers)):
            hidden = self.tower_layer(
                shared + index, hidden, next_frames[..., index + 1], semantic, span
            )

    # Decode step --------------------------------------------------------------

    def step(self, batch: int, kv_len: int) -> None:
        """Sample the next frame of every row and run the backbone on it.

        Reads and advances hidden / position / frame / history / step_index;
        leaves the frames in ``sampled``, whether the logits were finite in
        ``finite`` and whether each row drew EOS in ``wants_end``. With
        ``continue_past_eos`` set, a row that drew EOS goes on with the frame it
        would have drawn without EOS (same noise), so its line can still end later.
        """
        tower = self.tower
        hidden, position = self.hidden[:batch], self.position[:batch]
        frame, history = self.frame[:batch], self.history[:batch]
        temperature, top_k, top_p = self.temperature, self.top_k, self.top_p
        noise = exponential_noise(self.seed[:batch], self.step_index, self.noise_index)
        noise = noise.view(batch, self.width, MAX_TOP_K)

        logits = F.linear(hidden, self.head_weight)
        self.finite[:batch].copy_(torch.isfinite(logits).all(-1))

        def draw(logits: Tensor) -> Tensor:
            first = self.candidates[pick(logits, noise[:, 0], temperature, top_k, top_p)]
            retry = self.candidates[
                pick(
                    logits,
                    noise[:, 1],
                    max(tower_module.RAS_TEMPERATURE, tower_module.MIN_TEMPERATURE),
                    tower_module.RAS_TOP_K,
                    tower_module.RAS_TOP_P,
                )
            ]
            # Repetition-aware sampling, as in tower.decode_step: only audio tokens
            # that repeat one of the last main tokens are redrawn.
            repeated = (history == first[:, None]).any(-1) & tower.is_semantic(first)
            return torch.where(repeated, retry, first)

        main = draw(logits)
        wants_end = ~tower.is_semantic(main)
        self.wants_end[:batch].copy_(wants_end)
        without_eos = draw(logits.masked_fill(self.eos_candidate, float("-inf")))
        main = torch.where(wants_end & self.continue_past_eos, without_eos, main)
        c0 = (main - tower.semantic_begin).clamp(0, tower.config.vocab_size - 1)
        semantic = tower.is_semantic(main)[:, None]

        span = self.tower_span(position[:, None], kv_len)
        state = self.tower_shared(
            hidden[:, None], c0[:, None], semantic, frame[:, None], span
        )
        codes = [c0]
        shared = len(tower.shared_layers)
        for index, head in enumerate(tower.codebook_heads):
            state = self.tower_layer(
                shared + index, state, codes[-1][:, None], semantic, span
            )
            codes.append(
                pick(head(state[:, 0]), noise[:, 2 + index], temperature, top_k, top_p)
            )
        sampled = torch.stack((main, *codes), dim=-1)

        span = self.backbone_span(position[:, None] + 1, kv_len)
        next_hidden = self.backbone_rows(self.embed(sampled[:, None]), span)
        self.sampled[:batch].copy_(sampled)
        hidden.copy_(next_hidden[:, 0])
        frame.copy_(sampled)
        history.copy_(torch.cat((history[:, 1:], main[:, None]), dim=1))
        position.add_(1)
        self.step_index.add_(1)

    def capture(self, batch: int, kv_len: int) -> None:
        """Record step() for this shape, after an eager step() of the same shape.

        Recording runs nothing on the GPU, so the decode state is left as it is.
        """
        with torch.cuda.device(self.device):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=self.pool):
                self.step(batch, kv_len)
        self.graphs[(batch, kv_len)] = graph

    def follow(self, leader: int, rows: list[int]) -> None:
        """Make ``rows`` exact copies of row ``leader`` from here on."""
        slots = int(self.position[leader]) + 1
        index = torch.tensor(rows, device=self.device)
        for cache in (
            *self.attention_k.values(),
            *self.attention_v.values(),
            *self.tower_k,
            *self.tower_v,
        ):
            cache[index, :, :slots] = cache[leader, :, :slots].clone()
        for state in (
            *self.conv_state.values(),
            *self.delta_state.values(),
            self.hidden,
            self.position,
            self.frame,
            self.history,
            self.seed,
        ):
            state[index] = state[leader].clone()

    # Requests -----------------------------------------------------------------

    def bucket(self, slots: int) -> int:
        """Smallest attended cache length covering this many slots."""
        return next(size for size in self.kv_buckets if size >= slots)

    def synchronize(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def prefill_prefix(self, prefix: Tensor) -> bool:
        """Hold prefix[:-1] in row 0's caches (prefix[-1] labels the last tower row).

        Returns whether the caches already held it.
        """
        rows = len(prefix) - 1
        gated = [index for index in range(len(self.layers)) if index in self.conv_state]
        if self.prefix is not None and torch.equal(self.prefix, prefix):
            return True
        self.prefix = None
        for index in gated:
            self.conv_state[index][:1].zero_()
            self.delta_state[index][:1].zero_()
        frames = prefix.to(self.device)[None]
        positions = torch.arange(rows, device=self.device)[None]
        for start in range(0, rows, PREFILL_CHUNK_ROWS):
            end = min(start + PREFILL_CHUNK_ROWS, rows)
            chunk = frames[:, start:end]
            hidden = self.backbone_rows(
                self.embed(chunk), self.backbone_span(positions[:, start:end], end)
            )
            self.tower_prefill(
                hidden,
                chunk,
                frames[:, start + 1 : end + 1],
                self.tower_span(positions[:, start:end], end),
            )
        self.prefix_state = [
            (self.conv_state[index][:1].clone(), self.delta_state[index][:1].clone())
            for index in gated
        ]
        self.prefix = prefix.clone()
        return False

    def share_prefix(self, batch: int, rows: int) -> None:
        """Give every row of the batch row 0's prefix caches and state."""
        gated = [index for index in range(len(self.layers)) if index in self.conv_state]
        for index, (conv, state) in zip(gated, self.prefix_state):
            self.conv_state[index][:batch].copy_(conv)
            self.delta_state[index][:batch].copy_(state)
        caches = [
            *self.attention_k.values(),
            *self.attention_v.values(),
            *self.tower_k,
            *self.tower_v,
        ]
        if batch > 1:
            for cache in caches:
                cache[1:batch, :, :rows].copy_(cache[:1, :, :rows])

    @torch.inference_mode()
    def generate(
        self,
        prompts: list[Tensor],
        seeds: list[int],
        *,
        max_new_tokens: int,
        temperature: float,
        top_k: int,
        top_p: float,
        prefix_rows: int | None = None,
        end_check: Callable[[list[Tensor]], list[float]] | None = None,
        quiet_db: float = QUIET_TAIL_DB,
        end_patience: int = END_PATIENCE_FRAMES,
    ) -> tuple[list[tuple[Tensor, str]], dict]:
        """Sample frames after each prompt.

        prompts are CPU int64 rows [rows_i, 1 + codebooks] from build_drama3_prompt.
        prefix_rows caps the shared prefix at the rows that do not depend on the
        line (system turn and references), so the next request can reuse it.
        Returns, per prompt, CPU frames [frames_i, 1 + codebooks] without EOS and
        the finish reason ("eos" or "length"), plus a timing profile whose
        ``endings`` give each line's first EOS frame and ending tail level.

        Without ``end_check`` a line ends at its first EOS. With it, a line ends
        only once its voice has gone quiet: ``end_check(takes)`` gets the frames
        [frames_i, 1 + codebooks] each line would keep if it ended here and
        returns how loud each one's end is, in dB (see QUIET_TAIL_DB). EOS drawn
        while that is above ``quiet_db`` is passed over and the line goes on as
        if EOS had not been drawn. A line that finds no quiet ending within
        ``end_patience`` frames of its first EOS (or before the frame limit)
        ends at the quietest EOS it drew. A line draws the same frames up to its
        first EOS either way, except that lines decoding longer can move bfloat16
        rounding in the others.
        """
        count = len(prompts)
        if not 1 <= count <= self.max_batch or len(seeds) != count:
            raise ValueError(f"a batch holds 1 to {self.max_batch} prompts, each with a seed")
        if not 1 <= top_k <= MAX_TOP_K:
            raise ValueError(f"top_k must be between 1 and {MAX_TOP_K}")
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be at least 1")
        longest = max(len(prompt) for prompt in prompts)
        batch = next(size for size in self.batch_buckets if size >= count)
        if longest + max_new_tokens > self.capacity(batch):
            raise ValueError(
                f"the prompt ({longest} rows) plus {max_new_tokens} frames exceeds the "
                f"{self.capacity(batch)} rows a line has in a batch of {batch}"
            )
        # Unused rows of the bucket copy the first line and are ignored.
        prompts = [*prompts, *[prompts[0]] * (batch - count)]
        seeds = [*seeds, *[seeds[0]] * (batch - count)]
        device = self.device
        profile = {"batch": batch, "captured_graphs": 0, "capture_seconds": 0.0}

        self.synchronize()
        started = time.perf_counter()
        self.lay_out(self.capacity(batch))
        # The last common row stays in the per-line part: every line then has a
        # row there, and the row labelling the prefix's last tower row is common.
        shared = shared_prefix_rows(prompts) - 1
        if prefix_rows is not None:
            shared = min(shared, prefix_rows)
        if shared < 1:
            raise ValueError("prompts must share their first row")
        profile["prefix_rows"] = shared
        profile["prefix_cached"] = self.prefill_prefix(prompts[0][: shared + 1])
        self.share_prefix(batch, shared)
        self.synchronize()
        profile["prefix_seconds"] = time.perf_counter() - started

        started = time.perf_counter()
        lengths = torch.tensor([len(prompt) - shared for prompt in prompts], device=device)
        tail = int(lengths.max())
        frames = torch.stack(
            [
                torch.cat((p[shared:], p[-1:].expand(tail - (len(p) - shared), -1)))
                for p in prompts
            ]
        ).to(device)
        positions = (shared + torch.arange(tail, device=device)).expand(batch, -1)
        valid = torch.arange(tail, device=device) < lengths[:, None]
        hidden = self.backbone_rows(
            self.embed(frames),
            self.backbone_span(positions, shared + tail),
            valid,
            lengths,
        )
        if tail > 1:
            # Padded rows write tower slots at or after their line's last prompt
            # row; decoding writes those again before attending them.
            self.tower_prefill(
                hidden[:, :-1],
                frames[:, :-1],
                frames[:, 1:],
                self.tower_span(positions[:, :-1], shared + tail - 1),
            )
        last = lengths - 1
        self.hidden[:batch].copy_(hidden[torch.arange(batch, device=device), last])
        self.position[:batch].copy_(shared + last)
        self.frame[:batch].copy_(torch.stack([p[-1] for p in prompts]).to(device))
        window = tower_module.RAS_WINDOW_FRAMES
        history = torch.full((batch, window), -1, dtype=torch.long)
        for row, prompt in enumerate(prompts):
            recent = prompt[-window:, 0]
            history[row, window - len(recent) :] = recent
        self.history[:batch].copy_(history.to(device))
        self.seed[:batch].copy_(torch.tensor(seeds, dtype=torch.long).to(device))
        self.step_index.zero_()
        self.temperature.fill_(max(temperature, tower_module.MIN_TEMPERATURE))
        self.top_k.fill_(top_k)
        self.top_p.fill_(top_p)
        self.synchronize()
        profile["tail_rows"] = tail
        profile["tail_seconds"] = time.perf_counter() - started

        started = time.perf_counter()
        self.continue_past_eos.fill_(end_check is not None)
        produced: list[int | None] = [None] * count
        # Quiet endings: the step a line first drew EOS, and its quietest ending so
        # far as (tail level, step).
        first_end: list[int | None] = [None] * count
        best_end: list[tuple[float, int] | None] = [None] * count
        end_level: list[float | None] = [None] * count
        profile.update(end_checks=0, end_check_seconds=0.0)
        # The line each row decodes: its own, or the one it copies.
        leader = [*range(count), *[0] * (batch - count)]
        taken = torch.empty(
            (batch, max_new_tokens, self.width), dtype=torch.long, device=device
        )
        steps = 0
        for step in range(max_new_tokens):
            # Step s touches cache slots up to longest + s.
            kv_len = self.bucket(longest + step + 1)
            graph = self.graphs.get((batch, kv_len))
            if graph is not None:
                graph.replay()
            else:
                self.step(batch, kv_len)
                if self.use_graphs:
                    # That step also was the warm-up a recording needs.
                    self.synchronize()
                    capture_started = time.perf_counter()
                    self.capture(batch, kv_len)
                    profile["captured_graphs"] += 1
                    profile["capture_seconds"] += time.perf_counter() - capture_started
            taken[:, step] = self.sampled[:batch]
            steps = step + 1
            status = torch.cat((self.wants_end[:batch], self.finite[:batch])).tolist()
            ended = False
            asking = []
            for row in range(count):
                if produced[row] is not None:
                    continue
                if not status[batch + row]:
                    raise FloatingPointError(
                        "non-finite logits; refusing to sample invalid audio"
                    )
                if status[row]:
                    if end_check is None:
                        produced[row] = first_end[row] = step
                        ended = True
                    else:
                        asking.append(row)
            if asking:
                # Would the take end quietly here? It holds the frames before this step.
                check_started = time.perf_counter()
                levels = end_check([taken[row, :step] for row in asking])
                self.synchronize()
                profile["end_checks"] += len(asking)
                profile["end_check_seconds"] += time.perf_counter() - check_started
                for row, level in zip(asking, levels, strict=True):
                    level = float(level)
                    if first_end[row] is None:
                        first_end[row] = step
                    if best_end[row] is None or level < best_end[row][0]:
                        best_end[row] = (level, step)
                    if level <= quiet_db:
                        produced[row], end_level[row] = step, level
                        ended = True
            for row in range(count):
                start = first_end[row]
                if produced[row] is None and start is not None and step - start >= end_patience:
                    # No quiet ending in time: take the quietest one the line drew.
                    end_level[row], produced[row] = best_end[row]
                    ended = True
            if None not in produced:
                break
            if ended:
                decoding = produced.index(None)
                idle = [row for row in range(batch) if produced[leader[row]] is not None]
                self.follow(decoding, idle)
                for row in idle:
                    leader[row] = decoding
        for row in range(count):
            if produced[row] is None and best_end[row] is not None:
                end_level[row], produced[row] = best_end[row]  # the frame limit came first
        self.synchronize()
        profile["steps"] = steps
        profile["decode_seconds"] = (
            time.perf_counter()
            - started
            - profile["capture_seconds"]
            - profile["end_check_seconds"]
        )

        sampled = taken[:, :steps].cpu()  # [batch, steps, width]
        results = []
        profile["endings"] = []
        for row in range(count):
            reason = "length" if produced[row] is None else "eos"
            frames_made = steps if produced[row] is None else produced[row]
            results.append((sampled[row, :frames_made], reason))
            profile["endings"].append(
                {"first_eos_frame": first_end[row], "tail_db": end_level[row]}
            )
        return results, profile

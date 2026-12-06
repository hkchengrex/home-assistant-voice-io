"""Check batched Drama 3 decoding against the model's own decoder on a tiny random model.

Needs PyTorch and a fish-speech checkout (the revision pinned in the Space's
app.py) on PYTHONPATH; skipped otherwise.
"""

import importlib.util
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("fish_speech.models.text2semantic.fish_omni.generate")

from fish_speech.models.text2semantic.fish_omni import tower as tower_module  # noqa: E402
from fish_speech.models.text2semantic.fish_omni.backbone import FishOmniBackbone  # noqa: E402
from fish_speech.models.text2semantic.fish_omni.config import (  # noqa: E402
    AudioDecoderConfig,
    FishOmniConfig,
    FishOmniTextConfig,
)
from fish_speech.models.text2semantic.fish_omni.generate import generate_drama3  # noqa: E402
from fish_speech.models.text2semantic.fish_omni.layers import (  # noqa: E402
    GatedRMSNorm,
    ZeroCenteredRMSNorm,
    recurrent_gated_delta_rule,
)
from fish_speech.models.text2semantic.fish_omni.model import FishOmniModel  # noqa: E402
from fish_speech.models.text2semantic.fish_omni.tower import (  # noqa: E402
    FishOmniAudioDecoder,
    sample_top_k_top_p,
)

SPACE = Path(__file__).resolve().parents[1] / "deploy/huggingface/drama3-japanese"
sys.path.insert(0, str(SPACE))
import batched_generate  # noqa: E402
import decode_kernels  # noqa: E402
from batched_generate import BatchedDrama3, exponential_noise, pick  # noqa: E402

EOS, SEMANTIC_START, CODEBOOK_SIZE, CODEBOOKS = 5, 100, 256, 4
DEVICES = ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]
FUSED = torch.cuda.is_available() and decode_kernels.available(torch.device("cuda"))
needs_kernels = pytest.mark.skipif(not FUSED, reason="needs CUDA and Triton")


def tiny_model(device):
    torch.manual_seed(0)
    config = FishOmniConfig(
        text=FishOmniTextConfig(
            vocab_size=400, hidden_size=64, num_hidden_layers=8,
            layer_types=["linear_attention"] * 3 + ["full_attention"]
            + ["linear_attention"] * 3 + ["full_attention"],
            num_attention_heads=4, num_key_value_heads=2, head_dim=16, rope_theta=1e7,
            partial_rotary_factor=0.25, rms_norm_eps=1e-6, max_position_embeddings=512,
            linear_conv_kernel_dim=4, linear_key_head_dim=16, linear_value_head_dim=16,
            linear_num_key_heads=2, linear_num_value_heads=4, num_experts=8,
            num_experts_per_tok=2, moe_intermediate_size=32,
            shared_expert_intermediate_size=32,
        ),
        audio_decoder=AudioDecoderConfig(
            dim=64, intermediate_size=128, n_head=4, n_local_heads=2, head_dim=16,
            norm_eps=1e-6, rope_base=1e7, rotary_percent=0.25, vocab_size=CODEBOOK_SIZE,
            num_codebooks=CODEBOOKS, shared_enrichment_layers=2, vq_backbone_codebooks=1,
        ),
        semantic_start_token_id=SEMANTIC_START,
        semantic_end_token_id=SEMANTIC_START + CODEBOOK_SIZE - 1,
        eos_token_id=EOS,
    )
    backbone = FishOmniBackbone(config.text, dtype=torch.float32, device=device)
    tower = FishOmniAudioDecoder(config, dtype=torch.float32, device=device)
    for module in (backbone, tower):
        for name, parameter in module.named_parameters():
            if "norm" not in name and name.split(".")[-1] not in ("A_log", "dt_bias"):
                torch.nn.init.normal_(parameter, std=0.2)
    return FishOmniModel(config, backbone, tower, tokenizer=None).eval()


def text_rows(*tokens):
    rows = torch.zeros((len(tokens), 1 + CODEBOOKS), dtype=torch.long)
    rows[:, 0] = torch.tensor(tokens)
    return rows


def audio_rows(count, generator):
    codes = torch.randint(0, CODEBOOK_SIZE, (count, CODEBOOKS), generator=generator)
    return torch.cat((codes[:, :1] + SEMANTIC_START, codes), dim=1)


def prompts_with_shared_reference(lengths=(3, 9, 1, 6)):
    """A reference turn shared by every line, then line texts of different lengths."""
    generator = torch.Generator().manual_seed(1)
    prefix = torch.cat((text_rows(10, 11, 12), audio_rows(21, generator), text_rows(13, 14)))
    lines = [
        text_rows(*torch.randint(20, 90, (length,), generator=generator).tolist())
        for length in lengths
    ]
    return [torch.cat((prefix, line, text_rows(13, 15, 16))) for line in lines], len(prefix)


def stock(model, prompts, frames, **sampling):
    return [generate_drama3(model, prompt, max_new_tokens=frames, **sampling) for prompt in prompts]


def assert_same(batched, reference):
    for (frames, reason), (expected, expected_reason) in zip(batched, reference, strict=True):
        assert reason == expected_reason
        assert torch.equal(frames, expected)


@pytest.fixture
def greedy(monkeypatch):
    """Sampling settings under which both decoders are deterministic."""
    monkeypatch.setattr(tower_module, "RAS_TOP_K", 1)
    return dict(temperature=1.0, top_k=1, top_p=1.0)


@pytest.mark.parametrize("device", DEVICES)
def test_batched_decoding_matches_the_stock_decoder(device, greedy):
    model = tiny_model(device)
    prompts, _ = prompts_with_shared_reference()
    reference = stock(model, prompts, 24, **greedy)
    decoder = BatchedDrama3(model, batch_buckets=(1, 4, 8), kv_buckets=(64, 128), slot_budget=1024)
    batched, profile = decoder.generate(prompts, [0] * 4, max_new_tokens=24, **greedy)
    assert_same(batched, reference)
    assert profile["batch"] == 4 and not profile["prefix_cached"]
    # A batch that fills only part of its bucket, reusing the cached prefix.
    batched, profile = decoder.generate(prompts[1:], [0] * 3, max_new_tokens=24, **greedy)
    assert_same(batched, reference[1:])
    assert profile["batch"] == 4 and profile["prefix_cached"]
    # One line: nothing but its last row is outside the "shared" prefix.
    batched, _ = decoder.generate(prompts[2:3], [0], max_new_tokens=24, **greedy)
    assert_same(batched, reference[2:3])


@pytest.mark.parametrize("device", DEVICES)
def test_lines_stop_at_their_own_eos(device, greedy):
    model = tiny_model(device)
    prompts, prefix_rows = prompts_with_shared_reference()
    head = model.backbone.lm_head.weight
    first_frames, _ = generate_drama3(model, prompts[0], max_new_tokens=12, **greedy)
    token = int(first_frames[6, 0])
    for scale in (1.5, 0.5):  # whichever outranks the token it copies
        with torch.no_grad():
            head[EOS] = scale * head[token]
        reference = stock(model, prompts, 40, **greedy)
        if len({len(frames) for frames, _ in reference}) > 1:
            break
    assert {reason for _, reason in reference} >= {"eos"}
    assert len({len(frames) for frames, _ in reference}) > 1
    decoder = BatchedDrama3(model, batch_buckets=(4,), kv_buckets=(128,), slot_budget=512)
    batched, _ = decoder.generate(
        prompts, [0] * 4, max_new_tokens=40, prefix_rows=prefix_rows, **greedy
    )
    assert_same(batched, reference)


@pytest.mark.parametrize("device", DEVICES)
def test_a_take_depends_on_its_seed_not_on_its_batch(device):
    model = tiny_model(device)
    prompts, _ = prompts_with_shared_reference()
    sampling = dict(max_new_tokens=16, temperature=1.0, top_k=30, top_p=0.9)
    decoder = BatchedDrama3(model, batch_buckets=(1, 4), kv_buckets=(64, 128), slot_budget=256)
    together, _ = decoder.generate(prompts, [7, 8, 9, 10], **sampling)
    alone, _ = decoder.generate(prompts[1:2], [8], **sampling)
    assert torch.equal(alone[0][0], together[1][0])
    other_seed, _ = decoder.generate(prompts[1:2], [9], **sampling)
    assert not torch.equal(other_seed[0][0], alone[0][0])
    reordered, _ = decoder.generate(prompts[::-1], [10, 9, 8, 7], **sampling)
    for (frames, _), (expected, _) in zip(reordered[::-1], together, strict=True):
        assert torch.equal(frames, expected)


def test_cache_slots_are_shared_between_line_count_and_line_length(greedy):
    model = tiny_model("cpu")
    prompts, _ = prompts_with_shared_reference()
    decoder = BatchedDrama3(model, batch_buckets=(1, 2, 4), kv_buckets=(64, 128), slot_budget=256)
    assert [decoder.capacity(batch) for batch in (1, 2, 4)] == [128, 128, 64]
    assert [decoder.lines_for(rows) for rows in (64, 65, 128)] == [4, 2, 2]
    with pytest.raises(ValueError, match="at most 128 fit"):
        decoder.lines_for(129)
    # The same lines under both layouts, and the prefix is prefilled again between them.
    reference = stock(model, prompts[:2], 24, **greedy)
    short, profile = decoder.generate(prompts[:3], [0] * 3, max_new_tokens=24, **greedy)
    assert_same(short[:2], reference)
    long, profile = decoder.generate(prompts[:2], [0] * 2, max_new_tokens=24, **greedy)
    assert_same(long, reference)
    assert not profile["prefix_cached"]
    sampling = dict(temperature=1.0, top_k=30, top_p=0.9)
    with pytest.raises(ValueError, match="1 to 4 prompts"):
        decoder.generate(prompts * 2, [0] * 8, max_new_tokens=8, **sampling)
    with pytest.raises(ValueError, match="64 rows a line has in a batch of 4"):
        decoder.generate(prompts[:3], [0, 1, 2], max_new_tokens=40, **sampling)
    with pytest.raises(ValueError, match="top_k"):
        decoder.generate(prompts[:2], [0, 1], max_new_tokens=8, temperature=1.0, top_k=101, top_p=0.9)


def test_noise_is_exponential_and_keyed_by_seed_and_step():
    index = torch.arange(4000)
    seeds = torch.tensor([3, 3, 4])
    noise = exponential_noise(seeds, torch.tensor(0), index)
    assert torch.equal(noise[0], noise[1]) and not torch.equal(noise[0], noise[2])
    assert not torch.equal(noise[0], exponential_noise(seeds, torch.tensor(1), index)[0])
    draws = exponential_noise(torch.arange(200), torch.tensor(5), index).flatten()
    assert draws.min() > 0
    assert abs(draws.mean() - 1) < 0.01 and abs(draws.var() - 1) < 0.02
    assert abs((draws > 1).float().mean() - 0.3679) < 0.005


@pytest.mark.parametrize("temperature, top_k, top_p", [(1.0, 30, 0.9), (0.7, 5, 1.0), (1.3, 100, 0.5)])
def test_pick_draws_from_the_stock_sampling_distribution(temperature, top_k, top_p):
    torch.manual_seed(0)
    logits = torch.randn(300) * 2
    draws = 200_000
    reference = sample_top_k_top_p(logits.expand(draws, -1), temperature, top_k, top_p)
    noise = exponential_noise(torch.arange(draws), torch.tensor(0), torch.arange(batched_generate.MAX_TOP_K))
    picked = pick(logits.expand(draws, -1), noise, temperature, top_k, top_p)
    expected = torch.bincount(reference, minlength=300) / draws
    observed = torch.bincount(picked, minlength=300) / draws
    assert set(observed.nonzero().flatten().tolist()) == set(expected.nonzero().flatten().tolist())
    assert (observed - expected).abs().max() < 0.006


@needs_kernels
def test_decoding_is_the_same_with_and_without_the_fused_kernels(greedy):
    model = tiny_model("cuda")
    prompts, _ = prompts_with_shared_reference()
    takes = []
    for fused in (False, True):
        decoder = BatchedDrama3(
            model, batch_buckets=(4,), kv_buckets=(128,), slot_budget=512, fused=fused
        )
        assert decoder.fused is fused
        takes.append(decoder.generate(prompts, [0] * 4, max_new_tokens=24, **greedy)[0])
    assert_same(*takes)


@needs_kernels
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fused_norm_matches_the_module(dtype):
    torch.manual_seed(0)
    norm = ZeroCenteredRMSNorm(48, 1e-6, dtype=dtype, device="cuda")
    torch.nn.init.normal_(norm.weight, std=0.3)
    x = torch.randn((5, 3, 96), device="cuda").to(dtype)
    for rows in (x[..., :48], x[..., ::2]):  # contiguous rows, then strided ones
        expected = norm(rows).float()
        fused = decode_kernels.rms_norm(rows, norm.weight, norm.eps, torch.float32)
        tolerance = 1e-5 if dtype == torch.float32 else 2e-2
        assert torch.allclose(fused, expected, rtol=tolerance, atol=tolerance)
        assert decode_kernels.rms_norm(rows, norm.weight, norm.eps, dtype).dtype == dtype


@needs_kernels
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_fused_delta_step_matches_the_recurrent_rule(dtype):
    torch.manual_seed(0)
    rows, key_heads, value_heads, key_dim, value_dim = 3, 2, 4, 16, 32
    norm = GatedRMSNorm(value_dim, 1e-6, dtype=dtype, device="cuda")
    torch.nn.init.normal_(norm.weight, std=0.5)

    def random(*shape):
        return torch.randn(shape, device="cuda")

    width = 2 * key_heads * key_dim + value_heads * value_dim
    qkv, gate = random(rows, width).to(dtype), random(rows, value_heads * value_dim).to(dtype)
    beta, decay = random(rows, value_heads).sigmoid(), -random(rows, value_heads).exp()
    state = random(rows, value_heads, key_dim, value_dim)

    query, key, value = qkv.split(
        [key_heads * key_dim, key_heads * key_dim, value_heads * value_dim], dim=-1
    )
    groups = value_heads // key_heads
    core, expected_state = recurrent_gated_delta_rule(
        query.reshape(rows, 1, key_heads, key_dim).repeat_interleave(groups, dim=2),
        key.reshape(rows, 1, key_heads, key_dim).repeat_interleave(groups, dim=2),
        value.reshape(rows, 1, value_heads, value_dim),
        decay[:, None],
        beta[:, None],
        state,
    )
    expected = norm(core.reshape(-1, value_dim), gate.reshape(-1, value_dim))
    fused_state = state.clone()
    fused = decode_kernels.delta_step(
        qkv, gate, beta, decay.exp(), norm.weight, fused_state, norm.eps, key_heads
    )
    assert fused.dtype == dtype
    assert torch.allclose(fused_state, expected_state, rtol=1e-5, atol=1e-5)
    tolerance = 1e-5 if dtype == torch.float32 else 3e-2
    assert torch.allclose(
        fused.float(), expected.reshape(rows, -1).float(), rtol=tolerance, atol=tolerance
    )


def test_the_allocation_model_knows_the_cache_layouts():
    """batch_api.py estimates GPU time from how many lines decode together."""
    spec = importlib.util.spec_from_file_location("drama_batch_api", SPACE / "batch_api.py")
    batch_api = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(batch_api)
    decoder = BatchedDrama3(tiny_model("cpu"))
    for rows, together, _ in batch_api.DECODE_LAYOUTS:
        assert decoder.lines_for(rows) == together
        assert decoder.lines_for(rows - 1) == together
    assert batch_api.MAX_ITEMS % decoder.max_batch == 0


def model_whose_lines_end(device, greedy):
    """The tiny model with its EOS row rigged so lines end at different frames."""
    model = tiny_model(device)
    prompts, prefix_rows = prompts_with_shared_reference()
    head = model.backbone.lm_head.weight
    first_frames, _ = generate_drama3(model, prompts[0], max_new_tokens=12, **greedy)
    token = int(first_frames[6, 0])
    for scale in (1.5, 0.5):
        with torch.no_grad():
            head[EOS] = scale * head[token]
        reference = stock(model, prompts, 40, **greedy)
        if len({len(frames) for frames, _ in reference}) > 1:
            break
    return model, prompts, prefix_rows, reference


@pytest.mark.parametrize("device", DEVICES)
def test_a_quiet_ending_is_taken_at_the_first_eos(device, greedy):
    model, prompts, prefix_rows, reference = model_whose_lines_end(device, greedy)
    decoder = BatchedDrama3(model, batch_buckets=(4,), kv_buckets=(128,), slot_budget=512)
    asked = []

    def quiet(takes):
        asked.extend(len(take) for take in takes)
        return [-60.0] * len(takes)

    batched, profile = decoder.generate(
        prompts, [0] * 4, max_new_tokens=40, prefix_rows=prefix_rows, end_check=quiet,
        **greedy,
    )
    assert_same(batched, reference)
    ended = sorted(len(frames) for frames, reason in reference if reason == "eos")
    assert sorted(asked) == ended and profile["end_checks"] == len(ended)
    for (frames, reason), ending in zip(reference, profile["endings"]):
        assert ending["first_eos_frame"] == (len(frames) if reason == "eos" else None)
        assert ending["tail_db"] == (-60.0 if reason == "eos" else None)


@pytest.mark.parametrize("device", DEVICES)
def test_a_loud_ending_is_passed_over_until_the_voice_is_quiet(device, greedy):
    model, prompts, prefix_rows, reference = model_whose_lines_end(device, greedy)
    eos_lines = [row for row, (_, reason) in enumerate(reference) if reason == "eos"]
    decoder = BatchedDrama3(model, batch_buckets=(4,), kv_buckets=(128,), slot_budget=512)
    # Every take is "loud" for 3 frames past its first EOS, then quiet.
    asked = []

    def decaying(takes):
        levels = []
        for take in takes:
            take = take.cpu()
            asked.append(take)
            first = next(
                len(reference[row][0]) for row in eos_lines
                if torch.equal(take[: len(reference[row][0])], reference[row][0])
            )
            levels.append(-50.0 if len(take) >= first + 3 else -10.0)
        return levels

    batched, profile = decoder.generate(
        prompts, [0] * 4, max_new_tokens=40, prefix_rows=prefix_rows, end_check=decaying,
        end_patience=30, **greedy,
    )
    for row, ((frames, reason), (expected, expected_reason)) in enumerate(zip(batched, reference)):
        ending = profile["endings"][row]
        if expected_reason == "length":
            assert reason == "length" and torch.equal(frames, expected)
            continue
        # Up to its first EOS the take is unchanged; it ends later, at an EOS it
        # drew once quiet, with no EOS among its frames.
        assert ending["first_eos_frame"] == len(expected)
        assert torch.equal(frames[: len(expected)], expected)
        assert (frames[:, 0] != EOS).all()
        if reason == "eos" and ending["tail_db"] == -50.0:
            assert len(frames) >= len(expected) + 3
            assert any(torch.equal(take, frames) for take in asked)
        else:  # no quiet EOS before the frame limit: the first, as loud as any
            assert ending["tail_db"] == -10.0 and len(frames) == len(expected)
    assert any(ending["tail_db"] == -50.0 for ending in profile["endings"])


@pytest.mark.parametrize("device", DEVICES)
def test_a_line_without_a_quiet_ending_keeps_its_quietest_eos(device, greedy):
    model, prompts, prefix_rows, reference = model_whose_lines_end(device, greedy)
    decoder = BatchedDrama3(model, batch_buckets=(4,), kv_buckets=(128,), slot_budget=512)
    batched, profile = decoder.generate(
        prompts, [0] * 4, max_new_tokens=40, prefix_rows=prefix_rows,
        end_check=lambda takes: [0.0] * len(takes), end_patience=4, **greedy,
    )
    # Never quiet: after 4 more frames each line falls back to its first EOS.
    assert_same(batched, reference)
    assert profile["steps"] > max(len(frames) for frames, _ in reference if _ == "eos")

# Derived from Aratako/Drama-3-Japanese-Demo, revision
# 98c2982775e900ec6fc6966b887dc9d1159782fb, under the Fish Audio Community License
# (see LICENSE). Changes: lines are generated together by batched_generate.py, the
# codec decodes them together, encoded references are kept between requests, and the
# single-clip endpoint shares the GPU task of the /synthesize_batch extension in
# batch_api.py. Built with Fish Audio.
#
# ZeroGPU runs every GPU task in a new process, so nothing a task computes outlives
# it: what is worth keeping (encoded references) goes back to this process.
import hashlib
import math
import os
import secrets
import subprocess
import sys
import tempfile
import time
from functools import partial
from pathlib import Path

import spaces

os.environ["FISH_DRAMA3_FP8_EXPERTS"] = "1"

FISH_REVISION = "541566932abbaebcb0a40e562a1f846738383f38"
MODEL_ID = "Aratako/Drama-3-Japanese"


def fetch_fish_speech():
    source = Path(tempfile.gettempdir()) / f"fish-speech-{FISH_REVISION}"
    if not (source / ".git").exists():
        subprocess.run(["git", "init", str(source)], check=True)
    head = subprocess.run(
        ["git", "-C", str(source), "rev-parse", "HEAD"],
        check=False,
        capture_output=True,
        text=True,
    )
    if head.stdout.strip() != FISH_REVISION:
        subprocess.run(
            [
                "git",
                "-C",
                str(source),
                "fetch",
                "--depth=1",
                "https://github.com/fishaudio/fish-speech.git",
                FISH_REVISION,
            ],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(source), "checkout", "--detach", FISH_REVISION],
            check=True,
        )
    sys.path.insert(0, str(source))


fetch_fish_speech()

import gradio as gr
import numpy as np
import soundfile as sf
import torch
from fish_speech.models.dac.inference import load_model
from fish_speech.models.text2semantic.fish_omni.generate import (
    DRAMA3_GENERATION_START,
    DRAMA3_MESSAGE_END,
    build_drama3_prompt,
    validate_drama3_text,
)
from fish_speech.models.text2semantic.fish_omni.model import FishOmniModel
from huggingface_hub import snapshot_download
from loguru import logger
from torchaudio.functional import resample

from batch_api import attach_batch_api, generate_batch, gpu_seconds
from batched_generate import BatchedDrama3

torch.set_num_threads(4)
model_path = Path(
    snapshot_download(
        MODEL_ID,
        token=os.environ.get("HF_TOKEN"),
        allow_patterns=[
            "config.json",
            "tokenizer.json",
            "*.safetensors",
            "*.safetensors.index.json",
            "codec.pth",
        ],
    )
)
model = FishOmniModel.from_pretrained(
    model_path,
    devices=["cuda:0"],
    tower_device="cuda:0",
    dtype=torch.bfloat16,
)
codec = load_model("modded_dac_vq", str(model_path / "codec.pth"), device="cpu").to(
    "cuda:0"
)
if (codec.sample_rate, codec.frame_length) != (44100, 2048):
    raise ValueError("Unexpected codec sample rate / frame stride")
# The codec's activations need about 0.4 GB per 64 frames of one line; this many
# frames, summed over the lines of one call, fit beside the model and the caches.
CODEC_FRAMES_PER_CALL = 512
MAX_KEPT_REFERENCES = 32
# Frames decoded to judge how a take ends (quiet endings): the codec is causal,
# and with 32 frames of context the power of the last frames is within about
# 3 dB of a full decode (95th percentile) at 32 ms per line on an RTX 5070.
END_CHECK_FRAMES = 32
decoder = None  # built in the GPU task: it allocates the decode caches
reference_codes = {}  # file digest -> codes [codebooks, frames] (numpy)


def decode_audio(codes):
    """Waveforms of code tensors [codebooks, frames_i], decoded together.

    The codec is causal, so the right padding of a shorter line does not reach it.
    """
    lengths = [line.shape[1] for line in codes]
    padded = torch.zeros(
        (len(codes), codes[0].shape[0], max(lengths)), dtype=torch.long, device="cuda:0"
    )
    for row, line in enumerate(codes):
        padded[row, :, : lengths[row]] = line
    chunks = [[] for _ in codes]
    for start in range(0, max(lengths), 64):
        end = min(start + 64, max(lengths))
        context_start = max(0, start - 320)
        rows = [row for row, length in enumerate(lengths) if length > start]
        together = max(1, CODEC_FRAMES_PER_CALL // (end - context_start))
        offset = (start - context_start) * codec.frame_length
        for first in range(0, len(rows), together):
            part = rows[first : first + together]
            decoded = codec.from_indices(padded[part, :, context_start:end].contiguous())
            decoded = decoded[:, 0, offset:].float().cpu().numpy()
            for wave, row in zip(decoded, part):
                samples = (min(end, lengths[row]) - start) * codec.frame_length
                chunks[row].append(wave[:samples])
    return [np.concatenate(parts) for parts in chunks]


def tail_levels(takes):
    """How loud each take ends: the power of its last two frames against its
    loudest of the last END_CHECK_FRAMES, in dB (inf for an empty take).

    ``takes`` are frame rows [frames_i, 1 + codebooks] on the GPU. A window that
    is quiet throughout counts against -30 dBFS instead of its own peak.
    """
    levels = [math.inf] * len(takes)
    windows = {}
    for index, frames in enumerate(takes):
        if len(frames):
            windows.setdefault(min(len(frames), END_CHECK_FRAMES), []).append(index)
    for window, indices in windows.items():
        together = max(1, CODEC_FRAMES_PER_CALL // window)
        for first in range(0, len(indices), together):
            part = indices[first : first + together]
            codes = torch.stack([takes[i][-window:, 1:].T for i in part]).contiguous()
            wave = codec.from_indices(codes)[:, 0, : window * codec.frame_length].float()
            power = wave.reshape(len(part), window, codec.frame_length).pow(2).mean(-1)
            tail = power[:, -2:].mean(-1).clamp_min(1e-12)
            peak = power.max(-1).values.clamp_min(1e-3)
            for index, level in zip(part, (10 * torch.log10(tail / peak)).tolist()):
                levels[index] = level
    return levels


def validate_texts(text, caption, transcripts):
    for name, value in [
        ("text", text),
        ("caption", caption),
        *[("reference", t) for t in transcripts],
    ]:
        if "<|speaker:" in value:
            raise ValueError(
                "Speaker tags are added automatically. Please do not include them in your input."
            )
        if value.strip():
            validate_drama3_text(value, name)


def file_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def encode_reference(audio):
    digest = file_digest(audio)
    if digest in reference_codes:
        return torch.from_numpy(reference_codes[digest])
    wave, sample_rate = sf.read(audio, dtype="float32", always_2d=True)
    if not len(wave) or len(wave) / sample_rate > 30 or not np.isfinite(wave).all():
        raise ValueError(
            "Each reference must be valid, non-empty audio no longer than 30 seconds."
        )
    mono = resample(torch.from_numpy(wave.mean(axis=1)), sample_rate, codec.sample_rate)
    codes, lengths = codec.encode(
        mono[None, None].to("cuda:0"),
        torch.tensor([len(mono)], device="cuda:0"),
    )
    reference_codes[digest] = codes[0, :, : int(lengths[0])].cpu().long().numpy()
    return torch.from_numpy(reference_codes[digest])


def generate_lines(
    texts, captions, transcripts, prompt_tokens, temperature, top_p, top_k, max_frames, seeds,
    *, quiet_ending=True,
):
    """Generate the lines together, each with its own caption.

    With ``quiet_ending`` a line ends only once its voice has decayed (see
    BatchedDrama3.generate's end_check). Returns [(waveform, finish_reason,
    frame_count, ending)] in input order, where ``ending`` gives the frame of the
    line's first EOS and how loud its end is, and a timing profile.
    """
    global decoder
    if decoder is None:
        decoder = BatchedDrama3(model)
    prompts = []
    for text, caption in zip(texts, captions):
        user_text = (
            f"<|speaker:0|> [{caption}] {text}" if caption.strip() else f"<|speaker:0|> {text}"
        )
        prompts.append(
            build_drama3_prompt(
                user_text,
                model.tokenizer,
                model.config,
                prompt_texts=[f"<|speaker:0|> {t}" for t in transcripts],
                prompt_tokens=prompt_tokens,
            )
        )
    # Rows before the line's own turn (measured on the last line): the same for
    # every line and request that use these references. The prompt builder
    # tokenizes each literal on its own.
    own_rows = sum(
        len(model.tokenizer.encode(literal).ids)
        for literal in (user_text, DRAMA3_MESSAGE_END, DRAMA3_GENERATION_START)
    )
    # Lines decode together while their rows fit the caches; more lines, or longer
    # ones, take several rounds.
    together = decoder.lines_for(max(map(len, prompts)) + int(max_frames))
    results, endings, profile = [], [], {"rounds": 0}
    for first in range(0, len(prompts), together):
        lines, timings = decoder.generate(
            prompts[first : first + together],
            seeds[first : first + together],
            max_new_tokens=int(max_frames),
            temperature=float(temperature),
            top_k=int(top_k),
            top_p=float(top_p),
            prefix_rows=len(prompts[-1]) - own_rows,
            end_check=tail_levels if quiet_ending else None,
        )
        results += lines
        endings += timings.pop("endings")
        profile["rounds"] += 1
        for name, value in timings.items():
            if name.endswith("_seconds") or name in ("steps", "captured_graphs", "end_checks"):
                profile[name] = profile.get(name, 0) + value
            else:
                profile.setdefault(name, value)
    for index, (frames, _) in enumerate(results):
        if not len(frames):
            raise ValueError(
                f"No audio was generated for line {index + 1}. Seed: {seeds[index]}"
            )
    started = time.perf_counter()
    waves = decode_audio(
        [frames[:, 1:].T.contiguous().to("cuda:0") for frames, _ in results]
    )
    profile["codec_seconds"] = time.perf_counter() - started
    if not all(np.isfinite(wave).all() for wave in waves):
        raise ValueError("Generated audio contains non-finite values.")
    return [
        (wave, reason, len(frames), ending)
        for wave, (frames, reason), ending in zip(waves, results, endings)
    ], profile


@spaces.GPU(duration=lambda *args: args[-1], size="large")
@torch.inference_mode()
def gpu_task(
    texts, captions, temperature, top_p, top_k, max_frames, seed, pairs, quiet_ending,
    known, allocation,
):
    """Returns generate_batch's result and the codes of the references it used.

    ``allocation`` is the GPU time to reserve, in seconds.
    """
    reference_codes.update(known)
    logger.info(
        "Inference GPU: {} | backbone: {} | decoder: {} | codec: {}",
        torch.cuda.get_device_name(0),
        next(model.backbone.parameters()).device,
        model.audio_decoder.device,
        next(codec.parameters()).device,
    )
    audios, metrics = generate_batch(
        texts, captions, temperature, top_p, top_k, max_frames, seed, pairs,
        encode_reference=encode_reference,
        synthesize=partial(generate_lines, quiet_ending=quiet_ending),
        sample_rate=codec.sample_rate,
        synchronize=torch.cuda.synchronize,
        device_name=torch.cuda.get_device_name(0),
        draw_seed=lambda: secrets.randbelow(2**32),
    )
    digests = [file_digest(audio) for audio, _ in pairs]
    return audios, metrics, {digest: reference_codes[digest] for digest in digests}


def synthesize_gpu(
    texts, captions, temperature, top_p, top_k, max_frames, seed, pairs, quiet_ending=True
):
    """Run the lines in one GPU task, handing it the references encoded before.

    ``captions`` holds each line's caption; ``quiet_ending`` lets a line end only
    once its voice has decayed.
    """
    started = time.perf_counter()
    digests = [file_digest(audio) for audio, _ in pairs]
    known = {d: reference_codes[d] for d in digests if d in reference_codes}
    allocation = gpu_seconds(
        texts,
        int(max_frames),
        [transcript for _, transcript in pairs],
        sum(sf.info(audio).duration for audio, _ in pairs),
        captions=captions,
    )
    audios, metrics, codes = gpu_task(
        texts, captions, temperature, top_p, top_k, max_frames, seed, pairs,
        bool(quiet_ending), known, allocation,
    )
    for digest, value in codes.items():
        reference_codes.pop(digest, None)  # most recently used last
        reference_codes[digest] = value
    while len(reference_codes) > MAX_KEPT_REFERENCES:
        reference_codes.pop(next(iter(reference_codes)))
    metrics["references_cached"] = len(known)
    metrics["gpu_seconds_reserved"] = allocation
    # Queueing, GPU allocation and process start, on top of gpu_task_seconds.
    metrics["allocation_seconds"] = (
        time.perf_counter() - started - metrics["gpu_task_seconds"]
    )
    return audios, metrics


def synthesize(text, caption, temperature, top_p, top_k, max_frames, seed, *rest):
    *references, quiet_ending = rest
    if not text or not text.strip():
        raise gr.Error("Please enter the text to synthesize.")
    if len(text) > 500:
        raise gr.Error("Please limit the text to 500 characters for this demo.")
    if (
        max_frames < 1
        or not 0 < temperature <= 2
        or not 0 < top_p <= 1
        or not 1 <= top_k <= 100
    ):
        raise gr.Error("Inference parameters are out of range.")
    if seed < -1:
        raise gr.Error("Seed must be -1 or a non-negative integer.")
    pairs = []
    for index in range(0, len(references), 2):
        audio, transcript = references[index : index + 2]
        transcript = transcript or ""
        if bool(audio) != bool(transcript.strip()):
            raise gr.Error(
                f"Reference {index // 2 + 1} requires both audio and a transcript."
            )
        if audio:
            pairs.append((audio, transcript))
    caption = caption or ""
    started = time.monotonic()
    try:
        validate_texts(text, caption, [t for _, t in pairs])
        audios, metrics = synthesize_gpu(
            [text], [caption], temperature, top_p, top_k, int(max_frames), int(seed), pairs,
            quiet_ending,
        )
    except ValueError as error:
        raise gr.Error(str(error)) from error
    item = metrics["items"][0]
    ending = (
        "Completed"
        if item["finish_reason"] == "eos"
        else "Generation limit reached (audio may be cut off)"
    )
    return (
        (codec.sample_rate, audios[0]),
        f"Audio: {item['audio_seconds']:.2f}s / Processing: {time.monotonic() - started:.1f}s / Seed: {item['seed']} / {ending}",
    )


with gr.Blocks(title="Drama 3 Japanese", delete_cache=(3600, 3600)) as demo:
    gr.Markdown(
        "# Drama 3 Japanese\nJapanese text-to-speech and voice cloning demo. Built with Fish Audio."
        f"\n\nModel: [{MODEL_ID}](https://huggingface.co/{MODEL_ID})"
        "\n\nUse is subject to the [Fish Audio Community License](https://huggingface.co/fishaudio/drama-3/blob/main/LICENSE)."
    )
    text = gr.Textbox(
        label="Text to synthesize", lines=4, value="こんにちは。今日はいい天気ですね。"
    )
    caption = gr.Textbox(
        label="Caption (optional)", placeholder="落ち着いた女性の声。優しく話す。"
    )
    references = []
    with gr.Accordion(
        "Reference audio (same speaker, up to 3 clips, max. 30 seconds each)",
        open=False,
    ):
        for number in range(1, 4):
            with gr.Row():
                audio = gr.Audio(
                    label=f"Reference {number}",
                    sources=["upload", "microphone"],
                    type="filepath",
                    format="wav",
                )
                transcript = gr.Textbox(
                    label=f"Reference {number} transcript (enter manually)", lines=3
                )
            references.extend([audio, transcript])
    with gr.Accordion("Inference settings", open=False):
        temperature = gr.Slider(0.01, 2, value=1.0, label="Temperature")
        top_p = gr.Slider(0.01, 1, value=0.9, label="Top-p")
        top_k = gr.Slider(1, 100, value=30, step=1, label="Top-k")
        max_frames = gr.Number(
            value=2048,
            minimum=1,
            precision=0,
            label="Maximum audio frames (2048 ≈ 95 seconds)",
        )
        seed = gr.Number(
            value=-1, minimum=-1, precision=0, label="Seed (-1 for random)"
        )
        quiet_ending = gr.Checkbox(
            value=True, label="Quiet ending (end only once the voice has decayed)"
        )
    button = gr.Button("Generate", variant="primary")
    output = gr.Audio(label="Generated audio", format="wav")
    status = gr.Textbox(label="Status")
    button.click(
        synthesize,
        [text, caption, temperature, top_p, top_k, max_frames, seed, *references, quiet_ending],
        [output, status],
        concurrency_limit=1,
        api_name="synthesize",
    )

demo = attach_batch_api(demo, synthesize_gpu, codec.sample_rate, validate_texts)

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=1, max_size=16).launch(
        prevent_thread_lock=True
    )
    logger.info("Starting GPU warmup")
    started = time.monotonic()
    try:
        # Loads the model onto the GPU once and compiles the decode kernels to disk.
        synthesize_gpu(["こんにちは。"] * 8, [""] * 8, 1.0, 0.9, 30, 512, 42, [])
        logger.info("GPU warmup completed in {:.1f}s", time.monotonic() - started)
    except Exception:  # noqa: BLE001
        logger.exception(
            "GPU warmup failed; initialization will be retried on the next request"
        )
    demo.block_thread()

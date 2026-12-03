# Derived from Aratako/Drama-3-Japanese-Demo, revision
# 98c2982775e900ec6fc6966b887dc9d1159782fb, under the Fish Audio Community License
# (see LICENSE). Changes: reference encoding and single-line generation are factored
# into helpers shared with the /synthesize_batch extension in batch_api.py.
# Built with Fish Audio.
import os
import secrets
import subprocess
import sys
import tempfile
import time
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
    build_drama3_prompt,
    generate_drama3,
    validate_drama3_text,
)
from fish_speech.models.text2semantic.fish_omni.model import FishOmniModel
from huggingface_hub import snapshot_download
from loguru import logger
from torchaudio.functional import resample

from batch_api import attach_batch_api, generate_batch, gpu_seconds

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


def decode_audio(codes):
    chunks = []
    for start in range(0, codes.shape[1], 64):
        end = min(start + 64, codes.shape[1])
        context_start = max(0, start - 320)
        decoded = codec.from_indices(codes[None, :, context_start:end].contiguous())
        offset = (start - context_start) * codec.frame_length
        length = (end - start) * codec.frame_length
        chunks.append(decoded[0, 0, offset : offset + length].float().cpu().numpy())
        del decoded
    return np.concatenate(chunks)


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


def encode_reference(audio):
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
    return codes[0, :, : int(lengths[0])].cpu().long()


def generate_line(text, caption, transcripts, prompt_tokens, temperature, top_p, top_k, max_frames, seed):
    """Generate one line; returns (waveform, finish_reason, frame_count)."""
    user_text = (
        f"<|speaker:0|> [{caption}] {text}" if caption.strip() else f"<|speaker:0|> {text}"
    )
    prompt = build_drama3_prompt(
        user_text,
        model.tokenizer,
        model.config,
        prompt_texts=[f"<|speaker:0|> {t}" for t in transcripts],
        prompt_tokens=prompt_tokens,
    )
    torch.manual_seed(seed)
    frames, reason = generate_drama3(
        model,
        prompt,
        max_new_tokens=int(max_frames),
        temperature=float(temperature),
        top_p=float(top_p),
        top_k=int(top_k),
    )
    if not len(frames):
        raise ValueError(f"No audio was generated. Seed: {seed}")
    codes = frames[:, 1:].T.contiguous().to("cuda:0")
    wave = decode_audio(codes)
    if not np.isfinite(wave).all():
        raise ValueError("Generated audio contains non-finite values.")
    return wave, reason, len(frames)


@spaces.GPU(duration=120, size="large")
@torch.inference_mode()
def synthesize(text, caption, temperature, top_p, top_k, max_frames, seed, *references):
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
    try:
        validate_texts(text, caption, [t for _, t in pairs])
    except ValueError as error:
        raise gr.Error(str(error)) from error
    started = time.monotonic()
    logger.info(
        "Inference GPU: {} | backbone: {} | decoder: {} | codec: {}",
        torch.cuda.get_device_name(0),
        next(model.backbone.parameters()).device,
        model.audio_decoder.device,
        next(codec.parameters()).device,
    )
    seed = secrets.randbelow(2**32) if seed == -1 else int(seed)
    try:
        prompt_tokens = [encode_reference(audio) for audio, _ in pairs]
        wave, reason, _ = generate_line(
            text, caption, [t for _, t in pairs], prompt_tokens,
            temperature, top_p, top_k, max_frames, seed,
        )
    except ValueError as error:
        raise gr.Error(str(error)) from error
    ending = (
        "Completed"
        if reason == "eos"
        else "Generation limit reached (audio may be cut off)"
    )
    return (
        (codec.sample_rate, wave),
        f"Audio: {len(wave) / codec.sample_rate:.2f}s / Processing: {time.monotonic() - started:.1f}s / Seed: {seed} / {ending}",
    )


@spaces.GPU(duration=gpu_seconds, size="large")
@torch.inference_mode()
def synthesize_batch_gpu(texts, caption, temperature, top_p, top_k, max_frames, seed, pairs):
    return generate_batch(
        texts, caption, temperature, top_p, top_k, max_frames, seed, pairs,
        encode_reference=encode_reference,
        synthesize=generate_line,
        sample_rate=codec.sample_rate,
        synchronize=torch.cuda.synchronize,
        device_name=torch.cuda.get_device_name(0),
        draw_seed=lambda: secrets.randbelow(2**32),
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
    button = gr.Button("Generate", variant="primary")
    output = gr.Audio(label="Generated audio", format="wav")
    status = gr.Textbox(label="Status")
    button.click(
        synthesize,
        [text, caption, temperature, top_p, top_k, max_frames, seed, *references],
        [output, status],
        concurrency_limit=1,
        api_name="synthesize",
    )

demo = attach_batch_api(demo, synthesize_batch_gpu, codec.sample_rate, validate_texts)

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=1, max_size=16).launch(
        prevent_thread_lock=True
    )
    logger.info("Starting GPU warmup")
    started = time.monotonic()
    try:
        synthesize("こんにちは。", "", 1.0, 0.9, 30, 32, 42)
        logger.info("GPU warmup completed in {:.1f}s", time.monotonic() - started)
    except Exception:  # noqa: BLE001
        logger.exception(
            "GPU warmup failed; initialization will be retried on the next request"
        )
    demo.block_thread()

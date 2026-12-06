"""Bounded batch synthesis for a Drama 3 Japanese Space (Apache-2.0).

A batch shares one GPU allocation and one set of encoded references, and the Space
generates its lines together (see batched_generate.py). Starting a GPU task costs
far more than a line does, so a request may carry several rounds of lines, and
each line may carry its own caption.
"""

from __future__ import annotations

import math
import time

import numpy as np

MAX_ITEMS = 32
MAX_TEXT_CHARS = 300
MAX_TOTAL_CHARS = 4800
MAX_REFERENCES = 3
MAX_REFERENCE_SECONDS = 30
MAX_FRAMES = 1024  # about 47.5 seconds at 44.1 kHz with a 2048-sample stride
MAX_SEED = 2**32 - 1
MAX_GPU_SECONDS = 120
FRAMES_PER_SECOND = 44100 / 2048
# How batched_generate.py lays out its caches: (rows a line may have, prompt plus
# frames; lines decoded together; seconds per decode step). Steps measured 27, 23,
# 20 and 16 ms on the 48 GB slice; these leave about 1.4x headroom.
DECODE_LAYOUTS = ((1024, 16, 0.038), (2048, 8, 0.032), (4096, 4, 0.03), (8192, 1, 0.03))
SETUP_SECONDS = 12  # a new process, reference encoding and prompt prefill, with headroom
CODEC_SECONDS_PER_FRAME = 0.001


def _number(name, value, low, high, *, integer=False, low_open=False):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or (integer and int(value) != value)
        or value > high
        or (value <= low if low_open else value < low)
    ):
        bound = f"greater than {low}" if low_open else f"at least {low}"
        kind = "an integer " if integer else ""
        raise ValueError(f"{name} must be {kind}{bound} and at most {high}")


def _caption(value, name):
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string")
    value = value.strip()
    if len(value) > MAX_TEXT_CHARS:
        raise ValueError(f"{name} is limited to {MAX_TEXT_CHARS} characters")
    if "[" in value or "]" in value:
        # The prompt wraps the caption as "[caption] text"; brackets would split it.
        raise ValueError(f"{name} cannot contain square brackets; put inline tags in the text")
    return value


def validate_request(texts, caption, temperature, top_p, top_k, max_frames, seed, references):
    """Reject unbounded or malformed jobs before acquiring a ZeroGPU allocation.

    An item of ``texts`` is a string, or ``{"text": ..., "caption": ...}`` for a
    line with its own caption (an empty one for none) in place of ``caption``.
    ``references`` is a list of ``(audio_path, transcript)`` pairs; empty slots
    (no audio and no transcript) are dropped. Returns cleaned texts, the caption
    of each line and the reference pairs.
    """
    if not isinstance(texts, list) or not 1 <= len(texts) <= MAX_ITEMS:
        raise ValueError(f"texts must be a JSON list of 1–{MAX_ITEMS} strings")
    caption = _caption(caption or "", "The caption")
    items, texts, captions = texts, [], []
    for number, item in enumerate(items, start=1):
        own = None
        if isinstance(item, dict):
            if not set(item) <= {"text", "caption"}:
                raise ValueError(f"Item {number} may hold only a text and a caption")
            own, item = item.get("caption"), item.get("text")
        if not isinstance(item, str) or not item.strip():
            raise ValueError("Each text must be a non-empty string")
        texts.append(item.strip())
        captions.append(caption if own is None else _caption(own, f"The caption of item {number}"))
    if any(len(text) > MAX_TEXT_CHARS for text in texts):
        raise ValueError(f"Each text is limited to {MAX_TEXT_CHARS} characters")
    if sum(map(len, texts)) > MAX_TOTAL_CHARS:
        raise ValueError(f"A request is limited to {MAX_TOTAL_CHARS} characters")
    _number("temperature", temperature, 0, 2, low_open=True)
    _number("top_p", top_p, 0, 1, low_open=True)
    _number("top_k", top_k, 1, 100, integer=True)
    _number("max_frames", max_frames, 1, MAX_FRAMES, integer=True)
    _number("seed", seed, -1, MAX_SEED, integer=True)
    pairs = []
    for index, (audio, transcript) in enumerate(references, start=1):
        transcript = (transcript or "").strip()
        if bool(audio) != bool(transcript):
            raise ValueError(f"Reference {index} requires both audio and a transcript")
        if audio:
            if len(transcript) > MAX_TEXT_CHARS:
                raise ValueError(f"Reference {index} transcript is limited to {MAX_TEXT_CHARS} characters")
            pairs.append((audio, transcript))
    if len(pairs) > MAX_REFERENCES:
        raise ValueError(f"Use at most {MAX_REFERENCES} references")
    for value in (*texts, *captions, *(t for _, t in pairs)):
        if "<|speaker:" in value:
            raise ValueError("Speaker tags are added automatically; do not include them")
    return texts, captions, pairs


def gpu_seconds(
    texts, max_frames, transcripts=(), reference_seconds=0.0, *, caption="", captions=None,
):
    """ZeroGPU allocation for a request: what it takes if every line runs to max_frames.

    Lines decode together in rounds; how many fit a round depends on the rows of
    the longest prompt (estimated here from the line's text and caption, and the
    references) plus max_frames. ``captions`` holds one caption per line; without
    it every line carries ``caption``. Raises ValueError when the request cannot
    finish within MAX_GPU_SECONDS.
    """
    if captions is None:
        captions = [caption] * len(texts)
    # Each line's turn holds "[caption] " before its text.
    line_chars = max(
        len(text) + (len(own) + 3 if own.strip() else 0) for text, own in zip(texts, captions)
    )
    text_rows = 64 + 2 * (sum(map(len, transcripts)) + line_chars)
    rows = text_rows + reference_seconds * FRAMES_PER_SECOND + max_frames
    layout = next((layout for layout in DECODE_LAYOUTS if rows <= layout[0]), None)
    if layout is None:
        raise ValueError("The references and max_frames are too long to decode together")
    _, together, step_seconds = layout
    rounds = math.ceil(len(texts) / together)
    seconds = (
        SETUP_SECONDS
        + rounds * max_frames * step_seconds
        + len(texts) * max_frames * CODEC_SECONDS_PER_FRAME
    )
    if seconds > MAX_GPU_SECONDS:
        raise ValueError(
            f"{len(texts)} lines of up to {max_frames} frames could need {seconds:.0f} s of "
            f"GPU time (limit {MAX_GPU_SECONDS}); send fewer lines or lower max_frames"
        )
    return math.ceil(seconds)


def generate_batch(
    texts, captions, temperature, top_p, top_k, max_frames, seed, pairs,
    *, encode_reference, synthesize, sample_rate, synchronize=lambda: None,
    device_name="unknown", draw_seed=None,
):
    """Encode references once, then synthesize the lines, each with its own seed.

    ``captions`` holds each line's caption. ``encode_reference(path) -> tokens``
    and ``synthesize(texts, captions, transcripts, prompt_tokens, temperature,
    top_p, top_k, max_frames, seeds) -> ([(float waveform, finish_reason,
    frames[, ending])], profile)`` are supplied by the Space; an ``ending`` dict
    is added to the line's report. With ``seed == -1`` one base
    seed is drawn; line ``i`` uses ``base + i``.
    """
    synchronize()
    start = time.perf_counter()
    prompt_tokens = [encode_reference(audio) for audio, _ in pairs]
    transcripts = [transcript for _, transcript in pairs]
    synchronize()
    reference_seconds = time.perf_counter() - start
    if int(seed) == -1:
        base_seed = int(draw_seed()) if draw_seed else 0
    else:
        base_seed = int(seed)
    seeds = [(base_seed + index) % (MAX_SEED + 1) for index in range(len(texts))]
    generated, items = [], []
    generation_start = time.perf_counter()
    lines, profile = synthesize(
        texts, captions, transcripts, prompt_tokens, float(temperature),
        float(top_p), int(top_k), int(max_frames), seeds,
    )
    if len(lines) != len(texts):
        raise RuntimeError("The model returned a different number of lines")
    for index, (waveform, reason, frames, *ending) in enumerate(lines):
        waveform = np.asarray(waveform)
        if waveform.ndim != 1 or not waveform.size or not np.isfinite(waveform).all():
            raise RuntimeError(f"The model returned invalid audio for line {index + 1}")
        generated.append(np.round(np.clip(waveform, -1, 1) * 32767).astype("<i2"))
        items.append({
            "index": index, "seed": seeds[index], "caption": captions[index],
            "finish_reason": reason, "frames": int(frames),
            "audio_seconds": len(waveform) / sample_rate, **(ending[0] if ending else {}),
        })
    synchronize()
    end = time.perf_counter()
    return generated, {
        "schema_version": 1, "status": "done", "count": len(generated),
        "sample_rate": sample_rate, "gpu": device_name, "references": len(pairs),
        "base_seed": base_seed, "reference_seconds": reference_seconds,
        "generation_seconds": end - generation_start, "gpu_task_seconds": end - start,
        "profile": profile, "items": items,
    }


def attach_batch_api(demo, gpu_generate, sample_rate, validate_texts=None):
    """Add /synthesize_batch without replacing the upstream single-clip UI or API."""
    import io
    import wave

    import gradio as gr
    import soundfile as sf
    from gradio.processing_utils import save_bytes_to_cache

    # Share one GPU queue with the upstream single-clip endpoint.
    for function in demo.fns.values():
        function.concurrency_id = "drama-gpu"
        function.concurrency_limit = 1

    with demo:
        with gr.Accordion("Batch synthesis API", open=False):
            gr.Markdown(
                f"Generate up to {MAX_ITEMS} short lines with shared references. An item is a "
                'string, or {"text": ..., "caption": ...} for a line with its own caption. '
                "Lines are generated together in one GPU allocation; outputs follow input order."
            )
            texts = gr.JSON(value=["こんにちは。", "おやすみなさい。"], label="Texts (JSON list)")
            caption = gr.Textbox(value="", label="Caption for lines without their own (optional)")
            temperature = gr.Slider(0.01, 2, value=1.0, label="Temperature")
            top_p = gr.Slider(0.01, 1, value=0.9, label="Top-p")
            top_k = gr.Slider(1, 100, value=30, step=1, label="Top-k")
            max_frames = gr.Number(value=512, minimum=1, maximum=MAX_FRAMES, precision=0,
                                   label=f"Maximum frames per line (at most {MAX_FRAMES})")
            seed = gr.Number(value=-1, minimum=-1, precision=0, label="Base seed (-1 for random)")
            # Last of the inputs, so a client that does not send it gets the default.
            quiet_ending = gr.Checkbox(
                value=True, label="Quiet ending (end each line only once its voice has decayed)"
            )
            reference_inputs = []
            for number in range(1, MAX_REFERENCES + 1):
                with gr.Row():
                    audio = gr.Audio(type="filepath", label=f"Reference {number}")
                    transcript = gr.Textbox(label=f"Reference {number} transcript")
                reference_inputs.extend([audio, transcript])
            generate = gr.Button("Generate batch")
            files = gr.File(file_count="multiple", label="Generated WAV files")
            report = gr.JSON(label="Timing report (excludes queue and download)")

        def synthesize_batch(texts, caption, temperature, top_p, top_k, max_frames, seed, *rest):
            *refs, quiet_ending = rest
            try:
                if not isinstance(quiet_ending, bool):
                    raise ValueError("quiet_ending must be true or false")
                pairs = list(zip(refs[0::2], refs[1::2]))
                texts, captions, pairs = validate_request(
                    texts, caption, temperature, top_p, top_k, max_frames, seed, pairs,
                )
                reference_seconds = 0.0
                for audio, _ in pairs:
                    info = sf.info(audio)
                    if not 0 < info.duration <= MAX_REFERENCE_SECONDS:
                        raise ValueError(f"Each reference must be at most {MAX_REFERENCE_SECONDS} seconds")
                    if info.channels > 2 or info.samplerate > 192000:
                        raise ValueError("Use mono or stereo reference audio at up to 192 kHz")
                    reference_seconds += info.duration
                # Refuse a request that cannot finish before acquiring the GPU.
                gpu_seconds(
                    texts, max_frames, [t for _, t in pairs], reference_seconds,
                    captions=captions,
                )
                if validate_texts is not None:
                    for text, own in zip(texts, captions):
                        validate_texts(text, own, [t for _, t in pairs])
                audios, metrics = gpu_generate(
                    texts, captions, temperature, top_p, top_k, max_frames, seed, pairs,
                    quiet_ending,
                )
            except ValueError as exc:
                raise gr.Error(str(exc)) from exc
            paths = []
            for index, audio in enumerate(audios):
                buffer = io.BytesIO()
                with wave.open(buffer, "wb") as wav:
                    wav.setnchannels(1)
                    wav.setsampwidth(2)
                    wav.setframerate(sample_rate)
                    wav.writeframes(audio.tobytes())
                path = save_bytes_to_cache(buffer.getvalue(), f"response_{index + 1:04d}.wav", files.GRADIO_CACHE)
                files.temp_files.add(path)
                paths.append(path)
            return paths, metrics

        generate.click(
            synthesize_batch,
            inputs=[
                texts, caption, temperature, top_p, top_k, max_frames, seed, *reference_inputs,
                quiet_ending,
            ],
            outputs=[files, report], api_name="synthesize_batch",
            concurrency_id="drama-gpu", concurrency_limit=1,
        )
    return demo

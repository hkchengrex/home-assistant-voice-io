"""Conservative trimming and level normalization for response WAV assets."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import re
import wave

import numpy as np

@dataclass(frozen=True)
class ProcessingResult:
    samples: np.ndarray
    sample_rate: int
    channels: int
    input_seconds: float
    output_seconds: float
    trim_start_seconds: float
    trim_end_seconds: float
    gain_db: float
    speech_level_dbfs: float
    output_peak_dbfs: float
    pause_cut_seconds: float = 0.0


def _dbfs(value: float) -> float:
    return float(20.0 * np.log10(max(value, 1e-12)))


def _speaker_weighted(samples: np.ndarray, sample_rate: int, highpass_hz: float) -> np.ndarray:
    """``samples`` ([frames, channels]) as a small speaker reproduces them.

    A zero-phase second-order Butterworth high-pass, applied to the spectrum. It
    is used for measuring only; the output audio is never filtered.
    """
    if highpass_hz <= 0.0:
        return samples
    spectrum = np.fft.rfft(samples, axis=0)
    frequency = np.fft.rfftfreq(samples.shape[0], 1.0 / sample_rate)
    response = np.zeros_like(frequency)
    response[1:] = 1.0 / np.sqrt(1.0 + (highpass_hz / frequency[1:]) ** 4)
    return np.fft.irfft(spectrum * response[:, np.newaxis], n=samples.shape[0], axis=0)


def trim_and_normalize(
    samples: np.ndarray,
    sample_rate: int,
    *,
    silence_dbfs: float = -38.0,
    onset_dbfs: float = -50.0,
    target_speech_dbfs: float = -21.0,
    weighting_highpass_hz: float = 400.0,
    peak_dbfs: float = -1.0,
    frame_ms: int = 10,
    padding_ms: int = 20,
    max_pause_seconds: float | None = None,
    pause_dbfs: float = -70.0,
) -> ProcessingResult:
    """Trim only leading silence and normalize the speaker-weighted speech level.

    Speech is audio above ``silence_dbfs``. Its level is the RMS of those frames
    after a high-pass at ``weighting_highpass_hz``, so a low hum and a bright word
    play equally loud on a small speaker that reproduces little below it; 0
    measures the full band. The gain never lifts the peak above ``peak_dbfs``.

    A quieter opening sound before the speech (a
    breath, a sigh, a soft consonant) is kept: the output starts ``padding_ms``
    before the first sustained audio above ``onset_dbfs``.

    With ``max_pause_seconds``, each silence inside the line (frames below
    ``pause_dbfs``, far quieter than the trim threshold so a word's decay stays)
    that is longer than that is shortened to it by removing its middle. The
    ending is never touched.
    """
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    source = np.asarray(samples, dtype=np.float32)
    was_mono = source.ndim == 1
    if was_mono:
        source = source[:, np.newaxis]
    if source.ndim != 2 or source.shape[0] == 0 or source.shape[1] == 0:
        raise ValueError("samples must contain one or more audio frames")

    frame_length = max(1, round(sample_rate * frame_ms / 1000))
    frame_count = int(np.ceil(source.shape[0] / frame_length))
    padded = np.pad(source, ((0, frame_count * frame_length - source.shape[0]), (0, 0)))
    frames = padded.reshape(frame_count, frame_length, source.shape[1])
    frame_rms = np.sqrt(np.mean(frames * frames, axis=(1, 2)) + 1e-12)
    active = np.flatnonzero(frame_rms >= 10.0 ** (silence_dbfs / 20.0))
    if active.size == 0:
        raise ValueError("WAV contains no audio above the silence threshold")

    onset_window_frames = max(1, round(50 / frame_ms))

    def first_sustained(threshold_dbfs: float) -> int | None:
        """The first frame from which nearly all of the next 50 ms is above the threshold."""
        mask = frame_rms >= 10.0 ** (threshold_dbfs / 20.0)
        sustained = np.convolve(
            mask.astype(np.int16), np.ones(onset_window_frames, dtype=np.int16), mode="valid",
        )
        candidates = np.flatnonzero(sustained >= max(1, onset_window_frames - 1))
        # A window may open on a quiet frame; the sound starts at its first loud one.
        return int(np.flatnonzero(mask[candidates[0]:])[0] + candidates[0]) if candidates.size else None

    speech_start_frame = first_sustained(silence_dbfs)
    if speech_start_frame is None:
        speech_start_frame = int(active[0])
    # A click or a single noisy frame is not an opening sound; sustained quiet audio is.
    onset_frame = first_sustained(min(onset_dbfs, silence_dbfs))
    start_frame = speech_start_frame if onset_frame is None else min(onset_frame, speech_start_frame)
    padding = round(sample_rate * padding_ms / 1000)
    output_start = max(0, start_frame * frame_length - padding)
    # The ending is intentionally inviolate. Generated response lines may finish
    # quietly, and an energy gate cannot safely distinguish that from silence.
    output_end = source.shape[0]
    trimmed = source[output_start:output_end].copy()
    pause_cut = 0
    if max_pause_seconds is not None:
        trimmed, pause_cut = _shorten_pauses(
            trimmed, frame_length, keep=round(sample_rate * max_pause_seconds), floor=10.0 ** (pause_dbfs / 20.0),
        )

    weighted = _speaker_weighted(padded, sample_rate, weighting_highpass_hz)
    active_samples = weighted.reshape(frames.shape)[active]
    speech_level = float(np.sqrt(np.mean(active_samples * active_samples) + 1e-12))
    desired_gain = 10.0 ** (target_speech_dbfs / 20.0) / speech_level
    source_peak = float(np.max(np.abs(trimmed)))
    peak_limit = 10.0 ** (peak_dbfs / 20.0)
    peak_gain = peak_limit / max(source_peak, 1e-12)
    gain = min(desired_gain, peak_gain)
    normalized = np.clip(trimmed * gain, -peak_limit, peak_limit).astype(np.float32)

    output = normalized[:, 0] if was_mono else normalized
    output_peak = float(np.max(np.abs(normalized)))
    return ProcessingResult(
        samples=output,
        sample_rate=sample_rate,
        channels=source.shape[1],
        input_seconds=source.shape[0] / sample_rate,
        output_seconds=normalized.shape[0] / sample_rate,
        trim_start_seconds=output_start / sample_rate,
        trim_end_seconds=(source.shape[0] - output_end) / sample_rate,
        gain_db=_dbfs(gain),
        speech_level_dbfs=_dbfs(speech_level * gain),
        output_peak_dbfs=_dbfs(output_peak),
        pause_cut_seconds=pause_cut / sample_rate,
    )


def _shorten_pauses(
    samples: np.ndarray, frame_length: int, *, keep: int, floor: float
) -> tuple[np.ndarray, int]:
    """Shorten runs of quiet frames between louder ones to ``keep`` samples.

    ``samples`` is [frames, channels]. Half of ``keep`` stays on each side of a
    cut, so the cut lies inside the silence. Returns the samples and how many
    were removed.
    """
    count = samples.shape[0] // frame_length
    frames = samples[: count * frame_length].reshape(count, frame_length, -1)
    frame_rms = np.sqrt(np.mean(frames * frames, axis=(1, 2)) + 1e-12)
    loud = np.flatnonzero(frame_rms >= floor)
    if loud.size < 2:
        return samples, 0
    mask = np.ones(samples.shape[0], dtype=bool)
    # Gaps between consecutive loud frames: internal pauses only.
    for before, after in zip(loud[:-1], loud[1:]):
        start, end = (before + 1) * frame_length, after * frame_length
        if end - start > keep:
            mask[start + keep // 2 : end - (keep - keep // 2)] = False
    removed = int(samples.shape[0] - np.count_nonzero(mask))
    return (samples[mask], removed) if removed else (samples, 0)


def process_wav(
    path: Path, output_path: Path | None = None, *, max_pause_seconds: float | None = None
) -> ProcessingResult:
    """Process a PCM16 WAV while preserving sample rate, channels, and its ending."""
    with wave.open(str(path), "rb") as wav_file:
        channels = wav_file.getnchannels()
        sample_width = wav_file.getsampwidth()
        sample_rate = wav_file.getframerate()
        compression = wav_file.getcomptype()
        raw = wav_file.readframes(wav_file.getnframes())
    if sample_width != 2 or compression != "NONE":
        raise ValueError(f"{path} must be uncompressed 16-bit PCM WAV")

    samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        samples = samples.reshape(-1, channels)
    result = trim_and_normalize(samples, sample_rate, max_pause_seconds=max_pause_seconds)
    output = result.samples
    if output.ndim == 1:
        output = output[:, np.newaxis]
    pcm = np.round(np.clip(output, -1.0, 1.0) * 32767.0).astype("<i2")

    destination = output_path or path
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".tmp.wav")
    try:
        with wave.open(str(temporary), "wb") as wav_file:
            wav_file.setnchannels(result.channels)
            wav_file.setsampwidth(2)
            wav_file.setframerate(result.sample_rate)
            wav_file.writeframes(pcm.tobytes())
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return result


def _natural_key(path: Path) -> list[str | int]:
    return [
        int(part) if part.isdigit() else part.casefold()
        for part in re.split(r"(\d+)", path.name)
    ]


def publish_asset_library(
    directory: Path, *, prefixes: set[str]
) -> list[tuple[Path, ProcessingResult]]:
    """Publish categorized source WAVs as the flat groups used by the listener."""
    published: list[tuple[Path, ProcessingResult]] = []
    for source_dir in sorted(
        path
        for path in directory.iterdir()
        if path.is_dir() and path.name in prefixes
    ):
        sources = sorted(source_dir.glob("*.wav"), key=_natural_key)
        if not sources:
            continue
        prefix = source_dir.name
        destinations: set[Path] = set()
        for index, source in enumerate(sources, start=1):
            destination = directory / f"{prefix}_{index}.wav"
            result = process_wav(source, destination)
            published.append((destination, result))
            destinations.add(destination)
        for stale in directory.glob(f"{prefix}_*.wav"):
            # Review Studio manages these explicitly; CLI publishing must preserve them.
            if stale.name.startswith(f"{prefix}_studio_"):
                continue
            if stale not in destinations:
                stale.unlink()
    return published


def main() -> None:
    parser = argparse.ArgumentParser(description="Trim and normalize response WAVs")
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--publish",
        action="store_true",
        help="publish each categorized subfolder as a flat response group",
    )
    parser.add_argument(
        "--prefix",
        action="append",
        default=[],
        help="response subfolder to publish; repeat for multiple groups",
    )
    args = parser.parse_args()
    processed = (
        publish_asset_library(args.directory, prefixes=set(args.prefix))
        if args.publish
        else [(path, process_wav(path)) for path in sorted(args.directory.glob("*.wav"))]
    )
    for path, result in processed:
        print(
            f"{path.name}: {result.input_seconds:.2f}s -> "
            f"{result.output_seconds:.2f}s, gain={result.gain_db:+.1f}dB, "
            f"speech={result.speech_level_dbfs:.1f}dBFS, "
            f"peak={result.output_peak_dbfs:.1f}dBFS"
        )


if __name__ == "__main__":
    main()

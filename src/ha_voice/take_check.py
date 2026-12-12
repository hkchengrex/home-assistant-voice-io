"""Local checks that a generated take says its line: transcript diff and signal checks.

``check_take`` transcribes the raw take with a ``Transcriber`` (faster-whisper in
production, a fake in tests), compares the transcript with the line in kana, and
measures the raw audio. The result says pass / warn / fail with located issues and
a morpheme-level diff for the review page.

The checker packages (faster-whisper, fugashi, unidic-lite) form the optional
``check`` extra and are imported lazily, so this module imports without them.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from functools import lru_cache
import importlib.util
import itertools
import math
import os
from pathlib import Path
import re
import sys
import threading
import time
from typing import Any, Protocol
import unicodedata

import numpy as np

from .drama_generation import _INLINE_TAG, inline_tags, known_tags

CHECKER_VERSION = "4"

STATUSES = ("pass", "warn", "fail")
SEVERITIES = ("info", "warn", "fail")
DIFF_OPS = ("equal", "missing", "extra", "substitute", "nonverbal")
ISSUE_KINDS = (
    "silent", "frame_limit", "missing_start", "missing_end", "missing_middle",
    "extra", "substitute", "nonverbal_dropped", "nonverbal_changed", "abrupt_end",
    "clipping", "long_silence", "unknown_tag", "high_pitch",
)
ASR_MODEL = "large-v3"
ASR_DEVICES = ("cpu", "cuda")
# Documented tags that stand for a sound event rather than a manner of speaking.
# Each leaves a slot in the line where a heard laugh, sigh or breath is expected.
SOUND_TAGS: frozenset[str] = frozenset({
    "あくび", "うめき声", "くすくす笑い", "しゃっくり", "すすり泣き", "ため息", "リップノイズ",
    "叫び", "吐息", "含み笑い", "咆哮", "咳払い", "唸り声", "唾液の音", "嗚咽", "寝息", "寝言",
    "小さな悲鳴", "息をのむ", "息をのむ音", "息を吐き出す", "息を吐き出す音", "息を吐く音",
    "息を吸う音", "息切れ", "息遣い", "悲鳴", "感嘆の声", "水音", "泣き叫び", "深い溜息",
    "甲高い笑い声", "疑問の声", "相槌", "笑い", "笑い声", "絶叫", "舌なめずり", "舌打ち",
    "苦しげな息遣い", "荒い息遣い", "高笑い", "鼻で笑う", "鼻をすする音", "鼻を鳴らす",
    "鼻を鳴らす音",
})

INSTALL_HINT = 'Take checking needs the check extra: pip install "voice-io[check]"'

# Thresholds. Any change to these, to normalization or to issue kinds bumps
# CHECKER_VERSION.
ASR_SAMPLE_RATE = 16_000
FRAME_SECONDS = 0.010
SPEECH_DBFS = -50.0
MIN_SPEECH_SECONDS = 0.150
HALLUCINATION_NO_SPEECH = 0.5
EDGE_MISSING_FAIL = 2
MIDDLE_RUN_FAIL = 3
MIDDLE_TOTAL_FLOOR = 3
MIDDLE_TOTAL_RATIO = 0.20
EXTRA_FLOOR = 4
EXTRA_RATIO = 0.25
ABRUPT_TAIL_SECONDS = 0.030
ABRUPT_DBFS = -35.0
ABRUPT_SPEECH_END_SECONDS = 0.050
CLIP_LEVEL = 0.999
CLIP_RATIO = 0.001
INTERNAL_GAP_SECONDS = 1.2
TRAILING_SILENCE_SECONDS = 1.0
DBFS_FLOOR = -120.0
# Pitch (YIN): the median over voiced 25 ms windows, one every 10 ms.
PITCH_MIN_HZ = 80.0
PITCH_MAX_HZ = 1000.0
PITCH_WINDOW_SECONDS = 0.025
PITCH_APERIODICITY = 0.15
PITCH_MIN_VOICED_SECONDS = 0.15
LATIN_WORD_DIFFERENT_RATIO = 0.5
READING_CHOICES = 64

# Whole tokens (or runs of tokens), by hiragana reading of a kana-only surface,
# that are nonverbal even when the dictionary does not tag them as interjections.
NONVERBAL_WORDS: frozenset[str] = frozenset({
    "ふふ", "ふふふ", "うふ", "うふふ", "ふふっ", "うふふっ", "あは", "あはは", "あははは",
    "えへ", "えへへ", "へへ", "へへへ", "はは", "ははは", "ははっ", "くすっ", "くすくす",
    "ふっ", "ふう", "ふー", "はあ", "はぁ", "ふあ", "ふぁ", "うーん", "うーむ", "んー", "んん",
    "えっと", "えーと", "えーっと", "ええと", "あのー", "えー", "あー", "うー",
})
_LAUGHS = frozenset({
    "ふふ", "ふふふ", "うふ", "うふふ", "ふふっ", "うふふっ", "あは", "あはは", "あははは", "えへ",
    "えへへ", "へへ", "へへへ", "はは", "ははは", "ははっ", "くすっ", "くすくす", "ふっ",
})
# UniDic tags these 感動詞 too, but they are words of the line (greetings, thanks,
# yes and no), so dropping one is a real omission, not a nonverbal difference.
LEXICAL_INTERJECTIONS: frozenset[str] = frozenset({
    "はい", "いいえ", "いえ", "うん", "ええ", "おはよう", "こんにちは", "こんばんは", "さようなら",
    "さよなら", "ありがとう", "もしもし", "おめでとう", "どういたしまして", "よろしく",
})
# What Whisper writes for silence or noise (learned from subtitled video).
_HALLUCINATIONS = (
    "ご視聴ありがとうございました", "ご清聴ありがとうございました",
    "最後までご視聴いただきありがとうございました", "最後までご視聴ありがとうございました",
    "チャンネル登録よろしくお願いします", "チャンネル登録お願いします",
    "チャンネル登録よろしくお願いいたします",
)
_HALLUCINATION = re.compile("(?:" + "|".join(map(re.escape, _HALLUCINATIONS)) + ")+")
_ANNOTATION = re.compile(r"[（(][^（）()]*[）)]|[\[［【][^\[\]［］【】]*[\]］】]|[♪♫♬♩]")
_PUNCTUATION_POS = frozenset({"補助記号", "空白"})
_KANA_ONLY = re.compile(r"[ぁ-ゟァ-ヺー]+")

_VOWEL_ROWS = {
    "a": "あかさたなはまやらわがざだばぱぁゃゎ",
    "i": "いきしちにひみりぎじぢびぴぃ",
    "u": "うくすつぬふむゆるぐずづぶぷぅゅゔ",
    "e": "えけせてねへめれげぜでべぺぇ",
    "o": "おこそとのほもよろをごぞどぼぽぉょ",
}
_VOWEL = {char: vowel for vowel, chars in _VOWEL_ROWS.items() for char in chars}
# A vowel kana after a mora with one of these vowels only lengthens that mora.
_LENGTHENS = {
    "あ": "a", "い": "ie", "う": "uo", "え": "e", "お": "o",
    "ぁ": "a", "ぃ": "i", "ぅ": "u", "ぇ": "e", "ぉ": "o",
}
_DIGITS = "〇一二三四五六七八九"

# Alignment costs: unit edits, scaled so that absorbable edits (one less) only
# break ties between equally short alignments; elastic kana are (almost) free.
_COST_UNIT = 1000
_COST_ABSORB = 999
_COST_ELASTIC = 1

_tagger_lock = threading.Lock()


class CheckerUnavailable(RuntimeError):
    """The optional checker dependencies or the ASR model cannot be loaded."""


@dataclass(frozen=True)
class Segment:
    start: float
    end: float
    text: str
    no_speech_prob: float
    avg_logprob: float


@dataclass(frozen=True)
class Transcript:
    text: str
    segments: tuple[Segment, ...] = ()


class Transcriber(Protocol):
    name: str

    def transcribe(self, samples: np.ndarray, sample_rate: int) -> Transcript: ...


@dataclass(frozen=True)
class DiffSegment:
    op: str
    expected: str
    heard: str
    issue: int | None = None


@dataclass(frozen=True)
class Issue:
    kind: str
    severity: str
    detail: str
    expected_span: tuple[int, int] | None = None
    heard_span: tuple[int, int] | None = None
    seconds: tuple[float, float] | None = None


@dataclass(frozen=True)
class AudioStats:
    duration: float
    speech_start: float | None
    speech_end: float | None
    peak_dbfs: float
    end_dbfs: float
    # Median pitch of the voiced part, or None when too little of the take is voiced.
    pitch_hz: float | None = None
    voiced_seconds: float = 0.0


@dataclass(frozen=True)
class AsrInfo:
    transcriber: str
    seconds: float
    no_speech_prob: float
    avg_logprob: float


def _pair(value: Any, kind: type) -> tuple | None:
    if value is None:
        return None
    first, second = value
    return (kind(first), kind(second))


def _optional_float(value: Any) -> float | None:
    return None if value is None else float(value)


@dataclass(frozen=True)
class CheckResult:
    version: str
    status: str
    expected_text: str
    heard_text: str
    expected_kana: str
    heard_kana: str
    diff: tuple[DiffSegment, ...]
    issues: tuple[Issue, ...]
    audio: AudioStats
    asr: AsrInfo
    finish_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready dict in the documented shape (tuples become lists)."""
        def listed(value: tuple | None) -> list | None:
            return None if value is None else list(value)

        return {
            "version": self.version,
            "status": self.status,
            "expected_text": self.expected_text,
            "heard_text": self.heard_text,
            "expected_kana": self.expected_kana,
            "heard_kana": self.heard_kana,
            "diff": [
                {"op": s.op, "expected": s.expected, "heard": s.heard, "issue": s.issue}
                for s in self.diff
            ],
            "issues": [
                {
                    "kind": i.kind, "severity": i.severity, "detail": i.detail,
                    "expected_span": listed(i.expected_span),
                    "heard_span": listed(i.heard_span),
                    "seconds": listed(i.seconds),
                }
                for i in self.issues
            ],
            "audio": {
                "duration": self.audio.duration,
                "speech_start": self.audio.speech_start,
                "speech_end": self.audio.speech_end,
                "peak_dbfs": self.audio.peak_dbfs,
                "end_dbfs": self.audio.end_dbfs,
                "pitch_hz": self.audio.pitch_hz,
                "voiced_seconds": self.audio.voiced_seconds,
            },
            "asr": {
                "transcriber": self.asr.transcriber,
                "seconds": self.asr.seconds,
                "no_speech_prob": self.asr.no_speech_prob,
                "avg_logprob": self.asr.avg_logprob,
            },
            "finish_reason": self.finish_reason,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CheckResult":
        audio, asr = data["audio"], data["asr"]
        return cls(
            version=str(data["version"]),
            status=str(data["status"]),
            expected_text=str(data["expected_text"]),
            heard_text=str(data["heard_text"]),
            expected_kana=str(data["expected_kana"]),
            heard_kana=str(data["heard_kana"]),
            diff=tuple(
                DiffSegment(
                    op=str(s["op"]), expected=str(s["expected"]), heard=str(s["heard"]),
                    issue=None if s["issue"] is None else int(s["issue"]),
                )
                for s in data["diff"]
            ),
            issues=tuple(
                Issue(
                    kind=str(i["kind"]), severity=str(i["severity"]), detail=str(i["detail"]),
                    expected_span=_pair(i["expected_span"], int),
                    heard_span=_pair(i["heard_span"], int),
                    seconds=_pair(i["seconds"], float),
                )
                for i in data["issues"]
            ),
            audio=AudioStats(
                duration=float(audio["duration"]),
                speech_start=_optional_float(audio["speech_start"]),
                speech_end=_optional_float(audio["speech_end"]),
                peak_dbfs=float(audio["peak_dbfs"]),
                end_dbfs=float(audio["end_dbfs"]),
                # Results from before checker version 4 have no pitch.
                pitch_hz=_optional_float(audio.get("pitch_hz")),
                voiced_seconds=float(audio.get("voiced_seconds", 0.0)),
            ),
            asr=AsrInfo(
                transcriber=str(asr["transcriber"]),
                seconds=float(asr["seconds"]),
                no_speech_prob=float(asr["no_speech_prob"]),
                avg_logprob=float(asr["avg_logprob"]),
            ),
            finish_reason=data["finish_reason"],
        )


# ------------------------------------------------------------------------- ASR


_cuda_library_dirs: list[str] = []
_cuda_dll_handles: list[Any] = []  # kept open: closing one removes its directory again


def _nvidia_library_dirs() -> list[Path]:
    """The ``bin`` folders of the installed NVIDIA wheels (``site-packages/nvidia/*/bin``)."""
    try:
        spec = importlib.util.find_spec("nvidia")
    except (ImportError, ValueError):
        return []
    roots = list(spec.submodule_search_locations or ()) if spec is not None else []
    return sorted({path for root in roots for path in Path(root).glob("*/bin") if path.is_dir()})


def _register_cuda_libraries() -> list[str]:
    """Let CTranslate2 load the CUDA 12 cuBLAS and cuDNN DLLs of the NVIDIA wheels.

    On Windows the ``check`` extra installs ``nvidia-cublas-cu12`` and
    ``nvidia-cudnn-cu12``, whose DLLs sit in ``site-packages/nvidia/*/bin`` where
    Windows does not look. Each folder is added as a DLL directory and to the front of
    ``PATH``: cuDNN loads its sub-libraries by name, which only ``PATH`` reaches. This
    runs before CTranslate2 first needs CUDA, is idempotent, and does nothing on other
    platforms, where CUDA comes from the system. Returns the folders registered so far.
    """
    if sys.platform != "win32":
        return []
    added = []
    for directory in map(str, _nvidia_library_dirs()):
        if directory in _cuda_library_dirs:
            continue
        _cuda_dll_handles.append(os.add_dll_directory(directory))
        _cuda_library_dirs.append(directory)
        added.append(directory)
    if added:
        os.environ["PATH"] = os.pathsep.join([*added, os.environ.get("PATH", "")]).rstrip(os.pathsep)
    return list(_cuda_library_dirs)


class _WhisperTranscriber:
    def __init__(self, device: str, cpu_threads: int) -> None:
        self._cuda_libraries = _register_cuda_libraries()
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise CheckerUnavailable(INSTALL_HINT) from exc
        compute_type = "int8" if device == "cpu" else "float16"
        options = {"device": device, "compute_type": compute_type, "cpu_threads": cpu_threads,
                   "num_workers": 1}
        try:
            try:
                # Use the cached model without asking Hugging Face; download only once.
                self._model = WhisperModel(ASR_MODEL, local_files_only=True, **options)
            except Exception:
                self._model = WhisperModel(ASR_MODEL, **options)
        except Exception as exc:  # download, CTranslate2 or CUDA failure
            raise CheckerUnavailable(
                f"Could not load faster-whisper {ASR_MODEL} on {device}: {exc}"
            ) from exc
        if device == "cuda":
            self._warm_up()
        self.name = f"faster-whisper:{ASR_MODEL}:{device}:{compute_type}"
        self._lock = threading.Lock()

    def _warm_up(self) -> None:
        # A CUDA install without cuBLAS/cuDNN loads the model but fails on the first
        # transcription and can hang on the next; run one now so it fails at load.
        try:
            segments, _info = self._model.transcribe(
                np.zeros(ASR_SAMPLE_RATE // 2, dtype=np.float32), language="ja", beam_size=1,
                temperature=0.0, condition_on_previous_text=False, vad_filter=False,
            )
            for _segment in segments:
                pass
        except Exception as exc:
            self._model = None
            if sys.platform != "win32":
                remedy = "install the CUDA 12 cuBLAS and cuDNN libraries that CTranslate2 needs"
            elif self._cuda_libraries:
                remedy = ("check the GPU driver supports CUDA 12 and reinstall the check extra "
                          f"(its NVIDIA libraries are in {', '.join(self._cuda_libraries)})")
            else:
                remedy = ("install the check extra again: on Windows it brings the CUDA 12 "
                          "cuBLAS and cuDNN wheels, and none are installed")
            raise CheckerUnavailable(
                f"faster-whisper {ASR_MODEL} loaded on CUDA but could not run ({exc}). "
                f"Switch the checker back to CPU, or {remedy}."
            ) from exc

    def transcribe(self, samples: np.ndarray, sample_rate: int) -> Transcript:
        if sample_rate != ASR_SAMPLE_RATE:
            raise ValueError(f"Whisper needs {ASR_SAMPLE_RATE} Hz audio, got {sample_rate} Hz")
        with self._lock:
            segments, _info = self._model.transcribe(
                np.asarray(samples, dtype=np.float32), language="ja", beam_size=5,
                temperature=0.0, condition_on_previous_text=False, vad_filter=False,
                initial_prompt=None,
            )
            found = tuple(
                Segment(
                    start=float(s.start), end=float(s.end), text=str(s.text),
                    no_speech_prob=float(s.no_speech_prob), avg_logprob=float(s.avg_logprob),
                )
                for s in segments
            )
        return Transcript(text="".join(s.text for s in found).strip(), segments=found)


def whisper_transcriber(device: str = "cpu", cpu_threads: int = 4) -> Transcriber:
    """faster-whisper large-v3, Japanese, deterministic; imported lazily, loaded now."""
    if device not in ASR_DEVICES:
        raise ValueError(f"The ASR device must be one of: {', '.join(ASR_DEVICES)}")
    if isinstance(cpu_threads, bool) or not isinstance(cpu_threads, int) or cpu_threads < 1:
        raise ValueError("cpu_threads must be a positive integer")
    _tagger()  # the kana comparison needs the same extra; fail before loading the model
    return _WhisperTranscriber(device, cpu_threads)


# ----------------------------------------------------------------------- audio


def _read_wav(path: Path) -> tuple[np.ndarray, int]:
    """Float32 samples shaped ``(frames, channels)`` and the rate, from a PCM or float WAV."""
    try:
        data = Path(path).read_bytes()
    except OSError as exc:
        raise ValueError(f"Cannot read the take audio {path}: {exc}") from exc
    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError(f"{path} is not a WAV file")
    fmt = pcm = None
    position = 12
    while position + 8 <= len(data):
        chunk = data[position:position + 4]
        size = int.from_bytes(data[position + 4:position + 8], "little")
        body = data[position + 8:min(len(data), position + 8 + size)]
        if chunk == b"fmt ":
            fmt = body
        elif chunk == b"data":
            pcm = body
        position += 8 + size + (size & 1)
    if fmt is None or pcm is None or len(fmt) < 16:
        raise ValueError(f"{path} has no WAV format or data chunk")
    encoding = int.from_bytes(fmt[0:2], "little")
    channels = int.from_bytes(fmt[2:4], "little")
    rate = int.from_bytes(fmt[4:8], "little")
    bits = int.from_bytes(fmt[14:16], "little")
    if encoding == 0xFFFE and len(fmt) >= 26:
        encoding = int.from_bytes(fmt[24:26], "little")
    width = bits // 8
    if channels < 1 or rate < 1 or width < 1 or bits % 8:
        raise ValueError(f"{path} has an invalid WAV format")
    raw = pcm[:len(pcm) - len(pcm) % (width * channels)]
    if encoding == 1 and width == 1:
        samples = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif encoding == 1 and width == 2:
        samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif encoding == 1 and width == 3:
        triples = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        values = triples[:, 0] | (triples[:, 1] << 8) | (triples[:, 2] << 16)
        values = np.where(values >= 1 << 23, values - (1 << 24), values)
        samples = values.astype(np.float32) / float(1 << 23)
    elif encoding == 1 and width == 4:
        samples = (np.frombuffer(raw, dtype="<i4") / 2.0**31).astype(np.float32)
    elif encoding == 3 and width in (4, 8):
        samples = np.frombuffer(raw, dtype="<f4" if width == 4 else "<f8").astype(np.float32)
        samples = np.nan_to_num(samples, nan=0.0, posinf=1.0, neginf=-1.0)
    else:
        raise ValueError(f"{path} uses an unsupported WAV encoding ({encoding}, {bits} bit)")
    return samples.reshape(-1, channels), rate


def _resample(samples: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    """Band-limited resampling of a short clip through the FFT."""
    if source_rate == target_rate or samples.size == 0:
        return samples.astype(np.float32, copy=True)
    length = max(1, round(samples.size * target_rate / source_rate))
    spectrum = np.fft.rfft(samples.astype(np.float64))
    bins = length // 2 + 1
    if bins <= spectrum.size:
        spectrum = spectrum[:bins]
    else:
        spectrum = np.concatenate([spectrum, np.zeros(bins - spectrum.size, spectrum.dtype)])
    return (np.fft.irfft(spectrum, length) * (length / samples.size)).astype(np.float32)


def _dbfs(value: float) -> float:
    if value <= 0:
        return DBFS_FLOOR
    return max(DBFS_FLOOR, 20.0 * math.log10(value))


@dataclass(frozen=True)
class _Signal:
    stats: AudioStats
    loud_seconds: float
    gaps: tuple[tuple[float, float], ...]
    clipped_ratio: float
    clipped_seconds: tuple[float, float] | None


def _measure(samples: np.ndarray, rate: int) -> _Signal:
    """Level statistics of the raw take in 10 ms frames (all channels)."""
    frames = samples.shape[0]
    if frames == 0:
        return _Signal(AudioStats(0.0, None, None, DBFS_FLOOR, DBFS_FLOOR), 0.0, (), 0.0, None)
    duration = frames / rate
    power = np.mean(np.square(samples.astype(np.float64)), axis=1)
    frame = max(1, round(rate * FRAME_SECONDS))
    count = math.ceil(frames / frame)
    padded = np.zeros(count * frame)
    padded[:frames] = power
    sizes = np.full(count, frame, dtype=np.float64)
    sizes[-1] = frames - frame * (count - 1)
    level = 10.0 * np.log10(np.maximum(padded.reshape(count, frame).sum(axis=1) / sizes, 1e-30))
    loud = np.flatnonzero(level > SPEECH_DBFS)
    speech_start = speech_end = None
    gaps: list[tuple[float, float]] = []
    if loud.size:
        speech_start = float(loud[0] * frame / rate)
        speech_end = float(min(duration, (loud[-1] + 1) * frame / rate))
        for before, after in zip(loud[:-1], loud[1:]):
            if after - before > 1:
                gaps.append((float((before + 1) * frame / rate), float(after * frame / rate)))
    magnitude = np.abs(samples)
    tail = power[-max(1, round(rate * ABRUPT_TAIL_SECONDS)):]
    clipped_frames = np.flatnonzero(np.any(magnitude >= CLIP_LEVEL, axis=1))
    clipped_seconds = None
    if clipped_frames.size:
        clipped_seconds = (round(float(clipped_frames[0] / rate), 3),
                           round(float((clipped_frames[-1] + 1) / rate), 3))
    stats = AudioStats(
        duration=round(duration, 3),
        speech_start=None if speech_start is None else round(speech_start, 3),
        speech_end=None if speech_end is None else round(speech_end, 3),
        peak_dbfs=round(_dbfs(float(magnitude.max())), 1),
        end_dbfs=round(_dbfs(math.sqrt(float(tail.mean()))), 1),
    )
    return _Signal(
        stats=stats,
        loud_seconds=float(sizes[loud].sum() / rate),
        gaps=tuple(gaps),
        clipped_ratio=float(np.count_nonzero(magnitude >= CLIP_LEVEL) / magnitude.size),
        clipped_seconds=clipped_seconds,
    )


def _pitch(mono: np.ndarray, rate: int) -> tuple[float | None, float]:
    """Median pitch in Hz of the voiced frames, and how many seconds are voiced.

    YIN (de Cheveigné and Kawahara, 2002): a frame is voiced when its normalized
    difference function dips below PITCH_APERIODICITY; its period is the first
    such dip. The pitch is None when less than PITCH_MIN_VOICED_SECONDS is voiced,
    which is too little to tell.
    """
    window = round(rate * PITCH_WINDOW_SECONDS)
    hop = max(1, round(rate * FRAME_SECONDS))
    shortest, longest = max(2, int(rate / PITCH_MAX_HZ)), int(rate / PITCH_MIN_HZ)
    size = window + longest
    if mono.shape[0] < size:
        return None, 0.0
    frames = np.lib.stride_tricks.sliding_window_view(mono.astype(np.float64), size)[::hop]
    head = frames[:, :window]
    loud = np.sqrt(np.mean(np.square(head), axis=1)) > 10.0 ** (SPEECH_DBFS / 20.0)
    difference = np.empty((frames.shape[0], longest + 1))
    difference[:, 0] = 0.0
    for lag in range(1, longest + 1):
        difference[:, lag] = np.sum(np.square(head - frames[:, lag:lag + window]), axis=1)
    running = np.cumsum(difference[:, 1:], axis=1) / np.arange(1, longest + 1)
    normalized = np.ones_like(difference)
    np.divide(difference[:, 1:], running, out=normalized[:, 1:], where=running > 0)
    pitches: list[float] = []
    for row in normalized[loud]:
        below = np.flatnonzero(row[shortest:longest] < PITCH_APERIODICITY)
        if not below.size:
            continue
        lag = int(below[0]) + shortest
        while lag + 1 < longest and row[lag + 1] < row[lag]:
            lag += 1
        # Parabolic interpolation around the dip refines the period.
        before, at, after = row[lag - 1], row[lag], row[lag + 1]
        curve = before - 2.0 * at + after
        shift = 0.5 * (before - after) / curve if curve > 0 else 0.0
        pitches.append(rate / (lag + float(np.clip(shift, -1.0, 1.0))))
    voiced = len(pitches) * hop / rate
    if voiced < PITCH_MIN_VOICED_SECONDS:
        return None, voiced
    return float(np.median(pitches)), voiced


def _signal_issues(signal: _Signal) -> list[Issue]:
    stats = signal.stats
    issues: list[Issue] = []
    if (stats.speech_end is not None and stats.end_dbfs > ABRUPT_DBFS
            and stats.duration - stats.speech_end <= ABRUPT_SPEECH_END_SECONDS):
        issues.append(Issue(
            "abrupt_end", "warn", "The audio stops while still loud; the last sound may be cut.",
            seconds=(round(max(0.0, stats.duration - ABRUPT_TAIL_SECONDS), 3), stats.duration),
        ))
    if signal.clipped_ratio > CLIP_RATIO:
        issues.append(Issue(
            "clipping", "warn",
            f"{signal.clipped_ratio * 100:.2f} % of the samples are clipped at full scale.",
            seconds=signal.clipped_seconds,
        ))
    for start, end in signal.gaps:
        if end - start > INTERNAL_GAP_SECONDS:
            issues.append(Issue(
                "long_silence", "info", f"There is {end - start:.1f} s of silence in the middle.",
                seconds=(round(start, 3), round(end, 3)),
            ))
    if (stats.speech_end is not None
            and stats.duration - stats.speech_end > TRAILING_SILENCE_SECONDS):
        issues.append(Issue(
            "long_silence", "info",
            f"The take ends with {stats.duration - stats.speech_end:.1f} s of silence.",
            seconds=(stats.speech_end, stats.duration),
        ))
    return issues


# ------------------------------------------------------------------------ text


def _strip_tags(line: str) -> tuple[str, list[tuple[int, str]]]:
    """The line without inline tags, whitespace collapsed, and its sound-tag slots.

    Slots are ``(index into the returned text, tag)``.
    """
    pieces: list[str] = []
    slots: list[tuple[int, str]] = []
    length = position = 0
    for match in _INLINE_TAG.finditer(line):
        piece = line[position:match.start()]
        pieces.append(piece)
        length += len(piece)
        tag = match.group(1).strip()
        if tag in SOUND_TAGS:
            slots.append((length, tag))
        position = match.end()
    pieces.append(line[position:])
    out: list[str] = []
    index_map: list[int] = []
    for char in "".join(pieces):
        index_map.append(len(out))
        if not char.isspace():
            out.append(char)
        elif out and out[-1] != " ":
            out.append(" ")
    index_map.append(len(out))
    if out and out[-1] == " ":
        out.pop()
    text = "".join(out)
    return text, [(min(index_map[index], len(text)), tag) for index, tag in slots]


def _clean_heard(text: str) -> str:
    """The transcript without Whisper annotations such as （笑）, [音楽] and ♪."""
    return re.sub(r"\s+", " ", _ANNOTATION.sub("", text)).strip()


def _kanji_number(digits: str) -> str:
    if len(digits) > 16 or (len(digits) > 1 and digits[0] == "0"):
        return "".join(_DIGITS[int(d)] for d in digits)
    number = int(digits)
    if number == 0:
        return "零"
    parts: list[str] = []
    for big in ("", "万", "億", "兆"):
        number, chunk = divmod(number, 10_000)
        if chunk:
            text = ""
            for value, name in ((1000, "千"), (100, "百"), (10, "十")):
                digit, chunk = divmod(chunk, value)
                if digit:
                    text += ("" if digit == 1 else _DIGITS[digit]) + name
            if chunk:
                text += _DIGITS[chunk]
            parts.append(text + big)
        if not number:
            break
    return "".join(reversed(parts))


def _normalize(display: str) -> tuple[str, list[tuple[int, int]]]:
    """NFKC text with Arabic numerals as kanji, and each character's display span."""
    chars: list[str] = []
    spans: list[tuple[int, int]] = []
    start = 0
    while start < len(display):
        end = start + 1
        while end < len(display) and unicodedata.combining(
            unicodedata.normalize("NFKC", display[end])[:1] or "a"
        ):
            end += 1
        for char in unicodedata.normalize("NFKC", display[start:end]):
            chars.append(char)
            spans.append((start, end))
        start = end
    out: list[str] = []
    out_spans: list[tuple[int, int]] = []
    index = 0
    while index < len(chars):
        if "0" <= chars[index] <= "9":
            end = index
            while end < len(chars) and "0" <= chars[end] <= "9":
                end += 1
            span = (spans[index][0], spans[end - 1][1])
            for char in _kanji_number("".join(chars[index:end])):
                out.append(char)
                out_spans.append(span)
            index = end
        else:
            out.append(chars[index])
            out_spans.append(spans[index])
            index += 1
    return "".join(out), out_spans


@lru_cache(maxsize=1)
def _tagger() -> Any:
    try:
        import fugashi
        import unidic_lite
    except ImportError as exc:
        raise CheckerUnavailable(INSTALL_HINT) from exc
    dicdir = unidic_lite.DICDIR
    try:
        return fugashi.Tagger(f'-d "{dicdir}" -r "{os.path.join(dicdir, "mecabrc")}"')
    except Exception as exc:
        raise CheckerUnavailable(f"Could not load the unidic-lite dictionary: {exc}") from exc


def _hiragana(text: str) -> str:
    return "".join(
        chr(ord(char) - 0x60) if "ァ" <= char <= "ヶ" or char in "ヽヾ" else char
        for char in text
    )


# ---------------------------------------------------------------- Latin words
#
# A line may write an English word in Latin letters (Ready., Lights on.) for the
# model to say with a Japanese accent; Whisper then writes katakana (レディ) or, now
# and then, Latin. UniDic has no reading for Latin words, so each one gets a
# katakana reading here, on both sides. Lexicon entries list the spellings Whisper
# writes for the word, first the usual one; the comparison uses the one that matches
# best. ー and っ are elastic, so long-vowel and small-tsu variants need no entry.

_LATIN_LEXICON = {
    "a": "ア|エー", "about": "アバウト", "again": "アゲイン|アゲン", "alarm": "アラーム",
    "all": "オール", "alright": "オーライ|オールライト", "and": "アンド|エンド",
    "back": "バック", "bad": "バッド", "bed": "ベッド", "bye": "バイ", "cancel": "キャンセル",
    "check": "チェック", "close": "クローズ", "cool": "クール", "day": "デイ|デー",
    "dinner": "ディナー", "done": "ダン", "door": "ドア", "down": "ダウン",
    "evening": "イブニング|イヴニング", "fine": "ファイン", "for": "フォー|フォア",
    "go": "ゴー", "good": "グッド|グッ", "goodbye": "グッバイ|グッドバイ",
    "goodnight": "グッナイ|グッドナイト", "great": "グレート|グレイト", "happy": "ハッピー",
    "hello": "ハロー|ヘロー", "hey": "ヘイ|ヘー", "hi": "ハイ", "home": "ホーム",
    "how": "ハウ", "i": "アイ", "in": "イン", "is": "イズ", "it": "イット",
    "kitchen": "キッチン", "later": "レイター|レーター", "light": "ライト",
    "lights": "ライツ|ライト", "listening": "リスニング", "living": "リビング|リヴィング",
    "lunch": "ランチ", "me": "ミー", "morning": "モーニング", "music": "ミュージック",
    "my": "マイ", "nice": "ナイス", "night": "ナイト|ナイ", "no": "ノー", "now": "ナウ",
    "of": "オブ|オヴ", "off": "オフ", "ok": "オーケー|オッケー|オーケイ",
    "okay": "オーケー|オッケー|オーケイ", "on": "オン", "open": "オープン",
    "please": "プリーズ", "play": "プレイ|プレー", "ready": "レディ", "room": "ルーム",
    "see": "シー", "set": "セット", "sleep": "スリープ", "sorry": "ソーリー|ソリー",
    "start": "スタート", "stop": "ストップ", "sure": "シュア", "thank": "サンク|サン|セン",
    "thanks": "サンクス|センクス", "the": "ザ|ジ|ダ", "time": "タイム", "timer": "タイマー",
    "to": "トゥー|ツー|トゥ", "today": "トゥデイ|トゥデー", "tomorrow": "トゥモロー",
    "up": "アップ", "wake": "ウェイク|ウェーク", "welcome": "ウェルカム|ウエルカム",
    "what": "ワット|ホワット", "yes": "イエス|イェス", "you": "ユー|キュー", "your": "ユア",
}
_LETTER_NAMES = {
    "a": "エー", "b": "ビー", "c": "シー", "d": "ディー", "e": "イー", "f": "エフ", "g": "ジー",
    "h": "エイチ", "i": "アイ", "j": "ジェー", "k": "ケー", "l": "エル", "m": "エム", "n": "エヌ",
    "o": "オー", "p": "ピー", "q": "キュー", "r": "アール", "s": "エス", "t": "ティー",
    "u": "ユー", "v": "ブイ", "w": "ダブリュー", "x": "エックス", "y": "ワイ", "z": "ゼット",
}
_LATIN_WORD = re.compile(r"[A-Za-z]+")

# Spelling rules for words outside the lexicon: a rough English-to-katakana
# reading that gets the number of sounds about right, so that a word Whisper heard
# shows as substituted sounds rather than a missing or extra run.
_LATIN_ROWS = {
    "": "ア イ ウ エ オ", "k": "カ キ ク ケ コ", "g": "ガ ギ グ ゲ ゴ", "s": "サ シ ス セ ソ",
    "z": "ザ ジ ズ ゼ ゾ", "t": "タ ティ トゥ テ ト", "d": "ダ ディ ドゥ デ ド",
    "n": "ナ ニ ヌ ネ ノ", "h": "ハ ヒ フ ヘ ホ", "b": "バ ビ ブ ベ ボ", "p": "パ ピ プ ペ ポ",
    "m": "マ ミ ム メ モ", "y": "ヤ イ ユ イェ ヨ", "r": "ラ リ ル レ ロ", "l": "ラ リ ル レ ロ",
    "w": "ワ ウィ ウ ウェ ウォ", "f": "ファ フィ フ フェ フォ", "j": "ジャ ジ ジュ ジェ ジョ",
    "ch": "チャ チ チュ チェ チョ", "sh": "シャ シ シュ シェ ショ", "ng": "ンガ ンギ ング ンゲ ンゴ",
}
_LATIN_KANA = {
    consonant: dict(zip("aiueo", row.split())) for consonant, row in _LATIN_ROWS.items()
}
# A consonant with no vowel after it takes this kana (otherwise its u kana).
_LATIN_CODA = {"n": "ン", "m": "ム", "t": "ト", "d": "ド", "ch": "チ", "j": "ジ", "r": "ー"}
_LATIN_VOWELS = "aeiouy"
_LATIN_VOWEL_SPELLINGS = (   # longest first; "-" lengthens the vowel before it
    ("eigh", "ei"), ("igh", "ai"), ("ee", "i-"), ("ea", "i-"), ("oo", "u-"), ("ou", "au"),
    ("ow", "au"), ("ai", "ei"), ("ay", "ei"), ("ey", "ei"), ("oa", "o-"), ("oi", "oi"),
    ("oy", "oi"), ("au", "o-"), ("aw", "o-"), ("ue", "u-"), ("ew", "u-"),
)
_LATIN_R_VOWELS = {"ar": "a-", "er": "a-", "ir": "a-", "ur": "a-", "or": "o-"}
_LATIN_MAGIC_E = {"a": "ei", "e": "i-", "i": "ai", "o": "o-", "u": "u-"}
_LATIN_SHORT = {"a": "a", "e": "e", "i": "i", "o": "o", "u": "a", "y": "i"}
_LATIN_CONSONANT_SPELLINGS = (   # longest first
    ("tch", ("ch",)), ("sh", ("sh",)), ("ch", ("ch",)), ("th", ("s",)), ("ph", ("f",)),
    ("ck", ("q", "k")), ("wh", ("w",)), ("gh", ()), ("ng", ("ng",)), ("qu", ("k", "w")),
    ("x", ("k", "s")), ("v", ("b",)), ("q", ("k",)),
)


def _latin_sounds(word: str) -> list[str]:
    """Rough sounds of a lowercase Latin word.

    Consonants, the vowels a i u e o, ``-`` (a long vowel) and ``q`` (small っ).
    """
    if word.startswith(("kn", "wr")):
        word = word[1:]
    # A final e after a consonant and another vowel is silent, and lengthens a vowel
    # before a single consonant (cake, home, fire).
    silent_e = (len(word) > 2 and word[-1] == "e" and word[-2] not in _LATIN_VOWELS
                and any(c in _LATIN_VOWELS for c in word[:-2]))
    body = word[:-1] if silent_e else word
    sounds: list[str] = []
    index = 0
    while index < len(body):
        rest = body[index:]
        char, after = rest[0], rest[1:2]
        magic = (silent_e and index == len(body) - 2 and char in _LATIN_MAGIC_E
                 and body[-1] not in _LATIN_VOWELS)
        vowels = None if magic else next(
            ((s, v) for s, v in _LATIN_VOWEL_SPELLINGS if rest.startswith(s)), None)
        if vowels is None and not magic and rest[:2] in _LATIN_R_VOWELS and not (
                rest[2:3] and rest[2] in _LATIN_VOWELS):
            vowels = (rest[:2], _LATIN_R_VOWELS[rest[:2]])
        if vowels is not None:
            sounds.extend(vowels[1])
            index += len(vowels[0])
        elif char in _LATIN_VOWELS and not (
                char == "y" and (index == 0 or (after and after in _LATIN_VOWELS))):
            if magic:
                sounds.extend(_LATIN_MAGIC_E[char])
            elif char == "y" and index == len(body) - 1:
                sounds.extend("i-")
            else:
                sounds.append(_LATIN_SHORT[char])
            index += 1
        elif after == char:
            sounds.append("q")
            index += 1
        else:
            consonants = next(((s, v) for s, v in _LATIN_CONSONANT_SPELLINGS
                               if rest.startswith(s)), None)
            if consonants is None:
                soft_c = char == "c" and after in ("e", "i", "y")
                consonants = (char, ("s",) if soft_c else ("k",) if char == "c" else (char,))
            sounds.extend(consonants[1])
            index += len(consonants[0])
    return sounds


def _latin_kana(word: str) -> str:
    """Katakana for a lowercase Latin word by the spelling rules above."""
    sounds = _latin_sounds(word)
    out: list[str] = []
    index = 0
    while index < len(sounds):
        sound = sounds[index]
        following = sounds[index + 1] if index + 1 < len(sounds) else ""
        if sound in ("-", "q"):
            out.append("ー" if sound == "-" else "ッ")
        elif sound in _LATIN_KANA[""]:
            out.append(_LATIN_KANA[""][sound])
        elif following and following in _LATIN_KANA[""]:
            out.append(_LATIN_KANA.get(sound, _LATIN_KANA[""])[following])
            index += 1
        elif sound == "r" and not out:
            out.append("ル")
        else:
            out.append(_LATIN_CODA.get(sound) or _LATIN_KANA.get(sound, _LATIN_KANA[""])["u"])
        index += 1
    return "".join(out)


@lru_cache(maxsize=1024)
def _latin_readings(word: str) -> tuple[str, ...]:
    """Hiragana readings of a Latin word, the usual one first.

    The lexicon decides first; a capitalized abbreviation such as TV is read letter by
    letter; anything else is read by the spelling rules.
    """
    lower = word.lower()
    if lower in _LATIN_LEXICON:
        spellings = _LATIN_LEXICON[lower].split("|")
    elif len(word) > 1 and word.isupper():
        spellings = ["".join(_LETTER_NAMES[c] for c in lower)]
    elif lower.endswith("s") and lower[:-1] in _LATIN_LEXICON:
        spellings = [s + "ズ" for s in _LATIN_LEXICON[lower[:-1]].split("|")]
    else:
        spellings = [_latin_kana(lower) or "".join(_LETTER_NAMES[c] for c in lower)]
    return tuple(dict.fromkeys(_hiragana(s) for s in spellings))


@dataclass(frozen=True)
class _Token:
    start: int          # display span
    end: int
    surface: str
    reading: str        # hiragana; empty for punctuation, symbols and spaces
    interjection: bool
    filler: bool
    latin: bool = False                 # a word in Latin letters, read through the lexicon
    readings: tuple[str, ...] = ()      # the other readings of a Latin word


def _tokens(display: str) -> list[_Token]:
    norm, spans = _normalize(display)
    tagger = _tagger()
    with _tagger_lock:
        parsed = [
            (word.surface, word.feature.pos1, word.feature.pos2,
             getattr(word.feature, "kana", None))
            for word in tagger(norm)
        ]
    tokens: list[_Token] = []
    cursor = 0
    for surface, pos1, pos2, kana in parsed:
        index = norm.find(surface, cursor) if surface else -1
        if index < 0:
            continue
        cursor = index + len(surface)
        start = min(spans[k][0] for k in range(index, cursor))
        end = max(spans[k][1] for k in range(index, cursor))
        reading = ""
        readings: tuple[str, ...] = ()
        latin = bool(_LATIN_WORD.fullmatch(surface)) and not (kana and kana != "*")
        # Punctuation and symbols get no kana; UniDic also files a lone kana letter
        # (e.g. the き of a cut-off word) under 記号, and that one keeps its reading.
        letters = all(unicodedata.category(char)[0] in "LN" for char in surface)
        if latin:
            reading, *others = _latin_readings(surface)
            readings = tuple(others)
        elif pos1 not in _PUNCTUATION_POS and (pos1 != "記号" or letters):
            source = kana if kana and kana != "*" else surface
            reading = "".join(
                char for char in _hiragana(source).casefold()
                if unicodedata.category(char)[0] in "LN"
            )
        tokens.append(_Token(
            start=start, end=end, surface=display[start:end], reading=reading,
            interjection=pos1 in ("感動詞", "フィラー") and not latin,
            filler="フィラー" in (pos1, pos2) and not latin, latin=latin, readings=readings,
        ))
    return tokens


def _nonverbal_runs(tokens: list[_Token]) -> dict[int, int]:
    """First token index -> token count of each nonverbal token or token run."""
    runs: dict[int, int] = {}
    index = 0
    while index < len(tokens):
        found = 0
        if tokens[index].reading:
            for length in (4, 3, 2, 1):
                part = tokens[index:index + length]
                if (len(part) == length
                        and all(t.reading and _KANA_ONLY.fullmatch(t.surface) for t in part)
                        and "".join(t.reading for t in part) in NONVERBAL_WORDS):
                    found = length
                    break
            if (not found and tokens[index].interjection
                    and tokens[index].reading not in LEXICAL_INTERJECTIONS):
                found = 1
        if found:
            runs[index] = found
        index += found or 1
    return runs


@dataclass(frozen=True)
class _Group:
    """A nonverbal token (or token run) on one side of the comparison."""
    kana_start: int
    kana_end: int
    surface: str
    noun: str


@dataclass(frozen=True)
class _Side:
    """One side of the comparison: display text, its kana and their morphemes."""
    display: str
    kana: str
    elastic: tuple[bool, ...]           # per kana character
    group: tuple[int | None, ...]       # per kana character: its nonverbal group
    char_start: tuple[int, ...]         # per kana character: display start of its token
    unit_kana: tuple[int, ...]          # per diff unit (morpheme): kana start
    unit_display: tuple[int, ...]       # per diff unit: display start
    groups: tuple[_Group, ...]
    latin: tuple[tuple[int, int] | None, ...] = ()  # per kana: display span of its Latin word

    def counted(self) -> int:
        """Kana that count: neither elastic nor part of a nonverbal token."""
        return sum(1 for e, g in zip(self.elastic, self.group) if not e and g is None)

    def kana_at(self, display_index: int) -> int:
        """Kana position of a display index (kana of tokens starting before it)."""
        return sum(1 for start in self.char_start if start < display_index)


def _reading_choices(tokens: list[_Token], limit: int) -> list[list[_Token]]:
    """The token list once per combination of the readings of its Latin words, usual first.

    Only the usual readings when there are more than ``limit`` combinations.
    """
    if math.prod(1 + len(token.readings) for token in tokens) > limit:
        return [tokens]
    options = [
        [token, *(replace(token, reading=other) for other in token.readings)] for token in tokens
    ]
    return [list(combination) for combination in itertools.product(*options)]


def _analyse(display: str, tokens: list[_Token] | None = None) -> _Side:
    if tokens is None:
        tokens = _tokens(display)
    runs = _nonverbal_runs(tokens)
    token_group: list[int | None] = [None] * len(tokens)
    offsets: list[int] = []
    total = 0
    for token in tokens:
        offsets.append(total)
        total += len(token.reading)
    groups: list[_Group] = []
    for first, length in sorted(runs.items()):
        run = tokens[first:first + length]
        reading = "".join(t.reading for t in run)
        noun = ("laugh" if reading in _LAUGHS
                else "filler" if any(t.filler for t in run) else "interjection")
        groups.append(_Group(offsets[first], offsets[first] + len(reading),
                             display[run[0].start:run[-1].end], noun))
        for index in range(first, first + length):
            token_group[index] = len(groups) - 1
    kana: list[str] = []
    elastic: list[bool] = []
    group_of: list[int | None] = []
    latin: list[tuple[int, int] | None] = []
    char_start: list[int] = []
    unit_kana: list[int] = []
    unit_display: list[int] = []
    previous_group: int | None = None
    previous_end = -1
    for token, group in zip(tokens, token_group):
        if not token.reading:
            continue
        same_group = group is not None and group == previous_group
        overlaps = token.start < previous_end   # e.g. 二十|五 from the digits 25
        if not unit_kana or not (same_group or overlaps):
            unit_kana.append(len(kana))
            unit_display.append(token.start)
        previous_group, previous_end = group, max(previous_end, token.end)
        vowel: str | None = None
        for char in token.reading:
            elastic.append(char in "ーっ" or (
                char in _LENGTHENS and vowel is not None and vowel in _LENGTHENS[char]))
            if char != "ー":
                vowel = _VOWEL.get(char)
            kana.append(char)
            group_of.append(group)
            latin.append((token.start, token.end) if token.latin else None)
            char_start.append(token.start)
    if unit_display:
        unit_display[0] = 0
    return _Side(
        display=display, kana="".join(kana), elastic=tuple(elastic), group=tuple(group_of),
        char_start=tuple(char_start), unit_kana=tuple(unit_kana),
        unit_display=tuple(unit_display), groups=tuple(groups), latin=tuple(latin),
    )


def _align(expected: _Side, heard: _Side, slots: dict[int, int]) -> list[tuple[str, int, int]]:
    """Levenshtein over kana (unit cost, elastic free) as ``(op, i, j)`` steps.

    ``match``/``sub`` steps carry both indexes, ``del`` the expected index and the
    heard position, ``ins`` the expected position and the heard index.
    """
    e, h = expected.kana, heard.kana
    n, m = len(e), len(h)
    delete = [
        _COST_ELASTIC if expected.elastic[i]
        else _COST_ABSORB if expected.group[i] is not None else _COST_UNIT
        for i in range(n)
    ]
    insert = [
        _COST_ELASTIC if heard.elastic[j]
        else _COST_ABSORB if heard.group[j] is not None else _COST_UNIT
        for j in range(m)
    ]
    cost = [[0] * (m + 1) for _ in range(n + 1)]
    move = [bytearray(m + 1) for _ in range(n + 1)]  # 0 diagonal, 1 delete, 2 insert
    for i in range(n + 1):
        row, back, above = cost[i], move[i], cost[i - 1] if i else None
        at_slot = i in slots
        for j in range(m + 1):
            if not i and not j:
                continue
            # Ties prefer a gap, so the trace (which runs backwards) puts
            # missing and extra kana as late in the line as possible.
            best, step = -1, 0
            if i:
                best, step = above[j] + delete[i - 1], 1
            if j:
                added = insert[j - 1]
                if at_slot and added == _COST_UNIT:
                    added = _COST_ABSORB
                value = row[j - 1] + added
                if best < 0 or value < best:
                    best, step = value, 2
            if i and j:
                if e[i - 1] == h[j - 1]:
                    diagonal = 0
                elif expected.elastic[i - 1] or heard.elastic[j - 1]:
                    diagonal = 3 * _COST_UNIT   # never substitute an elastic kana
                elif expected.group[i - 1] is not None or heard.group[j - 1] is not None:
                    diagonal = _COST_ABSORB
                else:
                    diagonal = _COST_UNIT
                value = above[j - 1] + diagonal
                if value < best:
                    best, step = value, 0
            row[j], back[j] = best, step
    steps: list[tuple[str, int, int]] = []
    i, j = n, m
    while i or j:
        step = move[i][j]
        if step == 0:
            steps.append(("match" if e[i - 1] == h[j - 1] else "sub", i - 1, j - 1))
            i, j = i - 1, j - 1
        elif step == 1:
            steps.append(("del", i - 1, j))
            i -= 1
        else:
            steps.append(("ins", i, j - 1))
            j -= 1
    steps.reverse()
    return steps


# -------------------------------------------------------------------- comparison


def _rank(severity: str) -> int:
    return SEVERITIES.index(severity)


def _count_word(count: int) -> str:
    words = ("Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine")
    return words[count] if count < len(words) else str(count)


def _diff_op(kind: str) -> str:
    if kind.startswith("nonverbal"):
        return "nonverbal"
    if kind in ("extra", "substitute"):
        return kind
    return "missing"


@dataclass
class _Run:
    category: Any       # "missing" | "extra" | "substitute" | ("expected"|"heard"|"slot", key)
    steps: list[int]    # the counted (or absorbed) steps
    extent: list[int]   # those steps and the elastic gaps inside or right after them


class _Comparison:
    """Kana comparison of the line with the transcript, as issues and a diff."""

    def __init__(self, expected: _Side, heard: _Side, slots: list[tuple[int, str]],
                 segments: tuple[Segment, ...]) -> None:
        self.expected, self.heard, self.segments = expected, heard, segments
        self.slot_tags: dict[int, list[str]] = {}
        capacity: dict[int, int] = {}
        for display_index, tag in slots:
            position = expected.kana_at(display_index)
            self.slot_tags.setdefault(position, []).append(tag)
            capacity[position] = capacity.get(position, 0) + max(1, len(_analyse(tag).kana))
        self.steps = _align(expected, heard, capacity)
        self.categories = self._categorize(capacity)
        self.segment_of = self._segment_map()

    def _segment_map(self) -> list[int | None]:
        """Whisper segment of each heard display character, where it can be found."""
        text = self.heard.display
        owner: list[int | None] = [None] * len(text)
        cursor = 0
        for index, segment in enumerate(self.segments):
            piece = _clean_heard(segment.text)
            found = text.find(piece, cursor) if piece else -1
            if found < 0:
                continue
            owner[found:found + len(piece)] = [index] * len(piece)
            cursor = found + len(piece)
        return owner

    def _categorize(self, capacity: dict[int, int]) -> list[Any]:
        expected, heard = self.expected, self.heard
        left = dict(capacity)
        categories: list[Any] = []
        for op, i, j in self.steps:
            if op == "match":
                category: Any = None
            elif op == "del":
                if expected.elastic[i]:
                    category = "elastic"
                elif expected.group[i] is not None:
                    category = ("expected", expected.group[i])
                else:
                    category = "missing"
            elif op == "ins":
                if heard.elastic[j]:
                    category = "elastic"
                elif heard.group[j] is not None:
                    category = ("heard", heard.group[j])
                elif left.get(i, 0) > 0:
                    left[i] -= 1
                    category = ("slot", i)
                else:
                    category = "extra"
            elif expected.group[i] is not None:
                category = ("expected", expected.group[i])
            elif heard.group[j] is not None:
                category = ("heard", heard.group[j])
            else:
                category = "substitute"
            categories.append(category)
        return categories

    def _runs(self) -> list[_Run]:
        """Counted differences as runs of one kind; absorbed ones per nonverbal token or slot."""
        runs: list[_Run] = []
        current: _Run | None = None
        absorbed: dict[Any, _Run] = {}
        gap = {"missing": "del", "extra": "ins"}
        for index, category in enumerate(self.categories):
            if category == "elastic":
                if current is not None and gap.get(current.category) == self.steps[index][0]:
                    current.extent.append(index)
                continue
            if category is None:
                current = None
            elif isinstance(category, str):
                if current is not None and current.category == category:
                    current.steps.append(index)
                    current.extent.append(index)
                else:
                    current = _Run(category, [index], [index])
                    runs.append(current)
            else:
                current = None
                if category in absorbed:
                    absorbed[category].steps.append(index)
                    absorbed[category].extent.append(index)
                else:
                    absorbed[category] = _Run(category, [index], [index])
                    runs.append(absorbed[category])
        return runs

    def _seconds(self, heard_indexes: list[int], position: int) -> tuple[float, float] | None:
        """Start and end of the Whisper segments holding the heard kana (or the gap)."""
        if not self.heard.kana:
            return None
        if not heard_indexes:
            heard_indexes = [min(max(position - 1, 0), len(self.heard.kana) - 1)]
        owners = {self.segment_of[self.heard.char_start[j]] for j in heard_indexes} - {None}
        if not owners:
            return None
        return (round(min(self.segments[k].start for k in owners), 3),
                round(max(self.segments[k].end for k in owners), 3))

    def issues(self) -> tuple[list[Issue], list[int | None]]:
        """Text issues in line order, and the issue of every alignment step."""
        expected, heard, steps = self.expected, self.heard, self.steps
        runs = self._runs()
        n = expected.counted()
        # Words heard as written anchor the line; a matched laugh before a gap does
        # not stop that gap from being the start of the line.
        matched = [0]
        for op, i, _ in steps:
            matched.append(matched[-1] + (op == "match" and expected.group[i] is None))
        totals = {kind: sum(len(run.steps) for run in runs if run.category == kind)
                  for kind in ("missing", "extra")}
        # A Latin word heard with at least half of its sounds substituted was heard as
        # a different word (on for off), not with an accent.
        word_size = Counter(word for word, elastic, group in zip(
            expected.latin, expected.elastic, expected.group)
            if word is not None and not elastic and group is None)
        word_subs = Counter(expected.latin[steps[k][1]] for k, category in
                            enumerate(self.categories) if category == "substitute")
        different = {word for word, count in word_subs.items()
                     if word is not None and LATIN_WORD_DIFFERENT_RATIO * word_size[word] <= count}
        issues: list[Issue] = []
        step_issue: list[int | None] = [None] * len(steps)
        for run in runs:
            first, last = run.steps[0], run.steps[-1]
            e_index = sorted({steps[k][1] for k in run.extent if steps[k][0] in ("del", "sub")})
            h_index = sorted({steps[k][2] for k in run.extent if steps[k][0] in ("ins", "sub")})
            e_span = (e_index[0], e_index[-1] + 1) if e_index else None
            h_span = (h_index[0], h_index[-1] + 1) if h_index else None
            seconds = self._seconds(h_index, steps[first][2])
            count = len(run.steps)
            if run.category == "missing":
                lost = expected.kana[e_span[0]:e_span[1]]
                at_start = matched[first] == 0
                at_end = matched[-1] == matched[last + 1]
                if at_start or at_end:
                    # No word was heard at all: if something (a laugh) was heard before
                    # the gap, the take stopped early, so call it the end.
                    heard_before = any(op != "del" for op, _, _ in steps[:first])
                    where = "end" if at_end and (not at_start or heard_before) else "start"
                    severity = "fail" if count >= EDGE_MISSING_FAIL else "warn"
                    issue = Issue(f"missing_{where}", severity,
                                  f"The {where} of the line is missing: {lost}.",
                                  e_span, None, seconds)
                else:
                    limit = max(MIDDLE_TOTAL_FLOOR, MIDDLE_TOTAL_RATIO * n)
                    severity = ("fail" if count >= MIDDLE_RUN_FAIL or totals["missing"] >= limit
                                else "warn")
                    sounds = "sound in the middle was" if count == 1 else "sounds in the middle were"
                    issue = Issue("missing_middle", severity,
                                  f"{_count_word(count)} {sounds} not heard: {lost}.",
                                  e_span, None, seconds)
            elif run.category == "extra":
                severity = "fail" if totals["extra"] >= max(EXTRA_FLOOR, EXTRA_RATIO * n) else "warn"
                issue = Issue("extra", severity,
                              f"Heard words that are not in the line: "
                              f"{heard.kana[h_span[0]:h_span[1]]}.", None, h_span, seconds)
            elif run.category == "substitute":
                detail = (f"Heard {heard.kana[h_span[0]:h_span[1]]} instead of "
                          f"{expected.kana[e_span[0]:e_span[1]]}.")
                words = sorted({expected.latin[steps[k][1]] for k in run.steps} & different)
                if words:
                    names = " and ".join(expected.display[start:end] for start, end in words)
                    detail = detail[:-1] + f": {names} was heard as a different word."
                issue = Issue("substitute", "fail" if words else "warn", detail,
                              e_span, h_span, seconds)
            else:
                issue = self._nonverbal_issue(run.category, e_span, h_span, seconds)
            for k in run.steps:
                step_issue[k] = len(issues)
            issues.append(issue)
        return issues, step_issue

    def _nonverbal_issue(self, category: tuple[str, int], e_span: tuple[int, int] | None,
                         h_span: tuple[int, int] | None,
                         seconds: tuple[float, float] | None) -> Issue:
        side, key = category
        expected, heard = self.expected, self.heard
        if side == "expected":
            group = expected.groups[key]
            touched = sorted({j for op, i, j in self.steps
                              if op in ("match", "sub") and expected.group[i] == key})
            e_span = (group.kana_start, group.kana_end)
            if not touched:
                return Issue("nonverbal_dropped", "info",
                             f"The {group.noun} {group.surface} was not heard; listen to confirm.",
                             e_span, None, seconds)
            h_span = (touched[0], touched[-1] + 1)
            return Issue("nonverbal_changed", "info",
                         f"The {group.noun} {group.surface} was heard as "
                         f"{heard.kana[h_span[0]:h_span[1]]}; listen to confirm.",
                         e_span, h_span, seconds)
        if side == "heard":
            group = heard.groups[key]
            return Issue("nonverbal_changed", "info",
                         f"Heard the {group.noun} {group.surface}, which the line does not "
                         "write; listen to confirm.", e_span, h_span, seconds)
        tags = "".join(f"[{tag}]" for tag in self.slot_tags[key])
        return Issue("nonverbal_changed", "info",
                     f"Heard {heard.kana[h_span[0]:h_span[1]]} at {tags}; "
                     "listen to confirm it is the sound.", None, h_span, seconds)

    def diff(self, step_issue: list[int | None], issues: list[Issue], offset: int
             ) -> list[DiffSegment]:
        """Display segments cut only where both sides are at a morpheme boundary."""
        expected, heard, steps = self.expected, self.heard, self.steps
        e_bounds = dict(zip(expected.unit_kana, expected.unit_display))
        h_bounds = dict(zip(heard.unit_kana, heard.unit_display))
        n, m = len(expected.kana), len(heard.kana)
        segments: list[DiffSegment] = []
        e_cursor = h_cursor = 0
        i = j = 0
        chosen: int | None = None
        for k, (op, _, _) in enumerate(steps):
            i += op != "ins"
            j += op != "del"
            local = step_issue[k]
            if local is not None and (
                    chosen is None or _rank(issues[local].severity) > _rank(issues[chosen].severity)):
                chosen = local
            if not ((i == n or i in e_bounds) and (j == m or j in h_bounds)):
                continue
            e_end = len(expected.display) if i == n else e_bounds[i]
            h_end = len(heard.display) if j == m else h_bounds[j]
            meant, said = expected.display[e_cursor:e_end], heard.display[h_cursor:h_end]
            e_cursor, h_cursor = e_end, h_end
            op_name, index = ("equal", None) if chosen is None else (
                _diff_op(issues[chosen].kind), chosen + offset)
            chosen = None
            if not meant and not said:
                continue
            if segments and segments[-1].op == op_name and segments[-1].issue == index:
                last = segments.pop()
                meant, said = last.expected + meant, last.heard + said
            segments.append(DiffSegment(op_name, meant, said, index))
        if e_cursor < len(expected.display) or h_cursor < len(heard.display):
            # Text without any kana (only punctuation or symbols) on a side.
            meant, said = expected.display[e_cursor:], heard.display[h_cursor:]
            if segments and segments[-1].op == "equal":
                last = segments.pop()
                meant, said = last.expected + meant, last.heard + said
            segments.append(DiffSegment("equal", meant, said, None))
        return segments


def _compare(expected_text: str, heard_text: str, slots: list[tuple[int, str]],
             segments: tuple[Segment, ...]) -> _Comparison:
    """The comparison under the readings of Latin words that fit the take best.

    Lines and transcripts without Latin words have one reading, so one comparison.
    Otherwise the fewest severe issues, then the fewest differing kana, win; ties keep
    the usual readings.
    """
    e_tokens, h_tokens = _tokens(expected_text), _tokens(heard_text)
    e_choices = _reading_choices(e_tokens, READING_CHOICES)
    h_choices = _reading_choices(h_tokens, max(1, READING_CHOICES // len(e_choices)))
    best: tuple[tuple[int, int], _Comparison] | None = None
    for e_choice, h_choice in itertools.product(e_choices, h_choices):
        comparison = _Comparison(_analyse(expected_text, e_choice),
                                 _analyse(heard_text, h_choice), slots, segments)
        if len(e_choices) * len(h_choices) == 1:
            return comparison
        issues, _ = comparison.issues()
        score = (max((_rank(issue.severity) for issue in issues), default=0),
                 sum(category in ("missing", "extra", "substitute")
                     for category in comparison.categories))
        if best is None or score < best[0]:
            best = (score, comparison)
    assert best is not None
    return best[1]


# ---------------------------------------------------------------------- check


def _silent_reason(signal: _Signal, heard_text: str, no_speech_prob: float) -> str | None:
    if signal.loud_seconds < MIN_SPEECH_SECONDS:
        return "No speech was found in the take."
    if not heard_text:
        return "Whisper heard no words in the take."
    compact = "".join(char for char in unicodedata.normalize("NFKC", heard_text)
                      if unicodedata.category(char)[0] in "LN")
    if no_speech_prob > HALLUCINATION_NO_SPEECH and _HALLUCINATION.fullmatch(compact):
        return f"Whisper only heard its usual phrase for silence ({heard_text})."
    return None


def _asr_summary(transcript: Transcript) -> tuple[float, float]:
    """Highest no-speech probability and duration-weighted mean log probability."""
    segments = transcript.segments
    if not segments:
        return (0.0 if transcript.text.strip() else 1.0), 0.0
    weights = [max(s.end - s.start, 0.0) for s in segments]
    if sum(weights) <= 0:
        weights = [1.0] * len(segments)
    logprob = sum(w * s.avg_logprob for w, s in zip(weights, segments)) / sum(weights)
    return max(s.no_speech_prob for s in segments), logprob


def check_take(
    audio: Path, text: str, *, transcriber: Transcriber, finish_reason: str | None = None,
    pitch_limit_hz: float | None = None,
) -> CheckResult:
    """Check the raw take at ``audio`` of ``text`` (inline tags included).

    With ``pitch_limit_hz``, a take whose median pitch is above it gets a
    ``high_pitch`` warning.
    """
    samples, rate = _read_wav(Path(audio))
    _tagger()
    signal = _measure(samples, rate)
    expected_text, slots = _strip_tags(text)

    started = time.perf_counter()
    pitch_hz, voiced_seconds = None, 0.0
    if samples.shape[0]:
        mono = _resample(samples.mean(axis=1), rate, ASR_SAMPLE_RATE)
        transcript = transcriber.transcribe(
            np.clip(mono, -1.0, 1.0).astype(np.float32), ASR_SAMPLE_RATE)
        asr_seconds = time.perf_counter() - started
        pitch_hz, voiced_seconds = _pitch(mono, ASR_SAMPLE_RATE)
    else:
        transcript = Transcript("")
        asr_seconds = time.perf_counter() - started
    stats = replace(
        signal.stats, pitch_hz=None if pitch_hz is None else round(pitch_hz, 1),
        voiced_seconds=round(voiced_seconds, 2))
    no_speech, logprob = _asr_summary(transcript)
    heard_text = _clean_heard(transcript.text)
    expected, heard = _analyse(expected_text), _analyse(heard_text)

    issues: list[Issue] = []
    silent = _silent_reason(signal, heard_text, no_speech)
    if silent:
        issues.append(Issue("silent", "fail", silent))
    if finish_reason == "length":
        issues.append(Issue("frame_limit", "fail", "The take ran to the frame limit."))
    if silent:
        diff = [DiffSegment("missing", expected_text, heard_text, 0)] if (
            expected_text or heard_text) else []
    else:
        comparison = _compare(expected_text, heard_text, slots, transcript.segments)
        expected, heard = comparison.expected, comparison.heard
        text_issues, step_issue = comparison.issues()
        diff = comparison.diff(step_issue, text_issues, len(issues))
        issues.extend(text_issues)
    issues.extend(_signal_issues(signal))
    if pitch_limit_hz is not None and stats.pitch_hz is not None and stats.pitch_hz > pitch_limit_hz:
        issues.append(Issue(
            "high_pitch", "warn",
            f"The median pitch is {stats.pitch_hz:.0f} Hz, above the limit of {pitch_limit_hz:.0f} Hz."))
    for tag in dict.fromkeys(inline_tags(text)):
        if tag not in known_tags():
            issues.append(Issue(
                "unknown_tag", "info", f"[{tag}] is not a documented tag and may be read aloud."))

    worst = max((_rank(issue.severity) for issue in issues), default=0)
    return CheckResult(
        version=CHECKER_VERSION,
        status=STATUSES[worst],   # info counts as pass
        expected_text=expected_text,
        heard_text=heard_text,
        expected_kana=expected.kana,
        heard_kana=heard.kana,
        diff=tuple(diff),
        issues=tuple(issues),
        audio=stats,
        asr=AsrInfo(
            transcriber=str(transcriber.name),
            seconds=round(asr_seconds, 3),
            no_speech_prob=round(float(no_speech), 4),
            avg_logprob=round(float(logprob), 4),
        ),
        finish_reason=finish_reason,
    )

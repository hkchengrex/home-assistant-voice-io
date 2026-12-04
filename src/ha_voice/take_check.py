"""Local checks that a generated take says its line: transcript diff and signal checks.

CONTRACT STUB. Names, fields and meanings are fixed by the response pipeline
contract; the implementation fills in the bodies without changing them.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

CHECKER_VERSION = "0"  # the implementation sets "1"

STATUSES = ("pass", "warn", "fail")
SEVERITIES = ("info", "warn", "fail")
DIFF_OPS = ("equal", "missing", "extra", "substitute", "nonverbal")
ISSUE_KINDS = (
    "silent", "frame_limit", "missing_start", "missing_end", "missing_middle",
    "extra", "substitute", "nonverbal_dropped", "nonverbal_changed", "abrupt_end",
    "clipping", "long_silence", "unknown_tag",
)
ASR_MODEL = "large-v3"
ASR_DEVICES = ("cpu", "cuda")
SOUND_TAGS: frozenset[str] = frozenset()  # the implementation lists the sound-event tags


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


@dataclass(frozen=True)
class AsrInfo:
    transcriber: str
    seconds: float
    no_speech_prob: float
    avg_logprob: float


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
        raise NotImplementedError

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CheckResult":
        raise NotImplementedError


def whisper_transcriber(device: str = "cpu", cpu_threads: int = 4) -> Transcriber:
    """faster-whisper large-v3, Japanese, deterministic; imported lazily, loaded now."""
    raise NotImplementedError


def check_take(
    audio: Path, text: str, *, transcriber: Transcriber, finish_reason: str | None = None,
) -> CheckResult:
    """Check the raw take at ``audio`` of ``text`` (inline tags included)."""
    raise NotImplementedError

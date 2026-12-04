"""Optional Hugging Face Space client for Drama 3 Japanese response audio.

This is a separate generation backend from OmniVoice (``voice_generation``). It
downloads candidate clips for review; it does not publish to a playback library.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
import math
import os
from pathlib import Path
import re
import tempfile
import time
from typing import Any, Callable, Sequence

from .voice_generation import (
    FileWrapper,
    GeneratedBatch,
    Sleep,
    VoiceGenerationError,
    _transient_remote_error,
)

DEFAULT_DRAMA_SPACE_ID = "hkchengrex/Drama-3-Japanese"
DEFAULT_DRAMA_API_NAME = "/synthesize_batch"
MAX_REFERENCES = 3
MAX_LINES = 32
MAX_TOTAL_CHARS = 4800
MAX_FRAMES = 1024
MAX_SEED = 2**32 - 1
DOWNLOAD_WORKERS = 8
_INLINE_TAG = re.compile(r"\[([^\[\]]+)\]")


@lru_cache(maxsize=1)
def known_tags() -> frozenset[str]:
    """Inline delivery tags documented for the model (without brackets)."""
    lines = Path(__file__).with_name("drama_tags.txt").read_text(encoding="utf-8").splitlines()
    return frozenset(line.strip() for line in lines if line.strip() and not line.startswith("#"))


def inline_tags(text: str) -> list[str]:
    """Bracketed inline tags in a line, in order, e.g. ``["優しく"]``."""
    return [match.group(1).strip() for match in _INLINE_TAG.finditer(text)]


def unknown_tags(text: str) -> list[str]:
    """Inline tags that are not in the documented list (they may be read aloud)."""
    return [tag for tag in inline_tags(text) if tag not in known_tags()]


@dataclass(frozen=True)
class DramaReference:
    """One reference clip of the target speaker and its exact transcript."""

    audio: Path
    transcript: str


@dataclass(frozen=True)
class DramaSettings:
    caption: str = ""
    temperature: float = 1.0
    top_p: float = 0.9
    top_k: int = 30
    max_frames: int = 512
    seed: int = -1


def _gradio_components() -> tuple[Callable[[str, str | None], Any], FileWrapper]:
    try:
        from gradio_client import Client, handle_file
    except ImportError as exc:
        raise VoiceGenerationError(
            "Install the 'voice-clone' extra to use Hugging Face voice generation"
        ) from exc

    def create_client(space_id: str, token: str | None) -> Any:
        # Outputs are fetched by _download_outputs instead.
        return Client(space_id, token=token, verbose=False, download_files=False)

    return create_client, handle_file


def _audio_path(value: Any) -> Path:
    if isinstance(value, dict):
        value = value.get("path") or value.get("name")
    if not isinstance(value, (str, os.PathLike)):
        raise VoiceGenerationError("Drama returned audio without a file path")
    path = Path(value)
    if not path.is_file():
        raise VoiceGenerationError("The generated audio download is unavailable")
    return path


def _http_client(client: Any) -> Any:
    import httpx

    return httpx.Client(
        headers=dict(client.headers), cookies=dict(client.cookies),
        follow_redirects=True, timeout=60,
    )


def _download_outputs(client: Any, files: Sequence[dict[str, Any]], attempts: int) -> list[Path]:
    """Fetch a batch's remote files, several at a time over shared connections.

    gradio_client opens a new connection per file and fetches them in turn, which
    takes longer than generating the batch does.
    """
    origin = str(client.src).rstrip("/") + "/"
    urls = [str(item.get("url") or "") for item in files]
    if not all(url.startswith(origin) for url in urls):
        # The session's credentials go only to the Space itself.
        raise VoiceGenerationError("Drama returned audio outside its Space")
    directory = Path(tempfile.mkdtemp(prefix="drama-"))

    def fetch(index: int) -> Path:
        destination = directory / f"{index + 1:04d}.wav"
        for attempt in range(1, attempts + 1):
            try:
                with http.stream("GET", urls[index]) as response:
                    response.raise_for_status()
                    with destination.open("wb") as output:
                        for chunk in response.iter_bytes():
                            output.write(chunk)
                return destination
            except Exception as exc:
                if attempt == attempts or not _transient_remote_error(exc):
                    raise
        raise AssertionError("unreachable")

    try:
        with _http_client(client) as http, ThreadPoolExecutor(DOWNLOAD_WORKERS) as pool:
            return list(pool.map(fetch, range(len(files))))
    except Exception as exc:
        detail = " ".join(str(exc).split())[:300]
        raise VoiceGenerationError(
            f"Could not download the generated audio ({type(exc).__name__}: {detail})"
        ) from exc


def _check_number(name: str, value: Any, low: float, high: float, *, integer: bool = False,
                  low_open: bool = False) -> None:
    if (
        isinstance(value, bool) or not isinstance(value, (int, float))
        or not math.isfinite(value) or (integer and int(value) != value)
        or value > high or (value <= low if low_open else value < low)
    ):
        raise ValueError(f"{name} is out of range ({low}–{high})")


def validate_settings(settings: DramaSettings) -> None:
    _check_number("temperature", settings.temperature, 0, 2, low_open=True)
    _check_number("top_p", settings.top_p, 0, 1, low_open=True)
    _check_number("top_k", settings.top_k, 1, 100, integer=True)
    _check_number("max_frames", settings.max_frames, 1, MAX_FRAMES, integer=True)
    _check_number("seed", settings.seed, -1, MAX_SEED, integer=True)
    if len(settings.caption.strip()) > 300:
        raise ValueError("caption is limited to 300 characters")
    if "[" in settings.caption or "]" in settings.caption:
        raise ValueError("caption cannot contain square brackets; put inline tags in the text")


# A copy of the Space's GPU budget (deploy/huggingface/drama3-japanese/batch_api.py,
# gpu_seconds); a test keeps the two decisions equal.
MAX_LINES_PER_CALL = 16
_GPU_MAX_SECONDS = 120
_GPU_FRAMES_PER_SECOND = 44100 / 2048
_GPU_DECODE_LAYOUTS = ((1024, 16, 0.038), (2048, 8, 0.032), (4096, 4, 0.03), (8192, 1, 0.03))
_GPU_SETUP_SECONDS = 12
_GPU_CODEC_SECONDS_PER_FRAME = 0.001


def _fits_gpu_budget(texts: Sequence[str], max_frames: int, transcripts: Sequence[str],
                     reference_seconds: float, caption: str) -> bool:
    caption_chars = len(caption) + 3 if caption.strip() else 0
    line_chars = max(map(len, texts)) + caption_chars
    text_rows = 64 + 2 * (sum(map(len, transcripts)) + line_chars)
    rows = text_rows + reference_seconds * _GPU_FRAMES_PER_SECOND + max_frames
    layout = next((layout for layout in _GPU_DECODE_LAYOUTS if rows <= layout[0]), None)
    if layout is None:
        return False
    _, together, step_seconds = layout
    rounds = math.ceil(len(texts) / together)
    seconds = (
        _GPU_SETUP_SECONDS
        + rounds * max_frames * step_seconds
        + len(texts) * max_frames * _GPU_CODEC_SECONDS_PER_FRAME
    )
    return seconds <= _GPU_MAX_SECONDS


def max_lines_per_call(
    texts: Sequence[str], max_frames: int, transcripts: Sequence[str] = (),
    reference_seconds: float = 0.0, *, caption: str = "", limit: int = MAX_LINES_PER_CALL,
) -> int:
    """How many of the leading ``texts`` one Space call accepts within its GPU budget.

    The largest ``n`` ≤ ``limit`` whose first ``n`` lines the Space's budget accepts
    (texts, caption and transcripts counted stripped, as sent). Raises ValueError
    when no leading group fits, not even the first line alone.
    """
    texts = [text.strip() for text in texts]
    transcripts = [transcript.strip() for transcript in transcripts]
    caption = caption.strip()
    for size in range(min(limit, len(texts)), 0, -1):
        if _fits_gpu_budget(texts[:size], max_frames, transcripts, reference_seconds, caption):
            return size
    raise ValueError(
        "These references and max_frames are too long for one Space call; "
        "use shorter or fewer references, or lower max_frames"
    )


def _check_brackets(text: str, location: str) -> None:
    depth = 0
    for char in text:
        depth += {"[": 1, "]": -1}.get(char, 0)
        if depth not in (0, 1):
            raise ValueError(f"{location} has nested or unmatched square brackets")
    if depth:
        raise ValueError(f"{location} has an unclosed inline tag")


class HuggingFaceDramaGenerator:
    """Generate candidate clips through a Drama 3 Japanese Gradio Space."""

    def __init__(
        self,
        *,
        space_id: str = DEFAULT_DRAMA_SPACE_ID,
        api_name: str = DEFAULT_DRAMA_API_NAME,
        token: str | None = None,
        client: Any | None = None,
        file_wrapper: FileWrapper | None = None,
        max_attempts: int = 2,
        retry_delay_seconds: float = 5.0,
        sleep: Sleep = time.sleep,
    ) -> None:
        if not space_id.strip():
            raise ValueError("space_id cannot be empty")
        if not api_name.startswith("/"):
            raise ValueError("api_name must start with '/'")
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        if retry_delay_seconds < 0:
            raise ValueError("retry_delay_seconds cannot be negative")
        if client is None or file_wrapper is None:
            client_factory, default_file_wrapper = _gradio_components()
            for attempt in range(1, max_attempts + 1):
                try:
                    client = client or client_factory(space_id, token)
                    break
                except Exception as exc:
                    if attempt < max_attempts and _transient_remote_error(exc):
                        sleep(retry_delay_seconds * attempt)
                        continue
                    detail = " ".join(str(exc).split())[:300]
                    raise VoiceGenerationError(
                        f"Could not connect to the Drama Space ({type(exc).__name__}: {detail}). "
                        "If it is private, log in with `hf auth login` or set HF_TOKEN."
                    ) from exc
            file_wrapper = file_wrapper or default_file_wrapper
        self.space_id = space_id
        self.api_name = api_name
        self.client = client
        self.file_wrapper = file_wrapper
        self.max_attempts = max_attempts
        self.retry_delay_seconds = retry_delay_seconds
        self.sleep = sleep

    def _predict(self, *args: Any) -> Any:
        for attempt in range(1, self.max_attempts + 1):
            try:
                return self.client.predict(*args, api_name=self.api_name)
            except Exception as exc:
                if attempt < self.max_attempts and _transient_remote_error(exc):
                    self.sleep(self.retry_delay_seconds * attempt)
                    continue
                detail = " ".join(str(exc).split())[:300]
                suffix = f" ({type(exc).__name__}: {detail})" if detail else ""
                raise VoiceGenerationError(f"Drama request failed{suffix}") from exc

    def generate_batch(
        self, *, texts: Sequence[str], references: Sequence[DramaReference] = (),
        settings: DramaSettings | None = None, consent_to_upload: bool = False,
    ) -> GeneratedBatch:
        """Download 1–32 candidate clips (44.1 kHz PCM16 WAV) in input order.

        Lines share the caption, references and sampling settings; each line gets
        its own seed (base seed + index), reported in ``remote_metrics``.
        """
        if references and not consent_to_upload:
            raise ValueError("Uploading reference voice audio requires explicit consent")
        if isinstance(texts, (str, bytes)) or not 1 <= len(texts) <= MAX_LINES:
            raise ValueError(f"texts must contain 1–{MAX_LINES} strings")
        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("Each text must be a non-empty string")
        lines = [text.strip() for text in texts]
        if any(len(text) > 300 for text in lines) or sum(map(len, lines)) > MAX_TOTAL_CHARS:
            raise ValueError(
                f"Batch text is limited to 300 characters per line and {MAX_TOTAL_CHARS} total"
            )
        for index, text in enumerate(lines, start=1):
            _check_brackets(text, f"Line {index}")
            if not _INLINE_TAG.sub("", text).strip():
                raise ValueError(f"Line {index} contains only inline tags and no words")
        if len(references) > MAX_REFERENCES:
            raise ValueError(f"Use at most {MAX_REFERENCES} references")
        settings = settings or DramaSettings()
        validate_settings(settings)
        slots: list[Any] = []
        for reference in references:
            audio = Path(reference.audio).expanduser().resolve()
            if not audio.is_file():
                raise ValueError(f"Reference audio does not exist: {audio}")
            if not reference.transcript.strip():
                raise ValueError(f"Reference {audio.name} needs its exact transcript")
            slots.extend([self.file_wrapper(str(audio)), reference.transcript.strip()])
        slots.extend([None, ""] * (MAX_REFERENCES - len(references)))
        remote = self._predict(
            lines, settings.caption.strip(), float(settings.temperature),
            float(settings.top_p), int(settings.top_k), int(settings.max_frames),
            int(settings.seed), *slots,
        )
        if not isinstance(remote, (list, tuple)) or len(remote) != 2:
            raise VoiceGenerationError("Drama returned an unexpected batch response")
        files, metrics = remote
        if (
            not isinstance(metrics, dict) or metrics.get("schema_version") != 1
            or metrics.get("status") != "done" or metrics.get("count") != len(lines)
            or not isinstance(files, (list, tuple)) or len(files) != len(lines)
        ):
            raise VoiceGenerationError("Drama returned an incomplete or failed batch")
        if all(isinstance(file, dict) and file.get("url") for file in files):
            paths = _download_outputs(self.client, files, self.max_attempts)
        else:  # a client that downloads its outputs itself
            paths = [_audio_path(file) for file in files]
        return GeneratedBatch(tuple(paths), dict(metrics))

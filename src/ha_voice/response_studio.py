"""The response workspace: lines, references, Drama jobs, checked takes and reviews.

``ResponseStudio`` is the only code that reads or writes a response workspace. The
Studio page (``response_http``) and the agent CLI (``voice-io responses``) are thin
layers over it, and several such processes may use one workspace at once:

- every block that reads or writes the data holds the per-process lock and the
  cross-process file lock (``workspace_lock``), re-reads ``workspace.json`` when
  another process changed it, and never keeps workspace dicts across blocks;
- neither lock is held during a Space call, ``process_wav`` or a check;
- each process announces itself in ``processes/<id>.json`` and touches it as a
  heartbeat; work owned by a process that stopped is interrupted (jobs, never
  replayed) or returned to the queue (checks) by whichever process notices.
"""

from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
from io import BytesIO
import json
import logging
import os
from pathlib import Path
import re
import shutil
import tempfile
import threading
import time
from typing import Any, Callable, Iterator
from uuid import uuid4
import wave

from .asset_processing import process_wav
from .config import AppConfig
from .drama_generation import (
    DEFAULT_DRAMA_SPACE_ID,
    MAX_LINES_PER_CALL,
    MAX_SEED,
    MAX_TOTAL_CHARS,
    DramaReference,
    DramaSettings,
    HuggingFaceDramaGenerator,
    _INLINE_TAG,
    _check_brackets,
    _check_caption,
    known_tags,
    max_lines_per_call,
    unknown_tags,
    validate_settings,
)
from .reference_audio import normalize_reference_audio
from .take_check import ASR_DEVICES, SOUND_TAGS, CheckerUnavailable
from .voice_generation import _atomic_copy
from .workspace_lock import BUSY_MESSAGE, WorkspaceLock

logger = logging.getLogger(__name__)

VERSION = 2
MAX_LINES_PER_JOB = 32
MAX_TAKES_PER_JOB = 64
MAX_TAKES_PER_LINE = 8
MAX_QUEUED_JOBS = 8
MAX_TEXT_CHARS = 300
MAX_NOTE_CHARS = 500
MAX_NAME_CHARS = 80
MAX_PHRASES = 1000
MAX_REFERENCES = 200
MAX_REFERENCES_PER_JOB = 3
FRAME_SECONDS = 2048 / 44100
# Playback copies shorten silences inside a line to this; the raw take keeps them.
MAX_PAUSE_SECONDS = 0.4
CHECK_INSTALL_HINT = "Install the 'check' extra to check takes: python -m pip install -e \".[check]\""
DEFAULT_CONTROLS = {
    "reference_ids": [], "caption": "", "temperature": 1.0, "top_p": 0.9, "top_k": 30,
    "max_frames": 512, "seed": -1, "takes": 2,
}
_FINAL_CHECK_STATES = {"done", "error", "skipped"}
_UNFINISHED_JOBS = {"queued", "running"}
# Checker status and process changes are not data changes, so they do not move the
# revision; a poll with an unchanged revision still gets them for this long.
_VOLATILE_GRACE_SECONDS = 10.0
# How long a job keeps retrying a write the lock or the file system refused for a
# moment (a busy lock, or an indexer or antivirus holding workspace.json).
_JOB_WRITE_RETRY_SECONDS = 120.0


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _token() -> str:
    return uuid4().hex


def _identifier(value: Any) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[a-f0-9]{32}", value):
        raise ValueError("Invalid item identifier")
    return value


def _integer(value: Any, name: str, low: int, high: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise ValueError(f"{name} must be an integer between {low} and {high}")
    return value


def _message(exc: BaseException) -> str:
    text = " ".join(str(exc).split())[:500]
    return text or type(exc).__name__


def _phrase_text(text: Any) -> str:
    if not isinstance(text, str) or not 1 <= len(text.strip()) <= MAX_TEXT_CHARS:
        raise ValueError(f"Enter a line of 1–{MAX_TEXT_CHARS} characters")
    text = text.strip()
    _check_brackets(text, "The line")
    if not _INLINE_TAG.sub("", text).strip():
        raise ValueError("The line contains only inline tags and no words")
    if "<|speaker:" in text:
        raise ValueError("Speaker tags are added automatically; do not include them")
    return text


def _transcript(value: Any) -> str:
    if not isinstance(value, str) or len(value.strip()) > MAX_TEXT_CHARS:
        raise ValueError(f"A reference transcript is text of at most {MAX_TEXT_CHARS} characters")
    if "<|speaker:" in value:
        raise ValueError("Speaker tags are added automatically; do not include them")
    return value.strip()


def _wav_seconds(path: Path) -> float:
    """Duration of a PCM16 WAV; ValueError when it is not one."""
    try:
        with wave.open(str(path), "rb") as audio:
            if audio.getsampwidth() != 2 or audio.getcomptype() != "NONE":
                raise ValueError("not PCM16")
            rate, count = audio.getframerate(), audio.getnframes()
    except (wave.Error, EOFError, ValueError) as exc:
        raise ValueError("The Space returned unreadable audio") from exc
    if rate <= 0 or count <= 0:
        raise ValueError("The Space returned empty audio")
    return count / rate


def _replace(source: Path, destination: Path) -> None:
    os.replace(source, destination)


if os.name == "nt":
    import ctypes

    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _kernel32.OpenProcess.restype = ctypes.c_void_p
    _kernel32.OpenProcess.argtypes = (ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32)
    _kernel32.GetExitCodeProcess.argtypes = (ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32))
    _kernel32.CloseHandle.argtypes = (ctypes.c_void_p,)

    def _pid_alive(pid: int) -> bool:
        handle = _kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return ctypes.get_last_error() == 5  # access denied: it exists
        try:
            code = ctypes.c_uint32()
            if not _kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return True
            return code.value == 259  # STILL_ACTIVE
        finally:
            _kernel32.CloseHandle(handle)

else:

    def _pid_alive(pid: int) -> bool:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except OSError:
            return True
        return True


class _DefaultChecker:
    """faster-whisper large-v3 + ``check_take``; the model loads when this is created."""

    def __init__(self, device: str, pitch_limit_hz: float | None = None) -> None:
        from . import take_check

        self._take_check = take_check
        self.pitch_limit_hz = pitch_limit_hz
        try:
            self.transcriber = take_check.whisper_transcriber(device, cpu_threads=4)
        except CheckerUnavailable:
            raise
        except Exception as exc:
            raise CheckerUnavailable(f"The take checker could not load ({_message(exc)}). {CHECK_INSTALL_HINT}") from exc

    def check(self, path: Path, text: str, finish_reason: str | None) -> Any:
        return self._take_check.check_take(path, text, transcriber=self.transcriber, finish_reason=finish_reason,
                                           pitch_limit_hz=self.pitch_limit_hz)


class _Abandoned(Exception):
    """This process no longer owns the work (it was declared dead, or it closed)."""


@dataclass
class _Chunk:
    start: int
    entries: list[dict[str, Any]]
    controls: dict[str, Any]
    settings: DramaSettings
    references: list[DramaReference]
    captions: list[str]  # each entry's exact caption

    @property
    def own_captions(self) -> list[str] | None:
        """Per-line captions for the Space, or None when the lines share ``settings.caption``."""
        return None if len(set(self.captions)) == 1 else list(self.captions)


def job_captions(job: dict[str, Any]) -> list[str]:
    """The exact caption of each entry of a Drama job.

    ``controls.captions`` (one per entry) is present only when the entries' captions
    differ; otherwise every entry used ``controls.caption``.
    """
    controls = job["controls"]
    captions = controls.get("captions")
    if captions is None:
        return [controls["caption"]] * len(job["entries"])
    return list(captions)


def _with_captions(controls: dict[str, Any], captions: list[str], default: str) -> dict[str, Any]:
    """Job controls recording each entry's caption: one shared ``caption``, or
    ``captions`` (one per entry) beside the default ``caption`` when they differ."""
    controls = {key: value for key, value in controls.items() if key != "captions"}
    if len(set(captions)) <= 1:
        controls["caption"] = captions[0] if captions else default
    else:
        controls["caption"] = default
        controls["captions"] = list(captions)
    return controls


class ResponseStudio:
    """Lines, references, Drama jobs, checks and reviews in one shared workspace."""

    def __init__(
        self, config: AppConfig, directory: Path, assets_dir: Path, *,
        generator_factory: Callable[[], Any] | None = None,
        checker_factory: Callable[[str], Any] | None = None,
        kind: str = "studio",
        create: bool | None = None,
        heartbeat_seconds: float = 10.0,
        dead_after_seconds: float = 90.0,
        lock_timeout: float = 10.0,
        poll_seconds: float = 0.5,
    ) -> None:
        if kind not in ("studio", "cli"):
            raise ValueError("kind must be 'studio' or 'cli'")
        self.config = config
        self.directory = Path(directory).resolve()
        self.assets_dir = Path(assets_dir).resolve()
        self.kind = kind
        self.generator_factory = generator_factory or (lambda: HuggingFaceDramaGenerator(max_attempts=1))
        self.checker_factory = checker_factory or (
            lambda device: _DefaultChecker(device, config.response_check.pitch_limit_hz))
        self.heartbeat_seconds = heartbeat_seconds
        self.dead_after_seconds = dead_after_seconds
        self.poll_seconds = poll_seconds
        self.path = self.directory / "workspace.json"
        self.processes_dir = self.directory / "processes"
        if create is None:
            create = kind == "studio"
        if not self.path.is_file() and not create:
            raise ValueError(f"There is no response workspace at {self.directory}; open it in Studio first")
        self.directory.mkdir(parents=True, exist_ok=True)
        self.lock = WorkspaceLock(self.directory / "workspace.lock", lock_timeout)
        self.data: dict[str, Any] = {}
        self._file_key: tuple[int, int, int] | None = None
        self._editing = False
        self._closed = False
        self._stop = threading.Event()
        self._wake_jobs = threading.Event()
        self._wake_checks = threading.Event()
        self._checker: Any = None
        self._checker_device: str | None = None
        self._checker_lock = threading.Lock()
        self._checker_failed: str | None = None  # device whose load failed
        self._checker_state = "idle"
        self._checker_message = ""
        self._device = "cpu"  # a CLI process's own checker device
        self._volatile_key: Any = None
        self._volatile_changed = 0.0
        self._last_reap = 0.0
        with self.lock:
            self._load()
        self.process_id = ""
        self._register()
        self._threads = [threading.Thread(target=self._heartbeat_loop, daemon=True),
                         threading.Thread(target=self._job_loop, daemon=True)]
        if kind == "studio":
            self._threads.append(threading.Thread(target=self._check_loop, daemon=True))
        for thread in self._threads:
            thread.start()

    # ------------------------------------------------------------------ storage

    def _new_data(self) -> dict[str, Any]:
        return {"version": VERSION, "revision": 1, "phrases": [], "references": [],
                "controls": deepcopy(DEFAULT_CONTROLS), "checker": {"device": "cpu"},
                "jobs": [], "candidates": []}

    def _load(self) -> None:
        if not self.path.exists():
            self.data = self._new_data()
            self._save()
            return
        raw = self.path.read_bytes()
        data = json.loads(raw)
        version = data.get("version") if isinstance(data, dict) else None
        if version == 1:
            backup = self.directory / "workspace.v1.backup.json"
            if not backup.exists():
                self._write_atomic(backup, raw)
            self.data = self._migrate_v1(data)
            self._save()
        elif version == VERSION:
            self.data = data
            self._file_key = self._stat_key()
        else:
            raise ValueError("Unsupported response workspace version; existing data was not changed")

    def _stat_key(self) -> tuple[int, int, int] | None:
        try:
            stat = self.path.stat()
        except FileNotFoundError:
            return None
        return stat.st_mtime_ns, stat.st_size, stat.st_ino

    def _reload(self) -> None:
        key = self._stat_key()
        if key is None or key == self._file_key:
            return
        data = json.loads(self.path.read_bytes())
        if not isinstance(data, dict) or data.get("version") != VERSION:
            raise ValueError("Unsupported response workspace version; existing data was not changed")
        if data["revision"] != self.data.get("revision"):
            self.data = data
        self._file_key = key

    def _write_atomic(self, path: Path, body: bytes) -> None:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.stem + ".", suffix=".tmp",
                                         delete=False) as output:
            temporary = Path(output.name)
            output.write(body)
        try:
            for attempt in range(10):
                try:
                    _replace(temporary, path)
                    break
                except PermissionError:
                    # Virus scanners and indexers briefly hold files open on Windows.
                    if attempt == 9:
                        raise
                    time.sleep(0.1)
        finally:
            temporary.unlink(missing_ok=True)

    def _save(self) -> None:
        encoded = json.dumps(self.data, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8")
        self._write_atomic(self.path, encoded)
        self._file_key = self._stat_key()

    @contextmanager
    def _locked(self) -> Iterator[None]:
        """Hold both locks; re-read the file if another process changed it."""
        with self.lock:
            if self.lock.depth == 1:
                self._reload()
            yield

    @contextmanager
    def _edit(self) -> Iterator[dict[str, Any]]:
        """A locked change: saved with a new revision if anything changed; rolled back on error."""
        with self._locked():
            if self._editing:
                raise RuntimeError("Workspace edits cannot be nested")
            before = json.dumps(self.data, ensure_ascii=False, allow_nan=False)
            self._editing = True
            try:
                yield self.data
                if json.dumps(self.data, ensure_ascii=False, allow_nan=False) != before:
                    self.data["revision"] += 1
                    self._save()
            except BaseException:
                self.data = json.loads(before)
                raise
            finally:
                self._editing = False

    def _find(self, collection: str, item_id: Any) -> dict[str, Any]:
        _identifier(item_id)
        for item in self.data[collection]:
            if item["id"] == item_id:
                return item
        raise ValueError("Item not found")

    def _group(self, name: Any) -> str:
        if not isinstance(name, str) or name not in self.config.responses:
            raise ValueError("Choose a configured response group")
        return self.config.responses[name]

    # ---------------------------------------------------------------- migration

    def _migrate_v1(self, old: dict[str, Any]) -> dict[str, Any]:
        settings = old.get("settings") or {}
        data = self._new_data()
        data["omnivoice_settings"] = settings
        data["phrases"] = [{key: phrase[key] for key in ("id", "group", "text", "archived")}
                           for phrase in old.get("phrases", [])]
        reference = old.get("reference")
        if reference:
            transcript = (settings.get("reference_text") or "").strip()
            if len(transcript) > MAX_TEXT_CHARS:
                transcript = ""  # longer than the Space accepts; to be entered again
            data["references"].append({
                "id": reference["id"], "name": "Reference 1", "transcript": transcript,
                "seconds": reference.get("seconds", 0.0), "sample_rate": reference.get("sample_rate", 24000),
                "created_at": reference.get("created_at", _now()), "archived": False,
            })
            if transcript:
                data["controls"]["reference_ids"] = [reference["id"]]
        for job in old.get("jobs", []):
            status = job.get("status", "interrupted")
            error = job.get("error", "")
            if status in _UNFINISHED_JOBS:
                status = "interrupted"
                error = "Studio restarted. Completed takes are saved; retry remaining takes explicitly."
            entries = [{"entry_id": _token(), "phrase_id": entry["phrase_id"], "group": entry["group"],
                        "prefix": entry["prefix"], "text": entry["text"], "replaces": entry.get("replaces")}
                       for entry in job.get("entries", [])]
            migrated = {
                "id": job["id"], "request_id": job.get("request_id") or _token(), "backend": "omnivoice",
                "origin": "studio", "controls": job.get("settings", {}), "entries": entries,
                "status": status, "completed": min(job.get("completed", 0), len(entries)),
                "total": len(entries), "created_at": job.get("created_at", _now()), "started_at": None,
                "finished_at": job.get("finished_at"), "error": error,
                "cancel_requested": bool(job.get("cancel_requested", False)),
                "retried_by": job.get("retried_by"), "owner": None,
            }
            for legacy in ("batch_size", "reference"):
                if legacy in job:
                    migrated[legacy] = job[legacy]
            data["jobs"].append(migrated)
        for candidate in old.get("candidates", []):
            status = candidate.get("status", "pending")
            migrated = {
                "id": candidate["id"], "job_id": candidate["job_id"], "phrase_id": candidate["phrase_id"],
                "group": candidate["group"], "prefix": candidate["prefix"], "text": candidate["text"],
                "backend": "omnivoice", "settings": candidate.get("settings", {}), "generation": None,
                "seconds": candidate.get("seconds", 0.0), "processed": True,
                "created_at": candidate.get("created_at", _now()), "status": status,
                "rejected_by": "user" if status == "rejected" else None, "rating": None, "note": "",
                "replaces": candidate.get("replaces"), "replacement_id": candidate.get("replacement_id"),
                "published": bool(candidate.get("published", False)),
                "published_file": candidate.get("published_file"),
                "published_sha256": candidate.get("published_sha256"),
                "check_state": "skipped", "check": None, "check_error": "", "check_token": None,
                "check_owner": None,
            }
            if "reference_id" in candidate:
                migrated["reference_id"] = candidate["reference_id"]
            data["candidates"].append(migrated)
        return data

    # ---------------------------------------------------------------- processes

    def _process_file(self, process_id: str) -> Path:
        return self.processes_dir / f"{process_id}.json"

    def _register(self) -> None:
        process_id = _token()
        self.processes_dir.mkdir(parents=True, exist_ok=True)
        body = json.dumps({"kind": self.kind, "pid": os.getpid(), "started_at": _now()}).encode("utf-8")
        self._write_atomic(self._process_file(process_id), body)
        self.process_id = process_id

    def _alive(self, process_id: str | None) -> bool:
        """Self-check: the process file still exists (it was not declared dead)."""
        return bool(process_id) and self._process_file(process_id).exists()

    def _process_files(self) -> dict[str, tuple[dict[str, Any] | None, float]]:
        found: dict[str, tuple[dict[str, Any] | None, float]] = {}
        try:
            paths = list(self.processes_dir.glob("*.json"))
        except OSError:
            return found
        for path in paths:
            if not re.fullmatch(r"[a-f0-9]{32}", path.stem):
                continue
            try:
                mtime = path.stat().st_mtime
                info = json.loads(path.read_text(encoding="utf-8"))
            except FileNotFoundError:
                continue
            except (OSError, ValueError):
                info = None
            found[path.stem] = (info if isinstance(info, dict) else None, mtime)
        return found

    def _dead_processes(self) -> list[str]:
        now = time.time()
        dead = []
        for process_id, (info, mtime) in self._process_files().items():
            if process_id == self.process_id:
                continue
            pid = info.get("pid") if info else None
            gone = isinstance(pid, int) and pid != os.getpid() and not _pid_alive(pid)
            if gone or now - mtime > self.dead_after_seconds:
                dead.append(process_id)
        return dead

    def _orphans(self, live: set[str]) -> bool:
        return any(job["owner"] is not None and job["owner"] not in live for job in self.data["jobs"]) or any(
            c["check_owner"] is not None and c["check_owner"] not in live for c in self.data["candidates"])

    def _reap(self) -> None:
        """Inside an edit: release work owned by processes that stopped."""
        for process_id in self._dead_processes():
            self._process_file(process_id).unlink(missing_ok=True)
        live = set(self._process_files())
        for job in self.data["jobs"]:
            if job["owner"] is not None and job["owner"] not in live:
                job.update(status="interrupted", owner=None, finished_at=_now(),
                           error="The process running this job stopped. Completed takes are saved; "
                                 "retry the job to generate the rest.")
        for candidate in self.data["candidates"]:
            if candidate["check_owner"] is not None and candidate["check_owner"] not in live:
                candidate.update(check_state="queued", check_owner=None, check_token=_token())

    def _maybe_reap(self, force: bool = False) -> None:
        if not force and time.monotonic() - self._last_reap < min(1.0, self.heartbeat_seconds):
            return
        self._last_reap = time.monotonic()
        with self._locked():
            needed = bool(self._dead_processes()) or self._orphans(set(self._process_files()))
        if needed:
            with self._edit():
                self._reap()
            self._wake_jobs.set()
            self._wake_checks.set()

    def _ensure_registered(self) -> None:
        if not self._alive(self.process_id):
            self._register()

    def _heartbeat_loop(self) -> None:
        while not self._stop.wait(self.heartbeat_seconds):
            try:
                os.utime(self._process_file(self.process_id))
            except FileNotFoundError:
                # Declared dead (e.g. after sleep): carry on under a new identity;
                # work under the old one is dropped by its self-checks.
                if not self._closed:
                    try:
                        self._register()
                    except OSError:
                        logger.exception("Could not register the response workspace process")
            except OSError:
                pass
            try:
                self._maybe_reap(force=True)
            except ValueError:
                pass  # busy; next beat
            except Exception:
                logger.exception("Response workspace heartbeat failed")

    # ------------------------------------------------------------------ reading

    def _live_processes(self) -> dict[str, dict[str, Any]]:
        result = {}
        for process_id, (info, mtime) in self._process_files().items():
            if not info or info.get("kind") not in ("studio", "cli"):
                continue
            result[process_id] = {
                "kind": info["kind"], "pid": info.get("pid"), "started_at": info.get("started_at"),
                "heartbeat": datetime.fromtimestamp(mtime, timezone.utc).isoformat(),
            }
        return result

    def _process_device(self) -> str:
        return self.data["checker"]["device"] if self.kind == "studio" else self._device

    def _checker_status(self) -> dict[str, Any]:
        queued = sum(c["check_state"] == "queued" for c in self.data["candidates"])
        return {"state": self._checker_state, "device": self._process_device(), "queued": queued,
                "message": self._checker_message}

    def snapshot(self, since_revision: int | None = None) -> dict[str, Any] | None:
        """The ``state`` payload; ``None`` if nothing changed since ``since_revision``."""
        if since_revision is not None and (isinstance(since_revision, bool) or not isinstance(since_revision, int)):
            raise ValueError("since must be a revision number")
        self._maybe_reap()
        with self._locked():
            processes = self._live_processes()
            status = self._checker_status()
            key = (tuple(sorted(processes)), status["state"], status["device"], status["message"])
            if key != self._volatile_key:
                self._volatile_key = key
                self._volatile_changed = time.monotonic()
            # A page polling Studio also needs process and checker changes, which do not
            # move the revision; a one-shot CLI call has no earlier view to compare, so
            # only the revision counts there.
            quiet = (self.kind == "cli"
                     or time.monotonic() - self._volatile_changed > _VOLATILE_GRACE_SECONDS)
            if since_revision == self.data["revision"] and quiet:
                return None
            result = deepcopy(self.data)
        result["groups"] = [
            {"name": name, "prefix": prefix,
             "commands": [{"name": c.name, "utterance": c.utterance}
                          for c in self.config.commands.values() if c.response == name]}
            for name, prefix in self.config.responses.items()
        ]
        for item in result["candidates"]:
            item["audio_url"] = f"/api/responses/audio/{item['id']}"
        for item in result["references"]:
            item["audio_url"] = f"/api/responses/reference-audio/{item['id']}"
        result["busy"] = any(j["status"] in _UNFINISHED_JOBS for j in result["jobs"])
        result["processes"] = processes
        result["checker_status"] = status
        result["tags"] = {"style": sorted(known_tags() - SOUND_TAGS), "sound": sorted(SOUND_TAGS)}
        result["limits"] = {"max_lines_per_job": MAX_LINES_PER_JOB, "max_takes_per_job": MAX_TAKES_PER_JOB,
                            "max_queued_jobs": MAX_QUEUED_JOBS, "frame_seconds": FRAME_SECONDS,
                            "max_text_chars": MAX_TEXT_CHARS}
        return result

    def audio_path(self, item_id: str) -> Path:
        """A take's playback WAV."""
        with self._locked():
            self._find("candidates", item_id)
        return self.directory / "candidates" / f"{_identifier(item_id)}.wav"

    def reference_audio_path(self, item_id: str) -> Path:
        with self._locked():
            self._find("references", item_id)
        return self.directory / "references" / f"{_identifier(item_id)}.wav"

    # -------------------------------------------------------------------- lines

    def save_phrase(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Edit a line, or add one (an active line with the same text is reused)."""
        group = payload.get("group")
        self._group(group)
        text = _phrase_text(payload.get("text"))
        with self._edit():
            if payload.get("id"):
                phrase = self._find("phrases", payload["id"])
                if phrase["group"] != group:
                    raise ValueError("A phrase cannot be moved between groups")
                phrase["text"] = text
            else:
                phrase = self._phrase_for(group, text)
            result = deepcopy(phrase)
        return {"phrase": result, "unknown_tags": unknown_tags(text)}

    def _phrase_for(self, group: str, text: str) -> dict[str, Any]:
        """Inside an edit: the active line with exactly this text in the group, or a new one."""
        for phrase in self.data["phrases"]:
            if phrase["group"] == group and phrase["text"] == text and not phrase["archived"]:
                return phrase
        if len(self.data["phrases"]) >= MAX_PHRASES:
            raise ValueError(f"The workspace already has {MAX_PHRASES} phrases")
        phrase = {"id": _token(), "group": group, "text": text, "archived": False}
        self.data["phrases"].append(phrase)
        return phrase

    def archive_phrase(self, item_id: str, archived: bool) -> dict[str, Any]:
        if not isinstance(archived, bool):
            raise ValueError("Invalid archive choice")
        with self._edit():
            phrase = self._find("phrases", item_id)
            phrase["archived"] = archived
            return {"phrase": deepcopy(phrase)}

    # --------------------------------------------------------------- references

    def add_reference(self, audio: bytes, name: str = "", transcript: str = "") -> dict[str, Any]:
        """Convert and store a reference; without a transcript it cannot be used yet."""
        if not isinstance(name, str) or len(name.strip()) > MAX_NAME_CHARS:
            raise ValueError(f"A reference name is text of at most {MAX_NAME_CHARS} characters")
        transcript = _transcript(transcript)
        body = normalize_reference_audio(audio)
        with wave.open(BytesIO(body), "rb") as wav:
            rate, count = wav.getframerate(), wav.getnframes()
        reference = {"id": _token(), "name": name.strip(), "transcript": transcript,
                     "seconds": count / rate, "sample_rate": rate, "created_at": _now(), "archived": False}
        path = self.directory / "references" / f"{reference['id']}.wav"
        path.parent.mkdir(exist_ok=True)
        self._write_atomic(path, body)
        try:
            with self._edit():
                if len(self.data["references"]) >= MAX_REFERENCES:
                    raise ValueError(f"The workspace already has {MAX_REFERENCES} references")
                reference["name"] = reference["name"] or f"Reference {len(self.data['references']) + 1}"
                self.data["references"].append(deepcopy(reference))
        except BaseException:
            path.unlink(missing_ok=True)
            raise
        return {"reference": reference}

    def update_reference(self, payload: dict[str, Any]) -> dict[str, Any]:
        changes: dict[str, Any] = {}
        if "name" in payload:
            name = payload["name"]
            if not isinstance(name, str) or not 1 <= len(name.strip()) <= MAX_NAME_CHARS:
                raise ValueError(f"Enter a reference name of 1–{MAX_NAME_CHARS} characters")
            changes["name"] = name.strip()
        if "transcript" in payload:
            changes["transcript"] = _transcript(payload["transcript"])
        if "archived" in payload:
            if not isinstance(payload["archived"], bool):
                raise ValueError("Invalid archive choice")
            changes["archived"] = payload["archived"]
        with self._edit():
            reference = self._find("references", payload.get("id"))
            reference.update(changes)
            if reference["archived"]:
                ids = self.data["controls"]["reference_ids"]
                self.data["controls"]["reference_ids"] = [i for i in ids if i != reference["id"]]
            return {"reference": deepcopy(reference)}

    # ----------------------------------------------------------------- controls

    def _controls(self, raw: Any) -> dict[str, Any]:
        """Inside a lock: complete, validated form controls (missing keys take defaults)."""
        if not isinstance(raw, dict):
            raise ValueError("Controls must be an object")
        unknown = set(raw) - set(DEFAULT_CONTROLS)
        if unknown:
            raise ValueError(f"Unsupported control: {sorted(unknown)[0]}")
        controls = {**deepcopy(DEFAULT_CONTROLS), **raw}
        ids = controls["reference_ids"]
        if not isinstance(ids, list) or len(ids) > MAX_REFERENCES_PER_JOB:
            raise ValueError(f"Choose at most {MAX_REFERENCES_PER_JOB} references")
        for item_id in ids:
            self._find("references", item_id)
        if len(set(ids)) != len(ids):
            raise ValueError("Choose each reference only once")
        caption = controls["caption"]
        if not isinstance(caption, str):
            raise ValueError("The caption must be text")
        for name in ("top_k", "max_frames", "seed", "takes"):
            value = controls[name]
            if isinstance(value, float) and value.is_integer():
                controls[name] = int(value)
        try:
            settings = DramaSettings(caption=caption.strip(), temperature=controls["temperature"],
                                     top_p=controls["top_p"], top_k=controls["top_k"],
                                     max_frames=controls["max_frames"], seed=controls["seed"])
            validate_settings(settings)
        except TypeError as exc:
            raise ValueError("Controls must be numbers") from exc
        _integer(controls["takes"], "Takes per line", 1, MAX_TAKES_PER_LINE)
        return {"reference_ids": list(ids), "caption": settings.caption,
                "temperature": float(settings.temperature), "top_p": float(settings.top_p),
                "top_k": int(settings.top_k), "max_frames": int(settings.max_frames),
                "seed": int(settings.seed), "takes": controls["takes"]}

    def _job_controls(self, controls: dict[str, Any], seed: int | None = None) -> dict[str, Any]:
        """Inside a lock: a job's controls from form controls (references expanded)."""
        references = []
        for item_id in controls["reference_ids"]:
            reference = self._find("references", item_id)
            if reference["archived"]:
                raise ValueError(f"Restore the reference '{reference['name']}' before using it")
            if not reference["transcript"]:
                raise ValueError(f"Add the transcript of '{reference['name']}' before using it")
            references.append({"id": item_id, "transcript": reference["transcript"]})
        return {"references": references, "caption": controls["caption"],
                "temperature": controls["temperature"], "top_p": controls["top_p"],
                "top_k": controls["top_k"], "max_frames": controls["max_frames"],
                "seed": controls["seed"] if seed is None else seed}

    def save_controls(self, controls: dict[str, Any]) -> dict[str, Any]:
        with self._edit():
            self.data["controls"] = self._controls(controls)
            return {"controls": deepcopy(self.data["controls"])}

    # --------------------------------------------------------------- generation

    def _ids(self, payload: dict[str, Any], key: str, maximum: int = MAX_TAKES_PER_JOB) -> list[str]:
        ids = payload.get(key)
        if not isinstance(ids, list) or not 1 <= len(ids) <= maximum:
            raise ValueError(f"Select 1–{maximum} items")
        for item_id in ids:
            _identifier(item_id)
        return list(dict.fromkeys(ids))

    def _being_replaced(self) -> set[str]:
        return {entry["replaces"] for job in self.data["jobs"] if job["status"] in _UNFINISHED_JOBS
                for entry in job["entries"][job["completed"]:] if entry["replaces"]}

    def _replacement_entries(self, candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
        pending = self._being_replaced()
        entries = []
        for candidate in candidates:
            if candidate["replacement_id"] or candidate["id"] in pending:
                raise ValueError("A take was already replaced; replace its replacement instead")
            entries.append({"phrase_id": candidate["phrase_id"], "group": candidate["group"],
                            "prefix": self._group(candidate["group"]), "text": candidate["text"],
                            "replaces": candidate["id"]})
        return entries

    @staticmethod
    def _source_controls(settings: Any) -> dict[str, Any]:
        if not isinstance(settings, dict) or "references" not in settings:
            raise ValueError("OmniVoice takes have no Drama controls; give controls for the new takes")
        return {**deepcopy(settings), "seed": -1}

    @staticmethod
    def _take_caption(candidate: dict[str, Any], fallback: str) -> str:
        """The caption a take was made with (``fallback`` for an OmniVoice take)."""
        settings = candidate.get("settings")
        if candidate.get("backend") == "drama" and isinstance(settings, dict) and isinstance(settings.get("caption"), str):
            return settings["caption"]
        return fallback

    def _caption_map(self, raw: Any, kind: str) -> dict[str, str]:
        """Validated ``group_captions`` (group name → caption) or ``line_captions`` (line id → caption)."""
        if raw is None:
            return {}
        if not isinstance(raw, dict):
            raise ValueError(f"{kind.capitalize()} captions must be an object")
        result = {}
        for key, caption in raw.items():
            if kind == "group":
                if key not in self.config.responses:
                    raise ValueError(f"Unknown response group '{key}' in the group captions")
            else:
                _identifier(key)
            _check_caption(caption, f"The caption for {kind} {key}")
            result[key] = caption.strip()
        return result

    def generate(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Queue a Drama job and return it; this process runs it when its turn comes."""
        if not isinstance(payload, dict):
            raise ValueError("Use a JSON object")
        request_id = _identifier(payload.get("request_id"))
        modes = [key for key in ("phrase_ids", "texts", "candidate_ids", "replace_failed",
                                 "like_candidate_id", "retry_job_id") if payload.get(key) is not None]
        if len(modes) != 1:
            raise ValueError("Choose one thing to generate: lines, takes to replace, a take to vary, or a job to retry")
        mode = modes[0]
        if self._closed:
            raise ValueError("This workspace is closing")
        self._ensure_registered()
        with self._edit():
            previous = next((j for j in self.data["jobs"] if j["request_id"] == request_id), None)
            if previous:
                return deepcopy(previous)
            form = None
            if payload.get("controls") is not None:
                form = self._controls(payload["controls"])
            elif mode in ("phrase_ids", "texts"):
                raise ValueError("Give the controls for this job")
            group_captions = self._caption_map(payload.get("group_captions"), "group")
            line_captions = self._caption_map(payload.get("line_captions"), "line")
            keep = payload.get("keep_captions", False)
            if not isinstance(keep, bool):
                raise ValueError("keep_captions must be true or false")
            if keep and mode not in ("candidate_ids", "replace_failed", "like_candidate_id"):
                raise ValueError("keep_captions applies only to replacing takes or making more like a take")
            if mode == "retry_job_id" and (group_captions or line_captions):
                raise ValueError("A retry keeps the job's own captions; give no captions")
            retry = None
            if mode in ("phrase_ids", "texts"):
                assert form is not None
                if mode == "texts":
                    texts = payload["texts"]
                    if not isinstance(texts, list) or not 1 <= len(texts) <= MAX_LINES_PER_JOB:
                        raise ValueError(f"Give 1–{MAX_LINES_PER_JOB} lines")
                    group = payload.get("group")
                    self._group(group)
                    found = [self._phrase_for(group, _phrase_text(text)) for text in texts]
                    phrases = list({p["id"]: p for p in found}.values())
                else:
                    phrases = [self._find("phrases", item_id)
                               for item_id in self._ids(payload, "phrase_ids", MAX_LINES_PER_JOB)]
                entries = []
                for phrase in phrases:
                    if phrase["archived"]:
                        raise ValueError("Restore the phrase before generating it")
                    prefix = self._group(phrase["group"])
                    entries.extend({"phrase_id": phrase["id"], "group": phrase["group"], "prefix": prefix,
                                    "text": phrase["text"], "replaces": None} for _ in range(form["takes"]))
                controls = self._job_controls(form)
                bases = [form["caption"]] * len(entries)
            elif mode == "candidate_ids":
                candidates = [self._find("candidates", item_id) for item_id in self._ids(payload, "candidate_ids")]
                entries = self._replacement_entries(candidates)
                if form is not None:
                    controls = self._job_controls(form, seed=-1)
                    bases = [self._take_caption(c, form["caption"]) if keep else form["caption"]
                             for c in candidates]
                else:
                    # Each take keeps its own caption; everything else must agree.
                    sources = [self._source_controls(c["settings"]) for c in candidates]
                    shared = [{k: v for k, v in source.items() if k != "caption"} for source in sources]
                    if any(item != shared[0] for item in shared):
                        raise ValueError("These takes were made with different controls; give the controls to use")
                    controls = sources[0]
                    bases = [source["caption"] for source in sources]
            elif mode == "replace_failed":
                job = self._find("jobs", payload["replace_failed"])
                pending = self._being_replaced()
                failed = [c for c in self.data["candidates"] if c["job_id"] == job["id"]
                          and c["check_state"] == "done" and c["check"]["status"] == "fail"
                          and not c["replacement_id"] and c["id"] not in pending]
                if not failed:
                    raise ValueError("That job has no failed takes left to replace")
                entries = self._replacement_entries(failed)
                if form is not None:
                    controls = self._job_controls(form, seed=-1)
                    bases = [self._take_caption(c, form["caption"]) if keep else form["caption"]
                             for c in failed]
                elif job["backend"] == "drama":
                    controls = {**deepcopy(job["controls"]), "seed": -1}
                    bases = [self._take_caption(c, controls["caption"]) for c in failed]
                else:
                    raise ValueError("Give controls to replace takes of an OmniVoice job")
            elif mode == "like_candidate_id":
                source = self._find("candidates", payload["like_candidate_id"])
                takes = _integer(payload.get("takes", form["takes"] if form else 1), "Takes", 1, MAX_TAKES_PER_LINE)
                controls = self._job_controls(form, seed=-1) if form else self._source_controls(source["settings"])
                caption = (self._take_caption(source, controls["caption"]) if keep or not form
                           else form["caption"])
                entries = [{"phrase_id": source["phrase_id"], "group": source["group"],
                            "prefix": self._group(source["group"]), "text": source["text"], "replaces": None}
                           for _ in range(takes)]
                bases = [caption] * takes
            else:
                retry = self._find("jobs", payload["retry_job_id"])
                if retry["backend"] != "drama":
                    raise ValueError("OmniVoice jobs cannot be retried; generate new takes with Drama")
                if retry["status"] not in {"failed", "interrupted", "cancelled"}:
                    raise ValueError("Only unfinished jobs can be retried")
                if retry["retried_by"]:
                    raise ValueError("This job was already retried; use its latest retry")
                entries = [{key: entry[key] for key in ("phrase_id", "group", "prefix", "text", "replaces")}
                           for entry in retry["entries"][retry["completed"]:]]
                for entry in entries:
                    self._group(entry["group"])
                controls = deepcopy(retry["controls"])
                bases = job_captions(retry)[retry["completed"]:]
                if controls["seed"] != -1:
                    # Keep each remaining line's seed: entry i of the old job had seed + i.
                    controls["seed"] = (controls["seed"] + retry["completed"]) % (MAX_SEED + 1)
            if not 1 <= len(entries) <= MAX_TAKES_PER_JOB:
                raise ValueError(f"Generate 1–{MAX_TAKES_PER_JOB} takes per job")
            groups = {entry["group"] for entry in entries}
            lines = {entry["phrase_id"] for entry in entries}
            for name in group_captions:
                if name not in groups:
                    raise ValueError(f"The group caption for '{name}' matches no line of this job")
            for item_id in line_captions:
                if item_id not in lines:
                    raise ValueError(f"The line caption for {item_id} matches no line of this job")
            # The most specific caption wins: the line's, its group's, then the base.
            captions = [line_captions.get(entry["phrase_id"], group_captions.get(entry["group"], base))
                        for entry, base in zip(entries, bases)]
            # The default caption (for lines without their own): the form's, else the source job's.
            if form is not None and mode != "retry_job_id":
                default = form["caption"]
            elif mode in ("retry_job_id", "replace_failed", "like_candidate_id"):
                default = controls["caption"]
            else:
                default = ""
            controls = _with_captions(controls, captions, default)
            if controls["references"] and payload.get("consent_to_upload") is not True:
                raise ValueError("Confirm permission to send the references and text to Hugging Face")
            if sum(j["status"] == "queued" for j in self.data["jobs"]) >= MAX_QUEUED_JOBS:
                raise ValueError(f"{MAX_QUEUED_JOBS} jobs are already waiting; wait for one to finish")
            reference_seconds = sum(self._find("references", r["id"])["seconds"] for r in controls["references"])
            transcripts = [r["transcript"] for r in controls["references"]]
            for text, caption in {(entry["text"], caption) for entry, caption in zip(entries, captions)}:
                max_lines_per_call([text], controls["max_frames"], transcripts, reference_seconds,
                                   caption=caption)
            if form is not None and payload.get("save_controls") is True:
                self.data["controls"] = form
            job = {"id": _token(), "request_id": request_id, "backend": "drama", "origin": self.kind,
                   "controls": controls, "entries": [{"entry_id": _token(), **entry} for entry in entries],
                   "status": "queued", "completed": 0, "total": len(entries), "created_at": _now(),
                   "started_at": None, "finished_at": None, "error": "", "cancel_requested": False,
                   "retried_by": None, "owner": self.process_id}
            self.data["jobs"].append(job)
            if retry is not None:
                retry["retried_by"] = job["id"]
            result = deepcopy(job)
        self._wake_jobs.set()
        return result

    def _job_loop(self) -> None:
        while not self._stop.is_set():
            self._wake_jobs.clear()
            waiting = False
            try:
                claimed, waiting = self._claim_job()
                if claimed:
                    self._run_job(*claimed)
                    continue
            except ValueError:
                waiting = True  # busy
            except Exception:
                logger.exception("Response job scheduling failed")
            self._wake_jobs.wait(self.poll_seconds if waiting else 5.0)

    def _claim_job(self) -> tuple[tuple[str, str] | None, bool]:
        """Start this process's job if it is the oldest queued one and none runs."""
        self._maybe_reap()
        with self._edit():
            owner = self.process_id
            jobs = self.data["jobs"]
            if self._closed or not self._alive(owner):
                return None, False
            if not any(j["status"] == "queued" and j["owner"] == owner for j in jobs):
                return None, False
            if any(j["status"] == "running" for j in jobs):
                return None, True
            first = next(j for j in jobs if j["status"] == "queued")
            if first["owner"] != owner:
                return None, True
            first.update(status="running", started_at=_now())
            return (first["id"], owner), False

    def _own_job(self, job_id: str, owner: str) -> dict[str, Any] | None:
        """Inside a lock: the job if this process still runs it (self-check)."""
        if not self._alive(owner):
            return None
        job = self._find("jobs", job_id)
        if job["owner"] != owner or job["status"] != "running":
            return None
        return job

    def _plan_chunk(self, job: dict[str, Any]) -> _Chunk:
        start = job["completed"]
        controls = deepcopy(job["controls"])
        transcripts = [r["transcript"] for r in controls["references"]]
        reference_seconds = sum(self._find("references", r["id"])["seconds"] for r in controls["references"])
        texts: list[str] = []
        characters = 0
        for entry in job["entries"][start:start + MAX_LINES_PER_CALL]:
            if texts and characters + len(entry["text"]) > MAX_TOTAL_CHARS:
                break
            texts.append(entry["text"])
            characters += len(entry["text"])
        captions = job_captions(job)[start:start + len(texts)]
        count = max_lines_per_call(texts, controls["max_frames"], transcripts, reference_seconds,
                                   captions=captions)
        captions = captions[:count]
        seed = controls["seed"]
        settings = DramaSettings(
            caption=captions[0] if len(set(captions)) == 1 else controls["caption"],
            temperature=controls["temperature"], top_p=controls["top_p"],
            top_k=controls["top_k"], max_frames=controls["max_frames"],
            seed=-1 if seed == -1 else (seed + start) % (MAX_SEED + 1),
        )
        references = [DramaReference(self.directory / "references" / f"{_identifier(r['id'])}.wav", r["transcript"])
                      for r in controls["references"]]
        return _Chunk(start, deepcopy(job["entries"][start:start + count]), controls, settings, references,
                      captions)

    def _store_audio(self, chunk: _Chunk, batch: Any, space: str) -> tuple[list[dict[str, Any]], list[Path]]:
        """Outside the lock: keep each raw WAV and make its playback copy."""
        paths = list(batch.audio_paths)
        items = (batch.remote_metrics or {}).get("items")
        if len(paths) != len(chunk.entries):
            raise ValueError("The Space returned an incomplete batch")
        if not isinstance(items, list) or len(items) != len(chunk.entries):
            raise ValueError("The Space returned no per-line details")
        directory = self.directory / "candidates"
        directory.mkdir(exist_ok=True)
        candidates: list[dict[str, Any]] = []
        created: list[Path] = []
        try:
            shared = {key: value for key, value in chunk.controls.items() if key != "captions"}
            for entry, source, item, caption in zip(chunk.entries, paths, items, chunk.captions):
                if (not isinstance(item, dict) or item.get("finish_reason") not in ("eos", "length")
                        or any(isinstance(item.get(k), bool) or not isinstance(item.get(k), int)
                               for k in ("seed", "frames"))
                        or isinstance(item.get("audio_seconds"), bool)
                        or not isinstance(item.get("audio_seconds"), (int, float))):
                    raise ValueError("The Space returned incomplete per-line details")
                candidate_id = _token()
                raw = directory / f"{candidate_id}.raw.wav"
                playback = directory / f"{candidate_id}.wav"
                created += [raw, playback]
                shutil.copyfile(source, raw)
                raw_seconds = _wav_seconds(raw)
                try:
                    seconds, processed = process_wav(
                        raw, playback, max_pause_seconds=MAX_PAUSE_SECONDS).output_seconds, True
                except ValueError:
                    # Near-silent: play the raw take; the checker will call it silent.
                    shutil.copyfile(raw, playback)
                    seconds, processed = raw_seconds, False
                candidates.append({
                    "id": candidate_id, "job_id": None, "phrase_id": entry["phrase_id"],
                    "group": entry["group"], "prefix": entry["prefix"], "text": entry["text"],
                    "backend": "drama", "settings": {**deepcopy(shared), "caption": caption},
                    "generation": {"seed": item["seed"], "finish_reason": item["finish_reason"],
                                   "frames": item["frames"], "audio_seconds": float(item["audio_seconds"]),
                                   "space": space},
                    "seconds": seconds, "processed": processed, "created_at": _now(),
                    "status": "pending", "rejected_by": None, "rating": None, "note": "",
                    "replaces": entry["replaces"], "replacement_id": None, "published": False,
                    "published_file": None, "published_sha256": None, "check_state": "queued",
                    "check": None, "check_error": "", "check_token": _token(), "check_owner": None,
                })
        except BaseException:
            for path in created:
                path.unlink(missing_ok=True)
            raise
        return candidates, created

    def _run_job(self, job_id: str, owner: str) -> None:
        generator = None
        try:
            while True:
                def plan() -> Any:
                    job = self._own_job(job_id, owner)
                    if job is None:
                        return None
                    if job["cancel_requested"] or job["completed"] >= job["total"]:
                        status = "cancelled" if job["completed"] < job["total"] else "completed"
                        job.update(status=status, finished_at=_now(), owner=None)
                        return None
                    return self._plan_chunk(job)
                chunk = self._job_edit(plan)
                if chunk is None:
                    return
                if generator is None:
                    generator = self.generator_factory()
                own = chunk.own_captions
                batch = generator.generate_batch(
                    texts=[entry["text"] for entry in chunk.entries], references=chunk.references,
                    settings=chunk.settings, consent_to_upload=True,
                    **({"captions": own} if own is not None else {}),
                )
                space = getattr(generator, "space_id", DEFAULT_DRAMA_SPACE_ID)
                candidates, created = self._store_audio(chunk, batch, space)
                def store() -> None:
                    job = self._own_job(job_id, owner)
                    if job is None or job["completed"] != chunk.start:
                        raise _Abandoned
                    for candidate in candidates:
                        candidate["job_id"] = job_id
                        self.data["candidates"].append(deepcopy(candidate))
                        if candidate["replaces"]:
                            try:
                                replaced = self._find("candidates", candidate["replaces"])
                            except ValueError:
                                continue
                            replaced["replacement_id"] = candidate["id"]
                    job["completed"] += len(candidates)
                try:
                    self._job_edit(store)
                except BaseException:
                    for path in created:
                        path.unlink(missing_ok=True)
                    raise
                self._wake_checks.set()
        except _Abandoned:
            return
        except Exception as exc:
            def record_failure() -> None:
                job = self._own_job(job_id, owner)
                if job is not None:
                    job.update(status="failed", error=_message(exc), finished_at=_now(), owner=None)
            try:
                self._job_edit(record_failure, seconds=None)
            except Exception:
                logger.exception("Could not record a failed response job")
        finally:
            self._wake_jobs.set()

    def _job_edit(self, change: Any, *, seconds: float | None = _JOB_WRITE_RETRY_SECONDS) -> Any:
        """``change()`` inside ``_edit``, retried while the lock or the file is briefly refused.

        A job has often spent Space quota by the time it writes, so a moment of lock
        contention or a held ``workspace.json`` must not fail it. ``seconds=None``
        retries until the process closes (used to record a failure, so a job is never
        left running with a live owner).
        """
        deadline = None if seconds is None else time.monotonic() + seconds
        while True:
            try:
                with self._edit():
                    return change()
            except Exception as exc:
                transient = isinstance(exc, PermissionError) or (
                    isinstance(exc, ValueError) and str(exc) == BUSY_MESSAGE)
                if (not transient or self._stop.is_set()
                        or (deadline is not None and time.monotonic() >= deadline)):
                    raise
            self._stop.wait(0.5)

    def cancel(self, job_id: str) -> dict[str, Any]:
        """A queued job is cancelled now; a running one stops after its chunk in flight."""
        with self._edit():
            job = self._find("jobs", job_id)
            if job["status"] == "queued":
                job.update(status="cancelled", cancel_requested=True, finished_at=_now(), owner=None)
            elif job["status"] == "running":
                job["cancel_requested"] = True
            result = deepcopy(job)
        self._wake_jobs.set()
        return result

    def wait(self, job_id: str, timeout: float | None = None, checks: bool = True) -> dict[str, Any]:
        """Block until the job finished and, with ``checks``, all its takes are checked.

        Queued checks of the job are done in the calling thread. Raises TimeoutError,
        or CheckerUnavailable (before waiting) when ``checks`` and this process cannot
        check.
        """
        _identifier(job_id)
        deadline = None if timeout is None else time.monotonic() + timeout
        checker = self._load_checker() if checks else None
        while True:
            self._maybe_reap()
            with self._locked():
                job = deepcopy(self._find("jobs", job_id))
                takes = [c for c in self.data["candidates"] if c["job_id"] == job_id]
                queued = {c["id"] for c in takes if c["check_state"] == "queued"}
                settled = all(c["check_state"] in _FINAL_CHECK_STATES for c in takes)
            if job["status"] not in _UNFINISHED_JOBS and (not checks or settled):
                return job
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError(f"The job is still {job['status']} after {timeout:g} s")
            if checks and queued and self._check_one(checker, queued):
                continue
            pause = self.poll_seconds
            if deadline is not None:
                pause = max(0.0, min(pause, deadline - time.monotonic()))
            time.sleep(pause)

    # ----------------------------------------------------------------- checking

    def _set_checker_state(self, state: str, message: str = "") -> None:
        self._checker_state, self._checker_message = state, message

    def _load_checker(self, device: str | None = None) -> Any:
        """The loaded checker for this process's device; raises CheckerUnavailable."""
        if device is None:
            with self._locked():
                device = self._process_device()
        with self._checker_lock:
            if self._checker is not None and self._checker_device == device:
                return self._checker
            self._checker = None
            self._set_checker_state("loading")
            try:
                checker = self.checker_factory(device)
            except CheckerUnavailable as exc:
                self._checker_failed = device
                self._set_checker_state("unavailable", _message(exc))
                raise
            except Exception as exc:
                self._checker_failed = device
                message = f"The take checker could not load ({_message(exc)}). {CHECK_INSTALL_HINT}"
                self._set_checker_state("unavailable", message)
                raise CheckerUnavailable(message) from exc
            self._checker, self._checker_device, self._checker_failed = checker, device, None
            self._set_checker_state("idle")
            return checker

    def _check_one(self, checker: Any, allowed: set[str] | None = None) -> bool:
        """Claim the oldest queued take (of ``allowed``), check it, store the result."""
        with self._edit():
            owner = self.process_id
            if not self._alive(owner):
                return False
            candidate = next((c for c in self.data["candidates"] if c["check_state"] == "queued"
                              and (allowed is None or c["id"] in allowed)), None)
            if candidate is None:
                return False
            candidate.update(check_state="running", check_owner=owner)
            candidate_id, token, text = candidate["id"], candidate["check_token"], candidate["text"]
            finish_reason = (candidate["generation"] or {}).get("finish_reason")
        directory = self.directory / "candidates"
        raw = directory / f"{candidate_id}.raw.wav"
        path = raw if raw.exists() else directory / f"{candidate_id}.wav"
        self._set_checker_state("checking")
        try:
            result, error = checker.check(path, text, finish_reason).to_dict(), ""
        except Exception as exc:
            result, error = None, _message(exc)
        finally:
            self._set_checker_state("idle")
        with self._edit():
            candidate = self._find("candidates", candidate_id)
            if (not self._alive(owner) or candidate["check_state"] != "running"
                    or candidate["check_token"] != token or candidate["check_owner"] != owner):
                return True  # rechecked or reclaimed meanwhile: the newer request wins
            if result is not None:
                candidate.update(check=result, check_state="done", check_error="")
            else:
                candidate.update(check_state="error", check_error=error)
            candidate.update(check_token=None, check_owner=None)
        return True

    def _check_loop(self) -> None:
        while not self._stop.is_set():
            self._wake_checks.clear()
            try:
                self._maybe_reap()
                with self._locked():
                    device = self._process_device()
                    pending = any(c["check_state"] == "queued" for c in self.data["candidates"])
                if pending and self._checker_failed != device:
                    if self._check_one(self._load_checker(device)):
                        continue
            except CheckerUnavailable:
                pass  # shown in checker_status; retried after a device change or recheck
            except ValueError:
                pass  # busy
            except Exception:
                logger.exception("Response take checking failed")
            self._wake_checks.wait(max(self.poll_seconds, 1.0))

    def run_checks(self, candidate_ids: list[str] | None = None) -> int:
        """Check queued takes (or exactly the given ones) in this process now.

        Loads the checker first, so ``run_checks([])`` only confirms that this
        process can check. Given takes that already have a result are checked again.
        Returns how many takes were checked.
        """
        checker = self._load_checker()
        allowed = None
        if candidate_ids is not None:
            if not isinstance(candidate_ids, list):
                raise ValueError("Select takes to check")
            allowed = {_identifier(item_id) for item_id in candidate_ids}
            if not allowed:
                return 0
            with self._edit():
                for item_id in allowed:
                    candidate = self._find("candidates", item_id)
                    if candidate["check_state"] != "queued":
                        candidate.update(check_state="queued", check_owner=None, check_token=_token(),
                                         check_error="")
        count = 0
        while self._check_one(checker, allowed):
            count += 1
        return count

    def recheck(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self._edit():
            candidates = [self._find("candidates", item_id) for item_id in self._ids(payload, "candidate_ids")]
            for candidate in candidates:
                # The last result stays on show until the new one replaces it.
                candidate.update(check_state="queued", check_owner=None, check_token=_token(), check_error="")
            result = deepcopy(candidates)
        self._checker_failed = None
        self._wake_checks.set()
        return {"candidates": result}

    def set_checker(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Studio saves the workspace's device; a CLI process sets only its own."""
        device = payload.get("device") if isinstance(payload, dict) else None
        if device not in ASR_DEVICES:
            raise ValueError(f"Choose a checker device: {', '.join(ASR_DEVICES)}")
        if self.kind == "studio":
            with self._edit():
                self.data["checker"]["device"] = device
        else:
            self._device = device
        self._checker_failed = None
        self._wake_checks.set()
        return {"checker": {"device": device}}

    # ------------------------------------------------------------------- review

    def review(self, payload: dict[str, Any]) -> dict[str, Any]:
        status = payload.get("status")
        if status not in {"pending", "kept", "rejected"}:
            raise ValueError("Choose pending, kept, or rejected")
        with self._edit():
            candidates = [self._find("candidates", item_id) for item_id in self._ids(payload, "candidate_ids")]
            if any(c["published"] for c in candidates):
                raise ValueError("Remove the take from playback before changing its review")
            for candidate in candidates:
                candidate.update(status=status, rejected_by="user" if status == "rejected" else None)
            return {"candidates": deepcopy(candidates)}

    def rate(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Set a 1–5 rating (or null) and/or a note; never changes the review."""
        changes: dict[str, Any] = {}
        if "rating" in payload:
            rating = payload["rating"]
            if rating is not None:
                _integer(rating, "Rating", 1, 5)
            changes["rating"] = rating
        if "note" in payload:
            note = payload["note"]
            if not isinstance(note, str) or len(note.strip()) > MAX_NOTE_CHARS:
                raise ValueError(f"A note is text of at most {MAX_NOTE_CHARS} characters")
            changes["note"] = note.strip()
        if not changes:
            raise ValueError("Give a rating or a note")
        with self._edit():
            candidate = self._find("candidates", payload.get("candidate_id"))
            candidate.update(changes)
            return {"candidate": deepcopy(candidate)}

    def publish(self, payload: dict[str, Any]) -> dict[str, Any]:
        created: list[Path] = []
        try:
            with self._edit():
                candidates = [self._find("candidates", item_id) for item_id in self._ids(payload, "candidate_ids")]
                for candidate in candidates:
                    if candidate["status"] != "kept":
                        raise ValueError("Only kept takes can be published")
                    if candidate["published"]:
                        continue
                    prefix = self._group(candidate["group"])
                    if prefix != candidate["prefix"]:
                        raise ValueError("The response configuration changed; generate a new take")
                    filename = f"{prefix}_studio_{_identifier(candidate['id'])}.wav"
                    destination = self.assets_dir / filename
                    if destination.exists():
                        raise ValueError("A playback file already exists; it was not overwritten")
                    _atomic_copy(self.directory / "candidates" / f"{candidate['id']}.wav", destination)
                    created.append(destination)
                    candidate.update(published=True, published_file=filename,
                                     published_sha256=hashlib.sha256(destination.read_bytes()).hexdigest())
        except BaseException:
            for path in created:
                path.unlink(missing_ok=True)
            raise
        return {}

    def unpublish(self, item_id: str) -> dict[str, Any]:
        restore: tuple[Path, Path] | None = None
        try:
            with self._edit():
                candidate = self._find("candidates", item_id)
                if not candidate["published"]:
                    return {}
                filename = candidate["published_file"]
                if not isinstance(filename, str) or Path(filename).name != filename:
                    raise ValueError("Invalid published filename")
                path = self.assets_dir / filename
                if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() != candidate["published_sha256"]:
                    raise ValueError("The playback file changed outside Studio; it was not removed")
                if path.exists():
                    backup = self.directory / "unpublished" / filename
                    backup.parent.mkdir(exist_ok=True)
                    _atomic_copy(path, backup)
                    path.unlink()
                    restore = (backup, path)
                candidate["published"] = False
        except BaseException:
            if restore is not None:
                _atomic_copy(*restore)
            raise
        return {}

    # ------------------------------------------------------------------ closing

    def close(self) -> None:
        """Stop workers, hand back this process's work and remove its process file."""
        if self._closed:
            return
        self._closed = True
        self._stop.set()
        self._wake_jobs.set()
        self._wake_checks.set()
        owner = self.process_id
        try:
            with self._edit():
                who = "Studio" if self.kind == "studio" else "The agent CLI run"
                for job in self.data["jobs"]:
                    if job["owner"] == owner and job["status"] in _UNFINISHED_JOBS:
                        job.update(status="interrupted", owner=None, finished_at=_now(),
                                   error=f"{who} closed before this job finished. Completed takes are saved; "
                                         "retry the job to generate the rest.")
                for candidate in self.data["candidates"]:
                    if candidate["check_owner"] == owner and candidate["check_state"] == "running":
                        candidate.update(check_state="queued", check_owner=None, check_token=_token())
        except Exception:
            logger.exception("Could not hand back this process's response work")
        self._process_file(owner).unlink(missing_ok=True)
        for thread in self._threads:
            if thread is not threading.current_thread():
                thread.join(timeout=2)
        self.lock.close()

    def __enter__(self) -> "ResponseStudio":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

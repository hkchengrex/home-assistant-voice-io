"""Shape checks shared by the checker, the response core, the CLI and the page fixtures.

Each function raises AssertionError naming the first path that breaks the
contract. Extra keys are errors too, so a producer cannot drift silently.
"""

from __future__ import annotations

import re
from typing import Any

HEX32 = re.compile(r"[a-f0-9]{32}")
NUMBER = (int, float)
ORDER = {"info": 0, "warn": 1, "fail": 2}


def _fail(path: str, message: str) -> None:
    raise AssertionError(f"{path}: {message}")


def _keys(obj: Any, path: str, required: set[str], optional: frozenset[str] = frozenset()) -> None:
    if not isinstance(obj, dict):
        _fail(path, f"expected object, got {type(obj).__name__}")
    missing = required - obj.keys()
    extra = obj.keys() - required - optional
    if missing:
        _fail(path, f"missing {sorted(missing)}")
    if extra:
        _fail(path, f"unexpected {sorted(extra)}")


def _type(value: Any, types: Any, path: str, nullable: bool = False) -> None:
    if value is None and nullable:
        return
    allowed = types if isinstance(types, tuple) else (types,)
    if isinstance(value, bool) and bool not in allowed:
        _fail(path, "boolean where a number or text is expected")
    if not isinstance(value, allowed):
        _fail(path, f"expected {types}, got {type(value).__name__}")


def _enum(value: Any, allowed: tuple[str, ...], path: str, nullable: bool = False) -> None:
    if value is None and nullable:
        return
    if value not in allowed:
        _fail(path, f"{value!r} not in {allowed}")


def _id(value: Any, path: str, nullable: bool = False) -> None:
    if value is None and nullable:
        return
    if not isinstance(value, str) or not HEX32.fullmatch(value):
        _fail(path, "expected a 32-character hex id")


def _span(value: Any, path: str, kind: Any, limit: int | None = None) -> None:
    if value is None:
        return
    if not isinstance(value, list) or len(value) != 2:
        _fail(path, "expected [start, end] or null")
    for index, item in enumerate(value):
        _type(item, kind, f"{path}[{index}]")
    if not value[0] <= value[1] or value[0] < 0 or (limit is not None and value[1] > limit):
        _fail(path, f"span {value} out of bounds")


def assert_check_result(obj: Any, path: str = "check") -> None:
    from ha_voice.take_check import DIFF_OPS, ISSUE_KINDS, SEVERITIES, STATUSES

    _keys(obj, path, {"version", "status", "expected_text", "heard_text", "expected_kana",
                      "heard_kana", "diff", "issues", "audio", "asr", "finish_reason"})
    for key in ("version", "expected_text", "heard_text", "expected_kana", "heard_kana"):
        _type(obj[key], str, f"{path}.{key}")
    _enum(obj["status"], STATUSES, f"{path}.status")
    _enum(obj["finish_reason"], ("eos", "length"), f"{path}.finish_reason", nullable=True)
    _type(obj["issues"], list, f"{path}.issues")
    worst = -1
    for index, issue in enumerate(obj["issues"]):
        where = f"{path}.issues[{index}]"
        _keys(issue, where, {"kind", "severity", "detail", "expected_span", "heard_span", "seconds"})
        _enum(issue["kind"], ISSUE_KINDS, f"{where}.kind")
        _enum(issue["severity"], SEVERITIES, f"{where}.severity")
        _type(issue["detail"], str, f"{where}.detail")
        if not issue["detail"].strip():
            _fail(f"{where}.detail", "empty")
        _span(issue["expected_span"], f"{where}.expected_span", int, len(obj["expected_kana"]))
        _span(issue["heard_span"], f"{where}.heard_span", int, len(obj["heard_kana"]))
        _span(issue["seconds"], f"{where}.seconds", NUMBER)
        worst = max(worst, ORDER[issue["severity"]])
    expected_status = {-1: "pass", 0: "pass", 1: "warn", 2: "fail"}[worst]
    if obj["status"] != expected_status:
        _fail(f"{path}.status", f"{obj['status']!r} but the worst issue gives {expected_status!r}")
    _type(obj["diff"], list, f"{path}.diff")
    for index, segment in enumerate(obj["diff"]):
        where = f"{path}.diff[{index}]"
        _keys(segment, where, {"op", "expected", "heard", "issue"})
        _enum(segment["op"], DIFF_OPS, f"{where}.op")
        _type(segment["expected"], str, f"{where}.expected")
        _type(segment["heard"], str, f"{where}.heard")
        if segment["issue"] is not None:
            _type(segment["issue"], int, f"{where}.issue")
            if not 0 <= segment["issue"] < len(obj["issues"]):
                _fail(f"{where}.issue", "no such issue")
        if segment["op"] == "equal" and segment["issue"] is not None:
            _fail(f"{where}.issue", "an equal segment has no issue")
        if segment["op"] != "equal" and segment["issue"] is None:
            _fail(f"{where}.issue", "a difference must point at its issue")
    if "".join(s["expected"] for s in obj["diff"]) != obj["expected_text"]:
        _fail(f"{path}.diff", "expected segments do not rebuild expected_text")
    if "".join(s["heard"] for s in obj["diff"]) != obj["heard_text"]:
        _fail(f"{path}.diff", "heard segments do not rebuild heard_text")
    # Results from before checker version 4 have no pitch.
    _keys(obj["audio"], f"{path}.audio",
          {"duration", "speech_start", "speech_end", "peak_dbfs", "end_dbfs"},
          frozenset({"pitch_hz", "voiced_seconds"}))
    for key in ("duration", "peak_dbfs", "end_dbfs"):
        _type(obj["audio"][key], NUMBER, f"{path}.audio.{key}")
    if "pitch_hz" in obj["audio"]:
        _type(obj["audio"]["pitch_hz"], NUMBER, f"{path}.audio.pitch_hz", nullable=True)
        _type(obj["audio"]["voiced_seconds"], NUMBER, f"{path}.audio.voiced_seconds")
    for key in ("speech_start", "speech_end"):
        _type(obj["audio"][key], NUMBER, f"{path}.audio.{key}", nullable=True)
    _keys(obj["asr"], f"{path}.asr", {"transcriber", "seconds", "no_speech_prob", "avg_logprob"})
    _type(obj["asr"]["transcriber"], str, f"{path}.asr.transcriber")
    for key in ("seconds", "no_speech_prob", "avg_logprob"):
        _type(obj["asr"][key], NUMBER, f"{path}.asr.{key}")


CONTROL_KEYS = {"reference_ids", "caption", "temperature", "top_p", "top_k", "max_frames",
                "seed", "takes"}
JOB_CONTROL_KEYS = (CONTROL_KEYS - {"takes", "reference_ids"}) | {"references"}


def _controls(obj: Any, path: str, keys: set[str], optional: frozenset[str] = frozenset()) -> None:
    _keys(obj, path, keys, optional)
    _type(obj["caption"], str, f"{path}.caption")
    for key in ("temperature", "top_p"):
        _type(obj[key], NUMBER, f"{path}.{key}")
    for key in ("top_k", "max_frames", "seed") + (("takes",) if "takes" in keys else ()):
        _type(obj[key], int, f"{path}.{key}")
    field = "reference_ids" if "reference_ids" in keys else "references"
    _type(obj[field], list, f"{path}.{field}")
    if len(obj[field]) > 3:
        _fail(f"{path}.{field}", "more than 3 references")
    for index, item in enumerate(obj[field]):
        if field == "reference_ids":
            _id(item, f"{path}.reference_ids[{index}]")
        else:
            _keys(item, f"{path}.references[{index}]", {"id", "transcript"})
            _id(item["id"], f"{path}.references[{index}].id")


def _candidate(obj: Any, path: str, snapshot: bool) -> None:
    keys = {"id", "job_id", "phrase_id", "group", "prefix", "text", "backend", "settings",
            "generation", "seconds", "processed", "created_at", "status", "rejected_by",
            "rating", "note", "replaces", "replacement_id", "published", "published_file",
            "published_sha256", "check_state", "check", "check_error", "check_token",
            "check_owner"}
    _keys(obj, path, keys | ({"audio_url"} if snapshot else set()), frozenset({"reference_id"}))
    for key in ("id", "job_id", "phrase_id"):
        _id(obj[key], f"{path}.{key}")
    for key in ("replaces", "replacement_id"):
        _id(obj[key], f"{path}.{key}", nullable=True)
    _enum(obj["backend"], ("drama", "omnivoice"), f"{path}.backend")
    _enum(obj["status"], ("pending", "kept", "rejected"), f"{path}.status")
    _enum(obj["rejected_by"], ("user",), f"{path}.rejected_by", nullable=True)
    if (obj["status"] == "rejected") != (obj["rejected_by"] == "user"):
        _fail(f"{path}.rejected_by", "must be 'user' exactly when rejected")
    if obj["rating"] is not None and obj["rating"] not in (1, 2, 3, 4, 5):
        _fail(f"{path}.rating", "expected 1–5 or null")
    _type(obj["note"], str, f"{path}.note")
    _type(obj["processed"], bool, f"{path}.processed")
    _enum(obj["check_state"], ("queued", "running", "done", "error", "skipped"), f"{path}.check_state")
    _type(obj["check_error"], str, f"{path}.check_error")
    if obj["check"] is not None:
        assert_check_result(obj["check"], f"{path}.check")
    if obj["check_state"] == "done" and obj["check"] is None:
        _fail(f"{path}.check", "missing for a done check")
    if obj["check_state"] == "skipped" and obj["check"] is not None:
        _fail(f"{path}.check", "set on a skipped check")
    if obj["check_state"] in ("queued", "running"):
        _id(obj["check_token"], f"{path}.check_token")
    if obj["check_state"] == "running":
        _id(obj["check_owner"], f"{path}.check_owner")
    elif obj["check_owner"] is not None:
        _fail(f"{path}.check_owner", "set while the check is not running")
    if obj["backend"] == "drama":
        _controls(obj["settings"], f"{path}.settings", JOB_CONTROL_KEYS)
        _keys(obj["generation"], f"{path}.generation",
              {"seed", "finish_reason", "frames", "audio_seconds", "space"})
        _enum(obj["generation"]["finish_reason"], ("eos", "length"), f"{path}.generation.finish_reason")
        if obj["check"] is not None and obj["check"]["finish_reason"] != obj["generation"]["finish_reason"]:
            _fail(f"{path}.check.finish_reason", "differs from generation.finish_reason")
    elif obj["generation"] is not None:
        _fail(f"{path}.generation", "must be null for omnivoice takes")
    if snapshot and obj["audio_url"] != f"/api/responses/audio/{obj['id']}":
        _fail(f"{path}.audio_url", "wrong audio URL")


def _job(obj: Any, path: str) -> None:
    _keys(obj, path, {"id", "request_id", "backend", "origin", "controls", "entries", "status",
                      "completed", "total", "created_at", "started_at", "finished_at", "error",
                      "cancel_requested", "retried_by", "owner"},
          frozenset({"batch_size", "reference"}))  # legacy omnivoice fields
    _id(obj["id"], f"{path}.id")
    _id(obj["owner"], f"{path}.owner", nullable=True)
    _enum(obj["backend"], ("drama", "omnivoice"), f"{path}.backend")
    _enum(obj["origin"], ("studio", "cli"), f"{path}.origin")
    _enum(obj["status"], ("queued", "running", "completed", "failed", "cancelled", "interrupted"),
          f"{path}.status")
    if (obj["status"] in ("queued", "running")) != (obj["owner"] is not None):
        _fail(f"{path}.owner", "set exactly while the job is queued or running")
    if obj["backend"] == "drama":
        # ``captions``: each entry's caption, present only when they differ.
        _controls(obj["controls"], f"{path}.controls", JOB_CONTROL_KEYS, frozenset({"captions"}))
        captions = obj["controls"].get("captions")
        if captions is not None:
            _type(captions, list, f"{path}.controls.captions")
            if len(captions) != len(obj["entries"]) or not all(isinstance(c, str) for c in captions):
                _fail(f"{path}.controls.captions", "expected one caption per entry")
            if len(set(captions)) < 2:
                _fail(f"{path}.controls.captions", "present although every entry has the same caption")
    if not 0 <= obj["completed"] <= obj["total"] == len(obj["entries"]):
        _fail(f"{path}.completed", "inconsistent with total and entries")
    for index, entry in enumerate(obj["entries"]):
        _keys(entry, f"{path}.entries[{index}]",
              {"entry_id", "phrase_id", "group", "prefix", "text", "replaces"})


def assert_workspace(obj: Any, snapshot: bool = False) -> None:
    """workspace.json v2, or with snapshot=True the GET state payload."""
    extra = {"processes", "groups", "busy", "checker_status", "tags", "limits"} if snapshot else set()
    _keys(obj, "state", {"version", "revision", "phrases", "references", "controls", "checker",
                         "jobs", "candidates"} | extra, frozenset({"omnivoice_settings"}))
    if obj["version"] != 2:
        _fail("state.version", "expected 2")
    _type(obj["revision"], int, "state.revision")
    for index, phrase in enumerate(obj["phrases"]):
        _keys(phrase, f"state.phrases[{index}]", {"id", "group", "text", "archived"})
    for index, ref in enumerate(obj["references"]):
        _keys(ref, f"state.references[{index}]",
              {"id", "name", "transcript", "seconds", "sample_rate", "created_at", "archived"}
              | ({"audio_url"} if snapshot else set()))
        if len(ref["transcript"]) > 300:
            _fail(f"state.references[{index}].transcript", "longer than 300 characters")
    _controls(obj["controls"], "state.controls", CONTROL_KEYS)
    _keys(obj["checker"], "state.checker", {"device"})
    _enum(obj["checker"]["device"], ("cpu", "cuda"), "state.checker.device")
    ids = {c["id"] for c in obj["candidates"]}
    for index, job in enumerate(obj["jobs"]):
        _job(job, f"state.jobs[{index}]")
    if sum(job["status"] == "running" for job in obj["jobs"]) > 1:
        _fail("state.jobs", "more than one running job")
    for index, candidate in enumerate(obj["candidates"]):
        _candidate(candidate, f"state.candidates[{index}]", snapshot)
        for key in ("replaces", "replacement_id"):
            if candidate[key] is not None and candidate[key] not in ids:
                _fail(f"state.candidates[{index}].{key}", "points at no take")
    if snapshot:
        _type(obj["processes"], dict, "state.processes")
        for key, proc in obj["processes"].items():
            _id(key, f"state.processes.{key}")
            _keys(proc, f"state.processes.{key}", {"kind", "pid", "started_at", "heartbeat"})
            _enum(proc["kind"], ("studio", "cli"), f"state.processes.{key}.kind")
        live = set(obj["processes"])
        for index, job in enumerate(obj["jobs"]):
            if job["owner"] is not None and job["owner"] not in live:
                _fail(f"state.jobs[{index}].owner", "not a live process")
        for index, cand in enumerate(obj["candidates"]):
            if cand["check_owner"] is not None and cand["check_owner"] not in live:
                _fail(f"state.candidates[{index}].check_owner", "not a live process")
        _keys(obj["checker_status"], "state.checker_status", {"state", "device", "queued", "message"})
        _enum(obj["checker_status"]["state"], ("idle", "loading", "checking", "unavailable"),
              "state.checker_status.state")
        _keys(obj["limits"], "state.limits",
              {"max_lines_per_job", "max_takes_per_job", "max_queued_jobs", "frame_seconds",
               "max_text_chars"})
        for key, value in obj["limits"].items():
            _type(value, NUMBER, f"state.limits.{key}")
        _type(obj["tags"], dict, "state.tags")
        _keys(obj["tags"], "state.tags", {"style", "sound"})

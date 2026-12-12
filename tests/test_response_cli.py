"""`voice-io responses`: argument handling and output against a fake response core.

The fake implements the methods of ``contract-core.md`` over the contract state
fixture. One round trip runs against the real core (fake generator and checker) once
the core has ``wait``. Nothing here calls the Space or loads a speech model.
"""

from copy import deepcopy
from dataclasses import asdict
from functools import partial
import json
from pathlib import Path
import re
import shlex
import shutil
import sys
from uuid import uuid4

import numpy as np
import pytest

from ha_voice import cli, response_cli
from ha_voice.audio import Audio, encode_wav
from ha_voice.drama_generation import DramaSettings
from ha_voice.response_studio import ResponseStudio
from ha_voice.take_check import CheckerUnavailable
from ha_voice.voice_generation import GeneratedBatch

from response_contract import assert_workspace

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "commands.toml"
FIXTURES = Path(__file__).parent / "fixtures" / "response_pipeline"
GUIDE = ROOT / "documentation" / "response-agents.md"
STATE = json.loads((FIXTURES / "state.json").read_text(encoding="utf-8"))
CHECKS = json.loads((FIXTURES / "checks.json").read_text(encoding="utf-8"))

PROCESS = "0000000000000000000000000000000e"
CALM, BRIGHT, OLD_REF = (f"{n:032x}" for n in (1, 2, 3))
GOOD_MORNING, WARM_LIGHTS, ARCHIVED_LINE = (f"{n:032x}" for n in (4, 8, 12))
DONE_JOB, RUNNING_JOB, FAILED_JOB, INTERRUPTED_JOB = (f"{n:032x}" for n in (0x17, 0x26, 0x33, 0x3d))
KEPT_TAKE, PENDING_TAKE, QUEUED_TAKE, OMNIVOICE_TAKE = (f"{n:032x}" for n in (0x19, 0x1a, 0x1e, 0x42))
DEFAULTS = {"reference_ids": [], **asdict(DramaSettings()), "takes": 1}


# --------------------------------------------------------------------------- fakes


class FakeCore:
    """`contract-core.md` methods over one shared in-memory state (one per workspace)."""

    def __init__(self, shared, *, checker_factory, create):
        self.shared = shared
        self.state = shared["state"]
        self.calls = shared["calls"]
        self.checker_factory = checker_factory
        self.create = create

    def _call(self, name, *args):
        self.calls.append((name, *deepcopy(args)))

    def _bump(self):
        self.state["revision"] += 1

    def _item(self, collection, item_id):
        for item in self.state[collection]:
            if item["id"] == item_id:
                return item
        raise ValueError("Item not found")

    def snapshot(self, since_revision=None):
        if since_revision is not None and since_revision == self.state["revision"]:
            return None
        return deepcopy(self.state)

    def save_phrase(self, payload):
        self._call("save_phrase", payload)
        if payload["group"] not in {g["name"] for g in self.state["groups"]}:
            raise ValueError("Choose a configured response group")
        if payload.get("id"):
            phrase = self._item("phrases", payload["id"])
            phrase["text"] = payload["text"].strip()
        else:
            phrase = {"id": uuid4().hex, "group": payload["group"], "text": payload["text"].strip(),
                      "archived": False}
            self.state["phrases"].append(phrase)
        self._bump()
        return {"phrase": deepcopy(phrase), "unknown_tags": []}

    def archive_phrase(self, item_id, archived):
        self._call("archive_phrase", item_id, archived)
        self._item("phrases", item_id)["archived"] = archived
        self._bump()

    def add_reference(self, audio, name, transcript):
        self._call("add_reference", audio, name, transcript)
        reference = {"id": uuid4().hex, "name": name, "transcript": transcript, "seconds": 1.0,
                     "sample_rate": 24000, "created_at": "2026-12-04T10:00:00+00:00", "archived": False}
        self.state["references"].append(reference)
        self._bump()
        return deepcopy(reference)

    def update_reference(self, payload):
        self._call("update_reference", payload)
        self._item("references", payload["id"]).update({k: v for k, v in payload.items() if k != "id"})
        self._bump()

    def _job_controls(self, controls):
        return {"references": [{"id": i, "transcript": self._item("references", i)["transcript"]}
                               for i in controls["reference_ids"]],
                **{k: controls[k] for k in ("caption", "temperature", "top_p", "top_k", "max_frames", "seed")}}

    def generate(self, payload):
        self._call("generate", payload)
        for job in self.state["jobs"]:
            if job["request_id"] == payload["request_id"]:
                return deepcopy(job)
        if "retry_job_id" in payload:
            old = self._item("jobs", payload["retry_job_id"])
            entries, controls = old["entries"][old["completed"]:], old["controls"]
        elif "replace_failed" in payload:
            old = self._item("jobs", payload["replace_failed"])
            failed = [c for c in self.state["candidates"] if c["job_id"] == old["id"]
                      and c["check"] and c["check"]["status"] == "fail"]
            entries = [{"phrase_id": c["phrase_id"], "group": c["group"], "text": c["text"], "replaces": c["id"]}
                       for c in failed]
            controls = self._job_controls(payload["controls"]) if "controls" in payload else {**old["controls"], "seed": -1}
        elif "like_candidate_id" in payload:
            source = self._item("candidates", payload["like_candidate_id"])
            entries = [{"phrase_id": source["phrase_id"], "group": source["group"], "text": source["text"],
                        "replaces": None}] * payload["takes"]
            controls = self._job_controls(payload["controls"]) if "controls" in payload else {**source["settings"], "seed": -1}
        elif "candidate_ids" in payload:
            sources = [self._item("candidates", i) for i in payload["candidate_ids"]]
            entries = [{"phrase_id": c["phrase_id"], "group": c["group"], "text": c["text"], "replaces": c["id"]}
                       for c in sources]
            controls = self._job_controls(payload["controls"])
        else:
            if "texts" in payload:
                phrases = [_unwrap_phrase(self.save_phrase({"group": payload["group"], "text": t}))
                           for t in payload["texts"]]
            else:
                phrases = [self._item("phrases", i) for i in payload["phrase_ids"]]
            entries = [{"phrase_id": p["id"], "group": p["group"], "text": p["text"], "replaces": None}
                       for p in phrases for _ in range(payload["controls"]["takes"])]
            controls = self._job_controls(payload["controls"])
        job = {"id": uuid4().hex, "request_id": payload["request_id"], "backend": "drama", "origin": "cli",
               "controls": controls,
               "entries": [{"entry_id": uuid4().hex, "prefix": e["group"], **e} for e in entries],
               "status": "queued", "completed": 0, "total": len(entries),
               "created_at": "2026-12-04T10:00:00+00:00", "started_at": None, "finished_at": None,
               "error": "", "cancel_requested": False, "retried_by": None, "owner": PROCESS}
        self.state["jobs"].append(job)
        self._bump()
        return deepcopy(job)

    def wait(self, job_id, timeout=None, checks=True):
        self._call("wait", job_id, timeout, checks)
        effects = self.shared["wait_effects"]
        if effects:
            effect = effects.pop(0)
            if isinstance(effect, BaseException):
                raise effect
            effect(self, job_id)
        job = self._item("jobs", job_id)
        if job["status"] in ("queued", "running"):
            checker = self.checker_factory("cpu") if checks else None
            template = next(c for c in STATE["candidates"] if c["id"] == KEPT_TAKE)
            for entry in job["entries"][job["completed"]:]:
                if job["cancel_requested"]:
                    break
                take_id = uuid4().hex
                take = {**deepcopy(template), "id": take_id, "job_id": job_id, "status": "pending",
                        "audio_url": f"/api/responses/audio/{take_id}",
                        "rating": None, "note": "", "phrase_id": entry["phrase_id"], "group": entry["group"],
                        "prefix": entry["prefix"], "text": entry["text"], "settings": deepcopy(job["controls"]),
                        "replaces": entry["replaces"], "check_state": "queued", "check": None,
                        "check_token": uuid4().hex}
                if checker is not None:
                    checker.check(Path("take.raw.wav"), entry["text"], "eos")
                    take.update(check_state="done", check=deepcopy(CHECKS["pass"]), check_token=None)
                self.state["candidates"].append(take)
                job["completed"] += 1
                if job["cancel_requested"]:
                    break
            done = job["completed"] == job["total"]
            job.update(status="completed" if done else "cancelled", owner=None,
                       finished_at="2026-12-04T10:01:00+00:00")
            self._bump()
        return deepcopy(job)

    def cancel(self, job_id):
        self._call("cancel", job_id)
        self._item("jobs", job_id)["cancel_requested"] = True
        self._bump()

    def review(self, payload):
        self._call("review", payload)
        for item_id in payload["candidate_ids"]:
            self._item("candidates", item_id).update(
                status=payload["status"], rejected_by="user" if payload["status"] == "rejected" else None)
        self._bump()

    def rate(self, payload):
        self._call("rate", payload)
        take = self._item("candidates", payload["candidate_id"])
        if "rating" in payload:
            take["rating"] = payload["rating"]
        if "note" in payload:
            take["note"] = payload["note"]
        self._bump()

    def recheck(self, payload):
        self._call("recheck", payload)
        for item_id in payload["candidate_ids"]:
            self._item("candidates", item_id).update(check_state="queued", check_token=uuid4().hex)
        self._bump()

    def run_checks(self, candidate_ids=None):
        self._call("run_checks", candidate_ids)
        checker = self.checker_factory("cpu")
        count = 0
        for take in self.state["candidates"]:
            if take["check_state"] == "queued" and (candidate_ids is None or take["id"] in candidate_ids):
                checker.check(Path("take.raw.wav"), take["text"], take["generation"]["finish_reason"])
                take.update(check_state="done", check=deepcopy(CHECKS["pass"]), check_token=None)
                take["check"]["finish_reason"] = take["generation"]["finish_reason"]
                count += 1
        self._bump()
        return count

    def close(self):
        self._call("close")


def _unwrap_phrase(value):
    return value["phrase"]


class FakeChecker:
    def __init__(self, device):
        self.device = device

    def check(self, path, text, finish_reason=None):
        return None


@pytest.fixture
def env(tmp_path, monkeypatch):
    workspace = tmp_path / "response-studio"
    workspace.mkdir()
    (workspace / "workspace.json").write_text("{}", encoding="utf-8")
    shared = {"state": deepcopy(STATE), "calls": [], "wait_effects": [], "opened": [], "loaded": []}

    def open_core(config, directory, assets_dir, *, create, checker_factory):
        shared["opened"].append({"directory": directory, "create": create, "config": config})
        return FakeCore(shared, checker_factory=checker_factory, create=create)

    def load_checker(device, pitch_limit_hz=None):
        shared["loaded"].append(device)
        shared["pitch_limit_hz"] = pitch_limit_hz
        if shared.get("checker_error"):
            raise shared["checker_error"]
        return FakeChecker(device)

    monkeypatch.setattr(response_cli, "open_core", open_core)
    monkeypatch.setattr(response_cli, "load_checker", load_checker)
    monkeypatch.setattr(response_cli, "WAIT_POLL_SECONDS", 0.01)
    shared["workspace"] = workspace
    return shared


def voice_io(capsys, *argv):
    """Run `voice-io --config commands.toml ARGV`; returns (exit code, stdout, stderr)."""
    with pytest.raises(SystemExit) as stopped:
        cli.main(["--config", str(CONFIG), *map(str, argv)])
    out, err = capsys.readouterr()
    return stopped.value.code, out, err


def responses(env, capsys, *argv, json_output=True):
    args = ["responses", *argv, "--response-workspace", env["workspace"]]
    code, out, err = voice_io(capsys, *args, *(["--json"] if json_output else []))
    return code, (json.loads(out) if json_output else out), err


def calls(env, name):
    return [call[1:] for call in env["calls"] if call[0] == name]


# ------------------------------------------------------------------- workspace


def test_response_workspace_is_required(env, capsys):
    code, out, _ = voice_io(capsys, "responses", "status", "--json")
    assert code == 2
    assert json.loads(out) == {"workspace": None, "error": json.loads(out)["error"]}
    assert "--response-workspace" in json.loads(out)["error"]
    assert env["opened"] == []


def test_missing_workspace_is_refused_unless_created(env, capsys, tmp_path):
    missing = tmp_path / "typo"
    code, out, _ = voice_io(capsys, "responses", "status", "--response-workspace", missing, "--json")
    assert code == 2
    document = json.loads(out)
    assert document["workspace"] == str(missing.resolve())
    assert "--create-workspace" in document["error"]
    assert env["opened"] == []

    code, out, _ = voice_io(capsys, "responses", "status", "--response-workspace", missing,
                            "--create-workspace", "--json")
    assert code == 0
    assert env["opened"][-1]["create"] is True
    assert env["opened"][-1]["directory"] == missing.resolve()


def test_existing_workspace_is_opened_without_create(env, capsys):
    code, document, _ = responses(env, capsys, "status")
    assert code == 0
    assert env["opened"][-1]["create"] is False
    assert document["workspace"] == str(env["workspace"].resolve())
    assert calls(env, "close") == [()]


def test_common_options_work_before_the_command(env, capsys):
    code, out, _ = voice_io(capsys, "responses", "--json", "--response-workspace", env["workspace"], "status")
    assert code == 0
    assert json.loads(out)["workspace"] == str(env["workspace"])


def test_bad_config_is_a_usage_error(env, capsys, tmp_path):
    code, out, _ = voice_io(capsys, "responses", "status", "--config", tmp_path / "none.toml",
                            "--response-workspace", env["workspace"], "--json")
    assert code == 2
    assert "Configuration error" in json.loads(out)["error"]


# ---------------------------------------------------------------- usage errors


@pytest.mark.parametrize("argv", [
    ["status", "--bogus"],
    ["--bogus", "status"],
    ["review", "--status", "maybe", "--take", PENDING_TAKE],
    ["rate", "--take", "not-an-id", "--rating", "3"],
    ["rate", "--take", PENDING_TAKE, "--rating", "6"],
    ["lines", "add", "--group", "welcome"],
    ["nonsense"],
])
def test_argument_errors_are_json_with_exit_2(env, capsys, argv):
    code, out, _ = voice_io(capsys, "responses", *argv, "--response-workspace", env["workspace"], "--json")
    assert code == 2
    document = json.loads(out)
    assert set(document) == {"workspace", "error"}
    assert document["workspace"] == str(env["workspace"].resolve())
    assert env["opened"] == []


def test_argument_errors_without_json_use_argparse(env, capsys):
    code, out, err = voice_io(capsys, "responses", "status", "--bogus", "--response-workspace", env["workspace"])
    assert code == 2
    assert out == ""
    assert "unrecognized arguments: --bogus" in err


def test_validation_errors_from_the_core_exit_2(env, capsys):
    code, document, _ = responses(env, capsys, "lines", "add", "--group", "nowhere", "--text", "はい。")
    assert code == 2
    assert document["error"] == "Choose a configured response group"


def test_unknown_ids_exit_2(env, capsys):
    missing = "f" * 32
    for argv in (["status", "--job", missing], ["lines", "edit", missing, "--text", "x"],
                 ["references", "archive", missing], ["cancel", missing],
                 ["rate", "--take", missing, "--rating", "2"]):
        code, document, _ = responses(env, capsys, *argv)
        assert code == 2, argv
        assert missing in document["error"]


# ----------------------------------------------------------------------- status


def test_status_lists_the_workspace_for_agents(env, capsys):
    code, document, err = responses(env, capsys, "status")
    assert code == 0
    assert err == ""
    assert set(document) == {"workspace", "changed", "revision", "groups", "phrases", "references",
                             "controls", "checker", "jobs", "takes"}
    assert document["revision"] == STATE["revision"]
    assert ARCHIVED_LINE not in {p["id"] for p in document["phrases"]}
    assert OLD_REF not in {r["id"] for r in document["references"]}
    assert len(document["takes"]) == len(STATE["candidates"])
    for take, candidate in zip(document["takes"], STATE["candidates"]):
        assert take.pop("audio_path") == str(env["workspace"] / "candidates" / f"{candidate['id']}.wav")
        assert take == candidate
    kept = next(t for t in STATE["candidates"] if t["id"] == KEPT_TAKE)
    assert (kept["rating"], kept["note"]) == (5, "Warm; best so far.")


def test_status_filters(env, capsys):
    _, document, _ = responses(env, capsys, "status", "--include-archived")
    assert ARCHIVED_LINE in {p["id"] for p in document["phrases"]}
    assert OLD_REF in {r["id"] for r in document["references"]}

    _, document, _ = responses(env, capsys, "status", "--group", "lights_on")
    assert {p["group"] for p in document["phrases"]} == {"lights_on"}
    assert {t["group"] for t in document["takes"]} == {"lights_on"}

    _, document, _ = responses(env, capsys, "status", "--job", FAILED_JOB)
    assert [j["id"] for j in document["jobs"]] == [FAILED_JOB]
    assert {t["job_id"] for t in document["takes"]} == {FAILED_JOB}

    _, document, _ = responses(env, capsys, "status", "--take", KEPT_TAKE, PENDING_TAKE)
    assert [t["id"] for t in document["takes"]] == [KEPT_TAKE, PENDING_TAKE]

    code, document, _ = responses(env, capsys, "status", "--group", "nowhere")
    assert code == 2


def test_status_since_revision(env, capsys):
    code, document, _ = responses(env, capsys, "status", "--since", str(STATE["revision"]))
    assert code == 0
    assert document == {"workspace": str(env["workspace"]), "changed": False, "revision": STATE["revision"]}
    _, document, _ = responses(env, capsys, "status", "--since", str(STATE["revision"] - 1))
    assert document["changed"] is True
    assert document["takes"]


def test_status_text_is_readable(env, capsys):
    code, out, _ = responses(env, capsys, "status", "--job", DONE_JOB, json_output=False)
    assert code == 0
    assert not out.lstrip().startswith("{")
    assert f"job {DONE_JOB}  completed 8/8" in out
    assert f"take {KEPT_TAKE}" in out
    assert "note: Warm; best so far." in out
    assert "missing_end (fail)" in out


# ------------------------------------------------------------------- lines


def test_lines_add_reuses_exact_duplicates_and_reports_unknown_tags(env, capsys, tmp_path):
    text_file = tmp_path / "lines.txt"
    text_file.write_text("﻿電気をつけますね。\n\n[謎のタグ]新しい行です。\n新しい行です。\n", encoding="utf-8")
    code, document, err = responses(env, capsys, "lines", "add", "--group", "lights_on", "--text-file", text_file)
    assert code == 0
    texts = [p["text"] for p in document["phrases"]]
    assert texts == ["電気をつけますね。", "[謎のタグ]新しい行です。", "新しい行です。"]
    assert document["phrases"][0]["id"] == WARM_LIGHTS
    assert [c[0]["text"] for c in calls(env, "save_phrase")] == texts[1:]
    tagged = document["phrases"][1]["id"]
    assert document["unknown_tags"] == {tagged: ["謎のタグ"]}
    assert "[謎のタグ]" in err

    code, document, _ = responses(env, capsys, "lines", "add", "--group", "lights_on",
                                  "--text", "はい。", "--text", "はい。")
    assert code == 0
    assert len(document["phrases"]) == 1
    assert len(calls(env, "save_phrase")) == 3


def test_lines_edit_and_archive(env, capsys):
    code, document, _ = responses(env, capsys, "lines", "edit", WARM_LIGHTS, "--text", "[優しく]つけますね。")
    assert code == 0
    assert calls(env, "save_phrase")[-1] == ({"id": WARM_LIGHTS, "group": "lights_on", "text": "[優しく]つけますね。"},)
    assert document["phrase"]["text"] == "[優しく]つけますね。"
    assert document["unknown_tags"] == []

    code, document, _ = responses(env, capsys, "lines", "archive", WARM_LIGHTS)
    assert (code, document["phrase"]["archived"]) == (0, True)
    assert calls(env, "archive_phrase")[-1] == (WARM_LIGHTS, True)
    code, document, _ = responses(env, capsys, "lines", "archive", WARM_LIGHTS, "--restore")
    assert (code, document["phrase"]["archived"]) == (0, False)


# -------------------------------------------------------------- references


def test_references_add_edit_archive(env, capsys, tmp_path):
    audio = tmp_path / "calm-voice.wav"
    audio.write_bytes(b"RIFF-not-really")
    code, document, _ = responses(env, capsys, "references", "add", audio, "--transcript", "テストです。")
    assert code == 0
    assert calls(env, "add_reference") == [(b"RIFF-not-really", "calm-voice", "テストです。")]
    reference = document["reference"]
    assert reference["audio_path"] == str(env["workspace"] / "references" / f"{reference['id']}.wav")

    code, document, _ = responses(env, capsys, "references", "add", audio, "--transcript", "", "--name", "Quiet")
    assert calls(env, "add_reference")[-1] == (b"RIFF-not-really", "Quiet", "")

    code, document, _ = responses(env, capsys, "references", "edit", CALM, "--transcript", "新しい文。")
    assert code == 0
    assert calls(env, "update_reference")[-1] == ({"id": CALM, "transcript": "新しい文。"},)
    assert document["reference"]["transcript"] == "新しい文。"

    code, document, _ = responses(env, capsys, "references", "edit", CALM)
    assert code == 2

    code, document, _ = responses(env, capsys, "references", "archive", CALM)
    assert calls(env, "update_reference")[-1] == ({"id": CALM, "archived": True},)
    code, document, _ = responses(env, capsys, "references", "archive", CALM, "--restore")
    assert calls(env, "update_reference")[-1] == ({"id": CALM, "archived": False},)
    assert document["reference"]["archived"] is False

    code, document, _ = responses(env, capsys, "references", "add", tmp_path / "none.wav", "--transcript", "x")
    assert code == 2


# ---------------------------------------------------------------- generate


def test_generate_uses_built_in_controls_not_the_studio_form(env, capsys):
    assert STATE["controls"] != DEFAULTS  # the form has a caption, a reference and 2 takes
    code, document, err = responses(env, capsys, "generate", "--group", "lights_on", "--text", "電気をつけますね。")
    assert code == 0
    (body,), = calls(env, "generate")
    assert body["controls"] == DEFAULTS
    assert body["save_controls"] is False
    assert (body["texts"], body["group"]) == (["電気をつけますね。"], "lights_on")
    assert re.fullmatch(r"[a-f0-9]{32}", body["request_id"])
    assert set(document) == {"workspace", "job", "takes"}
    assert document["job"]["status"] == "completed"
    assert document["job"]["controls"] == {"references": [], **asdict(DramaSettings())}
    assert len(document["takes"]) == 1
    assert document["takes"][0]["check_state"] == "done"
    assert document["takes"][0]["audio_path"].endswith(f"{document['takes'][0]['id']}.wav")
    assert calls(env, "wait")[0][2] is True
    assert env["loaded"] == ["cpu"]
    assert "Loading the take checker" in err


def test_generate_passes_every_control_flag(env, capsys):
    code, document, _ = responses(
        env, capsys, "generate", "--phrase", GOOD_MORNING, WARM_LIGHTS, "--reference", BRIGHT, CALM,
        "--caption", "明るい声", "--temperature", "0.7", "--top-p", "0.8", "--top-k", "20",
        "--max-frames", "300", "--seed", "42", "--takes", "3", "--confirm-upload", "--device", "cuda",
    )
    assert code == 0
    (body,), = calls(env, "generate")
    assert body["phrase_ids"] == [GOOD_MORNING, WARM_LIGHTS]
    assert body["controls"] == {"reference_ids": [BRIGHT, CALM], "caption": "明るい声", "temperature": 0.7,
                                "top_p": 0.8, "top_k": 20, "max_frames": 300, "seed": 42, "takes": 3}
    assert body["consent_to_upload"] is True
    assert env["loaded"] == ["cuda"]
    assert [r["id"] for r in document["job"]["controls"]["references"]] == [BRIGHT, CALM]
    assert len(document["takes"]) == 6


def test_references_need_confirm_upload_before_any_core_call(env, capsys):
    code, document, _ = responses(env, capsys, "generate", "--phrase", GOOD_MORNING, "--reference", CALM)
    assert code == 2
    assert "--confirm-upload" in document["error"]
    assert calls(env, "generate") == []
    assert env["loaded"] == []
    # --like and --replace-failed reuse a source that uploads references
    for argv in (["--like", KEPT_TAKE], ["--replace-failed", DONE_JOB], ["--retry", INTERRUPTED_JOB]):
        code, document, _ = responses(env, capsys, "generate", *argv)
        assert code == 2, argv
        assert "--confirm-upload" in document["error"]
    assert calls(env, "generate") == []


def test_checker_unavailable_exits_1_before_generating(env, capsys):
    env["checker_error"] = CheckerUnavailable("faster-whisper is not installed.")
    code, document, _ = responses(env, capsys, "generate", "--group", "welcome", "--text", "おかえりなさい。")
    assert code == 1
    assert "voice-io[check]" in document["error"]
    assert "--no-check" in document["error"]
    assert calls(env, "generate") == []

    env["checker_error"] = OSError("model download failed")
    code, document, _ = responses(env, capsys, "generate", "--group", "welcome", "--text", "おかえりなさい。")
    assert code == 1
    assert "model download failed" in document["error"]
    assert calls(env, "generate") == []


def test_no_check_generates_without_loading_the_checker(env, capsys):
    env["checker_error"] = CheckerUnavailable("missing")
    code, document, _ = responses(env, capsys, "generate", "--group", "welcome", "--text", "おかえりなさい。",
                                  "--no-check")
    assert code == 0
    assert env["loaded"] == []
    assert calls(env, "wait")[0][2] is False
    assert document["takes"][0]["check_state"] == "queued"


def test_request_id_reuse_returns_the_same_job(env, capsys):
    request = "ab" * 16
    argv = ("generate", "--group", "welcome", "--text", "おかえりなさい。", "--request-id", request)
    _, first, _ = responses(env, capsys, *argv)
    _, second, _ = responses(env, capsys, *argv)
    assert first["job"]["id"] == second["job"]["id"]
    assert first["job"]["request_id"] == request
    assert len([j for j in env["state"]["jobs"] if j["request_id"] == request]) == 1
    assert [t["id"] for t in first["takes"]] == [t["id"] for t in second["takes"]]

    code, document, _ = responses(env, capsys, *argv[:-1], "XYZ")
    assert code == 2


def test_like_reuses_source_controls_unless_flags_override(env, capsys):
    code, _, _ = responses(env, capsys, "generate", "--like", KEPT_TAKE, "--takes", "2", "--confirm-upload")
    assert code == 0
    body = calls(env, "generate")[-1][0]
    assert body["like_candidate_id"] == KEPT_TAKE and body["takes"] == 2
    assert "controls" not in body

    code, _, _ = responses(env, capsys, "generate", "--like", KEPT_TAKE, "--caption", "低い声", "--confirm-upload")
    body = calls(env, "generate")[-1][0]
    source = next(c for c in STATE["candidates"] if c["id"] == KEPT_TAKE)["settings"]
    assert body["controls"] == {"reference_ids": [r["id"] for r in source["references"]], "caption": "低い声",
                                "temperature": source["temperature"], "top_p": source["top_p"],
                                "top_k": source["top_k"], "max_frames": source["max_frames"], "seed": -1,
                                "takes": 1}

    code, document, _ = responses(env, capsys, "generate", "--like", KEPT_TAKE, "--seed", "3")
    assert code == 2
    assert "random seeds" in document["error"]


def test_replace_and_replace_failed_and_retry(env, capsys):
    code, document, _ = responses(env, capsys, "generate", "--replace", PENDING_TAKE, "--temperature", "0.5")
    assert code == 0
    body = calls(env, "generate")[-1][0]
    assert body["candidate_ids"] == [PENDING_TAKE]
    assert body["controls"] == {**DEFAULTS, "temperature": 0.5, "seed": -1}
    assert document["takes"][0]["replaces"] == PENDING_TAKE

    code, document, _ = responses(env, capsys, "generate", "--replace-failed", DONE_JOB, "--confirm-upload")
    assert code == 0
    body = calls(env, "generate")[-1][0]
    assert body["replace_failed"] == DONE_JOB and "controls" not in body
    failed = {c["id"] for c in STATE["candidates"] if c["job_id"] == DONE_JOB and c["check"]
              and c["check"]["status"] == "fail"}
    assert {t["replaces"] for t in document["takes"]} == failed

    code, _, _ = responses(env, capsys, "generate", "--replace-failed", DONE_JOB, "--max-frames", "700",
                           "--confirm-upload")
    body = calls(env, "generate")[-1][0]
    assert body["controls"]["max_frames"] == 700 and body["controls"]["seed"] == -1
    assert body["controls"]["reference_ids"] == [CALM]

    code, _, _ = responses(env, capsys, "generate", "--retry", INTERRUPTED_JOB, "--confirm-upload")
    assert code == 0
    assert calls(env, "generate")[-1][0]["retry_job_id"] == INTERRUPTED_JOB

    for argv in (["--retry", INTERRUPTED_JOB, "--caption", "x"], ["--replace", PENDING_TAKE, "--takes", "2"],
                 ["--replace-failed", DONE_JOB, "--seed", "1"], ["--like", KEPT_TAKE, "--retry", FAILED_JOB],
                 ["--group", "welcome", "--phrase", GOOD_MORNING], ["--text", "はい。"], [],
                 ["--like", OMNIVOICE_TAKE]):
        before = len(calls(env, "generate"))
        code, _, _ = responses(env, capsys, "generate", *argv, "--confirm-upload")
        assert code == 2, argv
        assert len(calls(env, "generate")) == before


def test_group_and_line_captions_reach_the_core(env, capsys):
    code, _, _ = responses(
        env, capsys, "generate", "--phrase", GOOD_MORNING, WARM_LIGHTS, "--caption", "普通の声",
        "--group-caption", "welcome", "明るい声", "--group-caption", "lights_on", "",
        "--line-caption", WARM_LIGHTS, "低い声", "--seed", "100",
    )
    assert code == 0
    body = calls(env, "generate")[-1][0]
    assert body["controls"] == {**DEFAULTS, "caption": "普通の声", "seed": 100}
    assert body["group_captions"] == {"welcome": "明るい声", "lights_on": ""}
    assert body["line_captions"] == {WARM_LIGHTS: "低い声"}
    assert "keep_captions" not in body

    code, _, _ = responses(env, capsys, "generate", "--phrase", GOOD_MORNING)
    body = calls(env, "generate")[-1][0]
    assert not {"group_captions", "line_captions", "keep_captions"} & set(body)


def test_replace_like_and_replace_failed_keep_each_takes_caption(env, capsys):
    for argv in (["--replace", PENDING_TAKE], ["--replace", PENDING_TAKE, "--temperature", "0.5"],
                 ["--like", KEPT_TAKE], ["--like", KEPT_TAKE, "--top-k", "10"],
                 ["--replace-failed", DONE_JOB], ["--replace-failed", DONE_JOB, "--group-caption", "welcome", "x"]):
        assert responses(env, capsys, "generate", *argv, "--confirm-upload")[0] == 0, argv
        assert calls(env, "generate")[-1][0]["keep_captions"] is True, argv
    assert calls(env, "generate")[-1][0]["group_captions"] == {"welcome": "x"}
    for argv in (["--replace", PENDING_TAKE], ["--like", KEPT_TAKE], ["--replace-failed", DONE_JOB]):
        assert responses(env, capsys, "generate", *argv, "--caption", "新しい声", "--confirm-upload")[0] == 0
        body = calls(env, "generate")[-1][0]
        assert "keep_captions" not in body and body["controls"]["caption"] == "新しい声", argv


@pytest.mark.parametrize("argv, message", [
    (["--phrase", GOOD_MORNING, "--group-caption", "welcome", "a", "--group-caption", "welcome", "b"], "twice"),
    (["--phrase", GOOD_MORNING, "--line-caption", "welcome", "a"], "hex line id"),
    (["--retry", INTERRUPTED_JOB, "--group-caption", "welcome", "a"], "--retry reuses"),
    (["--retry", INTERRUPTED_JOB, "--line-caption", GOOD_MORNING, "a"], "--retry reuses"),
    (["--phrase", GOOD_MORNING, "--group-caption", "welcome"], "takes two values"),
])
def test_caption_flag_errors_exit_2_without_generating(env, capsys, argv, message):
    code, document, _ = responses(env, capsys, "generate", *argv, "--confirm-upload")
    assert code == 2 and message in document["error"]
    assert calls(env, "generate") == []


def test_generate_reports_waiting_and_progress_on_stderr(env, capsys):
    env["wait_effects"] += [TimeoutError(), TimeoutError()]
    code, document, err = responses(env, capsys, "generate", "--group", "welcome", "--text", "おかえりなさい。")
    assert code == 0
    assert f"job {RUNNING_JOB} (studio) is running" in err
    assert err.count("is running") == 1  # printed once per change
    assert len(calls(env, "wait")) == 3
    assert document["job"]["status"] == "completed"


def test_a_busy_workspace_while_waiting_keeps_the_queued_job(env, capsys):
    from ha_voice.workspace_lock import BUSY_MESSAGE

    env["wait_effects"] += [ValueError(BUSY_MESSAGE), PermissionError("held")]
    code, document, err = responses(env, capsys, "generate", "--group", "welcome", "--text", "おかえりなさい。")
    assert code == 0 and document["job"]["status"] == "completed"
    assert err.count(BUSY_MESSAGE) == 1 and len(calls(env, "wait")) == 3

    env["wait_effects"].append(ValueError("Item not found"))
    code, document, _ = responses(env, capsys, "generate", "--group", "welcome", "--text", "おかえりなさい。")
    assert code == 1  # a failure after the job was queued, not a usage error
    assert document["job"]["id"] and "status --job" in document["error"]


def test_a_busy_workspace_is_a_failure_not_a_usage_error(env, capsys, monkeypatch):
    from ha_voice.workspace_lock import BUSY_MESSAGE

    def busy(self, since=None):
        raise ValueError(BUSY_MESSAGE)

    monkeypatch.setattr(FakeCore, "snapshot", busy)
    code, document, _ = responses(env, capsys, "status")
    assert code == 1 and document["error"] == BUSY_MESSAGE


def test_ctrl_c_requests_cancel_and_exits_1_with_what_was_saved(env, capsys):
    env["wait_effects"].append(KeyboardInterrupt())
    code, document, err = responses(env, capsys, "generate", "--group", "welcome", "--text", "おかえりなさい。",
                                    "--takes", "2")
    assert code == 1
    job_id = document["job"]["id"]
    assert calls(env, "cancel") == [(job_id,)]
    assert calls(env, "wait")[-1][2] is False  # finishes the chunk, does not wait for checks
    assert document["job"]["status"] == "cancelled"
    assert "Ctrl-C" in document["error"] and "Ctrl-C" in err
    assert calls(env, "close") == [()]


def test_a_failed_job_exits_1_with_the_job(env, capsys):
    def fail(core, job_id):
        core._item("jobs", job_id).update(status="failed", error="ZeroGPU quota exceeded", owner=None)

    env["wait_effects"].append(fail)
    code, document, _ = responses(env, capsys, "generate", "--group", "welcome", "--text", "おかえりなさい。")
    assert code == 1
    assert document["job"]["status"] == "failed"
    assert "ZeroGPU quota exceeded" in document["error"]
    assert document["takes"] == []


def test_a_failed_take_is_not_an_error(env, capsys):
    def fail_checks(core, job_id):
        FakeCore.wait(core, job_id)
        for take in core.state["candidates"]:
            if take["job_id"] == job_id:
                take["check"] = deepcopy(CHECKS["missing_end"])

    env["wait_effects"].append(fail_checks)
    code, document, _ = responses(env, capsys, "generate", "--group", "welcome", "--text", "おかえりなさい。")
    assert code == 0
    assert document["takes"][0]["check"]["status"] == "fail"


def test_text_output_for_generate(env, capsys):
    code, out, err = responses(env, capsys, "generate", "--group", "welcome", "--text", "おかえりなさい。",
                               json_output=False)
    assert code == 0
    assert "completed 1/1" in out and "check pass" in out and "おかえりなさい。" in out
    assert "Job " in err


def test_the_speech_model_is_never_imported(env, capsys):
    before = "faster_whisper" in sys.modules
    responses(env, capsys, "generate", "--group", "welcome", "--text", "おかえりなさい。")
    responses(env, capsys, "check")
    assert ("faster_whisper" in sys.modules) == before


# ------------------------------------------------------------- check, review, rate


def test_check_runs_queued_takes_with_the_device(env, capsys):
    code, document, _ = responses(env, capsys, "check", "--device", "cuda")
    assert code == 0
    assert env["loaded"] == ["cuda"]
    assert calls(env, "run_checks") == [(None,)]
    assert document["checked"] == 1
    assert [t["id"] for t in document["takes"]] == [QUEUED_TAKE]
    assert document["takes"][0]["check_state"] == "done"


def test_check_uses_the_configured_pitch_limit(env, capsys, tmp_path):
    responses(env, capsys, "check")
    assert env["pitch_limit_hz"] is None

    config = tmp_path / "commands.toml"
    config.write_text(CONFIG.read_text(encoding="utf-8") + "\n[response_check]\npitch_limit_hz = 460\n",
                      encoding="utf-8")
    code, _, _ = responses(env, capsys, "check", "--config", config)
    assert code == 0
    assert env["pitch_limit_hz"] == 460.0


def test_check_given_takes_rechecks_finished_ones(env, capsys):
    code, document, _ = responses(env, capsys, "check", "--take", KEPT_TAKE, QUEUED_TAKE)
    assert code == 0
    assert calls(env, "recheck") == [({"candidate_ids": [KEPT_TAKE]},)]
    assert calls(env, "run_checks") == [([KEPT_TAKE, QUEUED_TAKE],)]
    assert document["checked"] == 2

    env["checker_error"] = CheckerUnavailable("no model")
    env["loaded"].clear()
    code, document, _ = responses(env, capsys, "check")
    assert code == 1
    assert "voice-io[check]" in document["error"]
    assert len(calls(env, "run_checks")) == 1


def test_review(env, capsys):
    code, document, _ = responses(env, capsys, "review", "--status", "rejected", "--take", PENDING_TAKE, QUEUED_TAKE)
    assert code == 0
    assert calls(env, "review") == [({"candidate_ids": [PENDING_TAKE, QUEUED_TAKE], "status": "rejected"},)]
    assert [(t["status"], t["rejected_by"]) for t in document["takes"]] == [("rejected", "user")] * 2


def test_rate_and_note(env, capsys):
    code, document, _ = responses(env, capsys, "rate", "--take", PENDING_TAKE, "--rating", "4")
    assert code == 0
    assert calls(env, "rate")[-1] == ({"candidate_id": PENDING_TAKE, "rating": 4},)
    assert document["take"]["rating"] == 4

    code, document, _ = responses(env, capsys, "rate", "--take", PENDING_TAKE, "--note", "少し速い")
    assert calls(env, "rate")[-1] == ({"candidate_id": PENDING_TAKE, "note": "少し速い"},)  # rating untouched
    assert (document["take"]["rating"], document["take"]["note"]) == (4, "少し速い")

    code, document, _ = responses(env, capsys, "rate", "--take", PENDING_TAKE, "--clear", "--note", "")
    assert calls(env, "rate")[-1] == ({"candidate_id": PENDING_TAKE, "rating": None, "note": ""},)

    code, _, _ = responses(env, capsys, "rate", "--take", PENDING_TAKE)
    assert code == 2
    code, _, _ = responses(env, capsys, "rate", "--take", PENDING_TAKE, "--rating", "2", "--clear")
    assert code == 2


def test_cancel(env, capsys):
    code, document, _ = responses(env, capsys, "cancel", RUNNING_JOB)
    assert code == 0
    assert calls(env, "cancel") == [(RUNNING_JOB,)]
    assert document["job"]["cancel_requested"] is True


def test_publish_is_not_offered(env, capsys):
    code, document, _ = responses(env, capsys, "publish", "--take", KEPT_TAKE)
    assert code == 2


def test_fake_core_state_stays_valid(env, capsys):
    responses(env, capsys, "generate", "--group", "welcome", "--text", "おかえりなさい。", "--takes", "2")
    responses(env, capsys, "rate", "--take", PENDING_TAKE, "--rating", "2", "--note", "ok")
    responses(env, capsys, "review", "--status", "kept", "--take", PENDING_TAKE)
    assert_workspace(env["state"], snapshot=True)


# ------------------------------------------------------------------ the guide


def _guide_commands():
    commands = []
    for block in re.findall(r"```shell\n(.*?)```", GUIDE.read_text(encoding="utf-8"), re.S):
        for line in block.replace("\\\n", " ").splitlines():
            if line.strip().startswith("voice-io "):
                commands.append(shlex.split(line)[1:])
    return commands


GUIDE_IDS = {"LINE_ID": GOOD_MORNING, "LINE_ID_2": f"{6:032x}", "LINE_ID_3": f"{7:032x}",
             "LINE_ID_4": WARM_LIGHTS, "REFERENCE_ID": CALM, "REFERENCE_ID_2": BRIGHT, "REFERENCE_ID_3": OLD_REF,
             "TAKE_ID": PENDING_TAKE, "TAKE_ID_2": QUEUED_TAKE, "JOB_ID": DONE_JOB,
             "REQUEST_ID": "cd" * 16, "REVISION": str(STATE["revision"] - 1)}


def test_every_command_in_the_guide_runs(env, capsys, tmp_path, monkeypatch):
    commands = [[GUIDE_IDS.get(item, item) for item in argv] for argv in _guide_commands()]
    assert sum(argv[argv.index("responses") + 1] == "generate" for argv in commands if "responses" in argv) >= 3
    for argv in commands:
        cli._parser().parse_args(argv)  # every command parses (exits 2 otherwise)
    monkeypatch.chdir(tmp_path)
    data = tmp_path / "voice-data"
    (data / "response-studio").mkdir(parents=True)
    (data / "response-studio" / "workspace.json").write_text("{}", encoding="utf-8")
    shutil.copy(CONFIG, data / "commands.toml")
    env["workspace"] = data / "response-studio"
    seen = set()
    for argv in commands:
        if "responses" not in argv:
            continue
        for flag in ("--text-file",):
            if flag in argv:
                path = tmp_path / argv[argv.index(flag) + 1]
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("電気をつけますね。\n[優しく]おやすみなさい。\n", encoding="utf-8")
        if argv[argv.index("responses") + 1:argv.index("responses") + 3] == ["references", "add"]:
            path = tmp_path / argv[argv.index("add") + 1]
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"audio")
        with pytest.raises(SystemExit) as stopped:
            cli.main(argv)
        out, err = capsys.readouterr()
        assert stopped.value.code == 0, (argv, out, err)
        if "--json" in argv:
            assert json.loads(out)["workspace"] == str((data / "response-studio").resolve())
        command = argv[argv.index("responses") + 1:argv.index("responses") + 3]
        seen.add(" ".join(command) if command[0] in ("lines", "references") else command[0])
    assert {"references add", "lines add", "generate", "status", "check", "review", "rate", "cancel"} <= seen


# ------------------------------------------------------- the real core round trip


def tone(seconds=1.0, rate=44100):
    samples = .2 * np.sin(np.arange(int(rate * seconds)) * 2 * np.pi * 220 / rate)
    return encode_wav(Audio(samples.astype(np.float32), rate))


class FakeDramaGenerator:
    def __init__(self, root):
        self.root = root
        self.calls = []

    def generate_batch(self, *, texts, references=(), settings=None, consent_to_upload=False, captions=None):
        self.calls.append({"texts": list(texts), "references": list(references), "settings": settings,
                           "captions": None if captions is None else list(captions)})
        self.root.mkdir(parents=True, exist_ok=True)
        paths, items = [], []
        for index, _ in enumerate(texts):
            path = self.root / f"{uuid4().hex}.wav"
            path.write_bytes(tone())
            paths.append(path)
            seed = settings.seed + index if settings and settings.seed >= 0 else 1000 + index
            items.append({"index": index, "seed": seed, "finish_reason": "eos", "frames": 22,
                          "audio_seconds": 1.0})
        return GeneratedBatch(tuple(paths), {"schema_version": 1, "status": "done", "count": len(texts),
                                             "items": items})


class PassingChecker:
    def __init__(self):
        self.checked = []

    def check(self, path, text, finish_reason=None):
        from ha_voice.take_check import CheckResult

        self.checked.append((Path(path).name, text))
        return CheckResult.from_dict({**CHECKS["pass"], "finish_reason": finish_reason})


@pytest.mark.skipif(not hasattr(ResponseStudio, "wait"),
                    reason="needs the response core of contract-core.md (ResponseStudio.wait)")
def test_round_trip_with_the_real_core(tmp_path, monkeypatch, capsys):
    generator, checker = FakeDramaGenerator(tmp_path / "space"), PassingChecker()
    monkeypatch.setattr(response_cli, "open_core",
                        partial(response_cli.open_core, generator_factory=lambda: generator))
    monkeypatch.setattr(response_cli, "load_checker", lambda device, pitch_limit_hz=None: checker)
    monkeypatch.setattr(response_cli, "WAIT_POLL_SECONDS", 0.05)
    workspace = tmp_path / "response-studio"

    def run(*argv):
        code, out, err = voice_io(capsys, "responses", *argv, "--response-workspace", workspace, "--json")
        return code, json.loads(out), err

    code, document, _ = run("status")
    assert code == 2 and not workspace.exists()
    code, document, _ = run("lines", "add", "--group", "lights_on", "--text", "電気をつけますね。",
                            "--create-workspace")
    assert code == 0
    line = document["phrases"][0]["id"]

    code, document, _ = run("generate", "--phrase", line, "--takes", "2", "--seed", "7")
    assert code == 0, document
    job = document["job"]
    assert job["status"] == "completed" and job["origin"] == "cli"
    assert job["controls"] == {"references": [], **asdict(DramaSettings()), "seed": 7}
    assert [t["check_state"] for t in document["takes"]] == ["done", "done"]
    assert {t["generation"]["seed"] for t in document["takes"]} == {7, 8}
    assert all(Path(t["audio_path"]).is_file() for t in document["takes"])
    assert len(checker.checked) == 2

    take = document["takes"][0]["id"]
    assert run("rate", "--take", take, "--rating", "4", "--note", "good")[0] == 0
    assert run("review", "--status", "kept", "--take", take)[0] == 0
    code, document, _ = run("status", "--job", job["id"])
    assert code == 0
    mine = next(t for t in document["takes"] if t["id"] == take)
    assert (mine["status"], mine["rating"], mine["note"]) == ("kept", 4, "good")
    assert len(generator.calls) == 1

    studio = ResponseStudio(cli._load_app_config(CONFIG), workspace, tmp_path / "assets",
                            generator_factory=lambda: generator, checker_factory=lambda device: checker)
    try:
        assert_workspace(studio.snapshot(), snapshot=True)
    finally:
        studio.close()


def test_round_trip_with_captions_per_group(tmp_path, monkeypatch, capsys):
    """Lines from four groups, each group with its own caption, in one Space call."""
    generator, checker = FakeDramaGenerator(tmp_path / "space"), PassingChecker()
    monkeypatch.setattr(response_cli, "open_core",
                        partial(response_cli.open_core, generator_factory=lambda: generator))
    monkeypatch.setattr(response_cli, "load_checker", lambda device, pitch_limit_hz=None: checker)
    monkeypatch.setattr(response_cli, "WAIT_POLL_SECONDS", 0.05)
    workspace = tmp_path / "response-studio"

    def run(*argv, json_output=True):
        code, out, err = voice_io(capsys, "responses", *argv, "--response-workspace", workspace,
                                  *(["--json"] if json_output else []))
        return code, json.loads(out) if json_output else out, err

    lines = {}
    for group, text in (("lights_on", "はい、電気つけますね。"), ("good_night", "[優しく]おやすみなさい。"),
                        ("welcome", "おかえりなさい。"), ("bye", "いってらっしゃい。")):
        code, document, _ = run("lines", "add", "--group", group, "--text", text, "--create-workspace")
        assert code == 0
        lines[group] = document["phrases"][0]["id"]
    captions = {"lights_on": "落ち着いた声", "good_night": "ささやくような声", "welcome": "明るい声", "bye": "軽やかな声"}
    flags = [item for group, caption in captions.items() for item in ("--group-caption", group, caption)]
    code, document, _ = run("generate", "--phrase", *lines.values(), *flags, "--seed", "100", "--takes", "1")
    assert code == 0, document
    job, takes = document["job"], document["takes"]
    assert job["controls"]["captions"] == list(captions.values()) and job["controls"]["caption"] == ""
    assert [t["settings"]["caption"] for t in takes] == list(captions.values())
    assert [t["generation"]["seed"] for t in takes] == [100, 101, 102, 103]
    assert len(generator.calls) == 1 and generator.calls[0]["captions"] == list(captions.values())

    code, document, _ = run("status", "--job", job["id"])
    assert [t["settings"]["caption"] for t in document["takes"]] == list(captions.values())
    code, text, _ = run("status", "--job", job["id"], json_output=False)
    assert "per line, 4 distinct" in text and "caption: ささやくような声" in text

    # --replace with another control keeps each take's caption; --line-caption overrides one.
    code, document, _ = run("generate", "--replace", takes[0]["id"], takes[1]["id"], "--temperature", "0.5",
                            "--line-caption", lines["good_night"], "優しい声")
    assert code == 0, document
    assert [t["settings"]["caption"] for t in document["takes"]] == ["落ち着いた声", "優しい声"]
    assert {t["settings"]["temperature"] for t in document["takes"]} == {0.5}
    code, document, _ = run("generate", "--like", takes[2]["id"], "--takes", "2")
    assert [t["settings"]["caption"] for t in document["takes"]] == ["明るい声", "明るい声"]
    assert generator.calls[-1]["captions"] is None and generator.calls[-1]["settings"].caption == "明るい声"
    code, document, _ = run("generate", "--like", takes[3]["id"], "--caption", "")
    assert document["takes"][0]["settings"]["caption"] == ""

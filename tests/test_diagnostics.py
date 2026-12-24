from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime
import json

import numpy as np
import pytest

from ha_voice.audio import load_wav
from ha_voice.diagnostics import TriggerCaptureQueue
from ha_voice.config import load_config


def _samples(seconds: float = 0.7) -> np.ndarray:
    time = np.arange(round(16000 * seconds), dtype=np.float32) / 16000
    return (0.2 * np.sin(2 * np.pi * 180 * time)).astype(np.float32)


def _start_result(score: float = 3.2) -> dict[str, object]:
    return {
        "kind": "start_phrase",
        "accepted": True,
        "score": score,
        "margin": 0.08,
        "audio_seconds": 0.7,
        "scores": {"_start_phrase": score, "_not_start_phrase": 3.8},
    }


def _command_result() -> dict[str, object]:
    return {
        "kind": "command",
        "accepted": True,
        "command": "good_night",
        "utterance": "Good night",
        "score": 3.1,
        "margin": 0.09,
        "audio_seconds": 0.6,
        "action_status": "sent",
    }


def test_trigger_queue_pairs_start_and_command_audio(tmp_path: Path) -> None:
    queue = TriggerCaptureQueue(tmp_path, sample_rate=16000, max_events=3)

    event_id = queue.capture(_samples(), _start_result())
    command_event_id = queue.capture(_samples(0.6), _command_result())

    assert command_event_id == event_id
    events = queue.list_events()
    assert len(events) == 1
    assert events[0]["id"] == event_id
    assert events[0]["start"]["audio_url"].endswith("/start.wav")
    assert events[0]["command"]["utterance"] == "Good night"
    assert events[0]["command"]["audio_url"].endswith("/command.wav")
    assert load_wav(queue.audio_path(event_id, "start.wav")).sample_rate == 16000


def test_trigger_queue_discards_oldest_event_at_capacity(tmp_path: Path) -> None:
    queue = TriggerCaptureQueue(tmp_path, sample_rate=16000, max_events=2)
    event_ids = [
        queue.capture(_samples(), _start_result(3.1 + index * 0.1))
        for index in range(3)
    ]

    listed_ids = [event["id"] for event in queue.list_events()]
    assert listed_ids == list(reversed(event_ids[1:]))
    assert not (queue.root / event_ids[0]).exists()


def test_promoting_false_trigger_creates_both_negative_templates(
    tmp_path: Path,
) -> None:
    queue = TriggerCaptureQueue(tmp_path, sample_rate=16000)
    event_id = queue.capture(_samples(), _start_result())
    queue.capture(_samples(0.6), _command_result())

    result = queue.promote_false_trigger(event_id)

    assert result["promoted"] == ["_not_start_phrase", "_not_command"]
    assert (tmp_path / "_not_start_phrase" / f"{event_id}_start.wav").exists()
    assert (tmp_path / "_not_command" / f"{event_id}_command.wav").exists()
    assert (tmp_path / "_negative_metadata" / f"{event_id}.json").exists()
    assert queue.list_events() == []


def test_dismiss_removes_candidate_without_training_it(tmp_path: Path) -> None:
    queue = TriggerCaptureQueue(tmp_path, sample_rate=16000)
    event_id = queue.capture(_samples(), _start_result())

    queue.dismiss(event_id)

    assert queue.list_events() == []
    assert not (tmp_path / "_not_start_phrase").exists()


@pytest.fixture
def config():
    return load_config(Path(__file__).resolve().parents[1] / "commands.toml")


def test_command_window_expires_without_new_audio_and_rearms_after_feedback(tmp_path, config, monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr("ha_voice.diagnostics.time.time", lambda: clock[0])
    listener = TriggerCaptureQueue(tmp_path, sample_rate=16000, config=config)
    studio = TriggerCaptureQueue(tmp_path, sample_rate=16000, config=config)
    event = listener.capture(_samples(), _start_result())
    assert studio.list_events()[0]["command_status"] == "waiting"
    clock[0] += 2  # Acknowledgement playback takes time.
    listener.arm_command_window()
    deadline = clock[0] + config.start_phrase.command_timeout_seconds
    metadata_path = listener.root / event / "metadata.json"
    persisted = metadata_path.read_bytes()
    assert json.loads(persisted)["command_deadline_at"] == deadline
    clock[0] = deadline - .01
    assert studio.list_events()[0]["command_status"] == "waiting"
    clock[0] = deadline
    assert studio.list_events()[0]["command_status"] == "nothing_detected"
    assert metadata_path.read_bytes() == persisted  # Polling does not rewrite captures.


@pytest.mark.parametrize("accepted", [True, False])
def test_captured_command_is_not_mislabeled_as_nothing_detected(tmp_path, config, monkeypatch, accepted):
    clock = [1000.0]
    monkeypatch.setattr("ha_voice.diagnostics.time.time", lambda: clock[0])
    queue = TriggerCaptureQueue(tmp_path, sample_rate=16000, config=config)
    queue.capture(_samples(), _start_result())
    clock[0] += 30  # Classification may finish after the command deadline.
    queue.capture(_samples(), {**_command_result(), "accepted": accepted})
    assert queue.list_events()[0]["command_status"] == ("accepted" if accepted else "rejected")


@pytest.mark.parametrize("next_result", [_start_result(), {"kind": "ignored", "accepted": False}])
def test_next_interaction_closes_unanswered_start(tmp_path, config, next_result):
    queue = TriggerCaptureQueue(tmp_path, sample_rate=16000, config=config)
    first = queue.capture(_samples(), _start_result())
    queue.capture(_samples(), next_result)
    old = next(event for event in queue.list_events() if event["id"] == first)
    assert old["command_status"] == "nothing_detected"


def test_old_capture_without_deadline_or_reason_remains_readable(tmp_path, config, monkeypatch):
    queue = TriggerCaptureQueue(tmp_path, sample_rate=16000)
    event = queue.capture(_samples(), _start_result())
    event_dir = queue.root / event
    metadata = queue._read_metadata(event_dir)
    metadata.pop("command_deadline_at")
    metadata["created_at"] = "1970-01-01T00:16:40+00:00"
    queue._write_metadata(event_dir, metadata)
    queue.config = config
    monkeypatch.setattr("ha_voice.diagnostics.time.time", lambda: 1001)
    assert queue.list_events()[0]["command_status"] == "waiting"
    monkeypatch.setattr("ha_voice.diagnostics.time.time", lambda: 2000)
    assert queue.list_events()[0]["command_status"] == "nothing_detected"
    metadata["command"] = {**_command_result(), "accepted": False, "margin": 0}
    queue._write_metadata(event_dir, metadata)
    listed = queue.list_events()[0]
    assert listed["command_status"] == "rejected"
    assert "rejection_reason" not in listed["command"]  # Do not infer historical thresholds.


@pytest.mark.parametrize("score,margin,reason", [
    (3.0, 0.0, "margin"), (5.0, .1, "distance"), (5.0, 0.0, "distance_and_margin"),
    (np.float32(3.0), np.float32(0.0), "margin"),
])
def test_rejection_reason_and_thresholds_are_snapshotted(tmp_path, config, score, margin, reason):
    queue = TriggerCaptureQueue(tmp_path, sample_rate=16000, config=config)
    queue.capture(_samples(), _start_result())
    result = {**_command_result(), "accepted": False, "score": score, "margin": margin}
    original = result.copy()
    queue.capture(_samples(), result)
    queue.config = replace(config, recognizer=replace(config.recognizer, max_distance=99, min_margin=0))
    command = queue.list_events()[0]["command"]
    assert command["rejection_reason"] == reason
    assert command["max_distance"] == config.recognizer.max_distance
    assert command["min_margin"] == config.recognizer.min_margin
    assert result == original  # Diagnostic enrichment must not alter recognition output.


def test_bank_margin_rejection_is_snapshotted(tmp_path, config):
    config = replace(config, recognizer=replace(config.recognizer, min_bank_margin=0.2))
    queue = TriggerCaptureQueue(tmp_path, sample_rate=16000, config=config)
    queue.capture(_samples(), _start_result())
    queue.capture(_samples(), {**_command_result(), "accepted": False, "bank_margin": 0.13})
    command = queue.list_events()[0]["command"]
    assert command["rejection_reason"] == "bank_margin"
    assert command["bank_margin"] == 0.13
    assert command["min_bank_margin"] == 0.2


def test_explicit_duration_rejection_is_preserved(tmp_path, config):
    queue = TriggerCaptureQueue(tmp_path, sample_rate=16000, config=config)
    queue.capture(_samples(), _start_result())
    queue.capture(_samples(), {**_command_result(), "accepted": False, "margin": 0,
                              "rejection_reason": "command_too_short", "min_audio_seconds": .42})
    command = queue.list_events()[0]["command"]
    assert command["rejection_reason"] == "command_too_short"
    assert command["min_audio_seconds"] == .42


def test_missed_wake_uses_wake_thresholds_and_label(tmp_path, config):
    queue = TriggerCaptureQueue(tmp_path, sample_rate=16000, config=config)
    queue.set_review_mode(True)
    queue.capture(_samples(), {"kind": "ignored", "accepted": False, "score": 3, "margin": .035,
                              "best_command": config.start_phrase.name})
    attempt = queue.list_events()[0]["attempt"]
    assert attempt["rejection_reason"] == "margin"
    assert attempt["min_margin"] == config.start_phrase.min_margin
    queue.capture(_samples(), {"kind": "ignored", "accepted": False, "score": 3, "margin": .2,
                              "best_command": "_not_start_phrase"})
    assert queue.list_events()[0]["attempt"]["rejection_reason"] == "not_start_phrase"
    assert queue.list_events()[0]["command_status"] is None


def test_accepted_result_has_no_inferred_rejection_reason(tmp_path, config):
    queue = TriggerCaptureQueue(tmp_path, sample_rate=16000, config=config)
    queue.capture(_samples(), _start_result())
    queue.capture(_samples(), _command_result())
    assert "rejection_reason" not in queue.list_events()[0]["command"]


def test_missed_attempts_opt_in_is_shared_and_expires(tmp_path, monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr("ha_voice.diagnostics.time.time", lambda: clock[0])
    studio = TriggerCaptureQueue(tmp_path, sample_rate=16000)
    listener = TriggerCaptureQueue(tmp_path, sample_rate=16000)
    rejected = {"kind": "ignored", "accepted": False, "rejection_reason": "start_too_short"}
    assert listener.capture(_samples(), rejected) is None
    assert studio.set_review_mode(True) == {"active": True, "remaining_seconds": 300}
    event = listener.capture(_samples(), rejected)
    assert studio.list_events()[0]["attempt"]["audio_url"].endswith("/attempt.wav")
    assert studio.audio_path(event, "attempt.wav").exists()
    clock[0] += 300
    assert not listener.review_status()["active"]
    assert listener.capture(_samples(), rejected) is None
    studio.set_review_mode(True)
    studio.set_review_mode(False)
    assert listener.capture(_samples(), rejected) is None
    assert len(studio.list_events()) == 1


@pytest.mark.parametrize("policy", ["broken", "null", "[]", '{"started_at": 0, "expires_at": 99999999999}', '{"started_at": 0, "expires_at": NaN}'])
def test_invalid_review_policy_fails_closed(tmp_path, policy):
    queue = TriggerCaptureQueue(tmp_path, sample_rate=16000)
    (queue.root.parent / "review-mode.json").write_text(policy)
    assert not queue.review_status()["active"]


def test_misses_are_bounded_and_do_not_attach_to_stale_wake(tmp_path):
    queue = TriggerCaptureQueue(tmp_path, sample_rate=16000, max_events=2)
    queue.capture(_samples(), _start_result())
    queue.capture(_samples(), {"kind": "ignored", "accepted": False})
    assert queue.capture(_samples(), _command_result()) is None
    queue.set_review_mode(True)
    for _ in range(4):
        queue.capture(_samples(), {"kind": "ignored", "accepted": False})
    assert len(queue.list_events()) == 2
    assert all(event.get("attempt") for event in queue.list_events())


def test_rejected_command_is_saved_without_review_mode(tmp_path):
    queue = TriggerCaptureQueue(tmp_path, sample_rate=16000)
    event = queue.capture(_samples(), _start_result())
    assert queue.capture(_samples(), {**_command_result(), "accepted": False}) == event
    assert queue.list_events()[0]["command"]["accepted"] is False


def test_correct_command_does_not_reject_valid_wake(tmp_path, config):
    queue = TriggerCaptureQueue(tmp_path, sample_rate=16000)
    event = queue.capture(_samples(), _start_result())
    queue.capture(_samples(), {**_command_result(), "accepted": False})
    original_start = queue.audio_path(event, "start.wav").read_bytes()
    original_command = queue.audio_path(event, "command.wav").read_bytes()
    result = queue.teach(event, "command", "lights_on", config)
    assert not result["already_taught"]
    assert (tmp_path / "lights_on" / result["filename"]).exists()
    assert not (tmp_path / "_not_start_phrase").exists()
    assert not (tmp_path / "_not_command").exists()
    assert queue.audio_path(event, "start.wav").read_bytes() == original_start
    assert queue.audio_path(event, "command.wav").read_bytes() == original_command
    assert queue.list_events()[0]["command"]["taught_as"] == "lights_on"
    with pytest.raises(ValueError, match="separately"):
        queue.promote_false_trigger(event)


def test_missed_wake_can_be_taught_and_provenance_survives_dismiss(tmp_path, config):
    queue = TriggerCaptureQueue(tmp_path, sample_rate=16000)
    queue.set_review_mode(True)
    event = queue.capture(_samples(), {"kind": "ignored", "accepted": False})
    result = queue.teach(event, "attempt", config.start_phrase.name, config)
    queue.dismiss(event)
    assert (tmp_path / config.start_phrase.name / result["filename"]).exists()
    provenance = json.loads((tmp_path / "_review_metadata" / f"{event}_attempt.json").read_text())
    assert provenance["event"]["attempt"]["accepted"] is False


def test_negative_label_applies_to_only_one_clip(tmp_path, config):
    queue = TriggerCaptureQueue(tmp_path, sample_rate=16000)
    event = queue.capture(_samples(), _start_result())
    queue.capture(_samples(), _command_result())
    queue.teach(event, "start", "_not_start_phrase", config)
    assert len(list((tmp_path / "_not_start_phrase").glob("*.wav"))) == 1
    assert not (tmp_path / "_not_command").exists()
    assert "taught_as" not in queue.list_events()[0]["command"]


def test_duplicate_concurrent_labels_do_not_duplicate_audio(tmp_path, config):
    queue = TriggerCaptureQueue(tmp_path, sample_rate=16000)
    event = queue.capture(_samples(), _start_result())
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: queue.teach(event, "start", config.start_phrase.name, config), range(2)))
    assert sorted(r["already_taught"] for r in results) == [False, True]
    assert len(list((tmp_path / config.start_phrase.name).glob("*.wav"))) == 1
    with pytest.raises(ValueError, match="already taught"):
        queue.teach(event, "start", "lights_off", config)


@pytest.mark.parametrize("clip,label", [("../command", "lights_on"), ("start", "../outside"), ("start", "unknown"), ("missing", "lights_on"), ("command", "lights_on")])
def test_invalid_labels_or_missing_clips_cannot_write_templates(tmp_path, config, clip, label):
    queue = TriggerCaptureQueue(tmp_path, sample_rate=16000)
    event = queue.capture(_samples(), _start_result())
    with pytest.raises((ValueError, FileNotFoundError)):
        queue.teach(event, clip, label, config)
    assert not (tmp_path / "lights_on").exists()


def test_failed_metadata_save_rolls_back_training_take(tmp_path, config, monkeypatch):
    queue = TriggerCaptureQueue(tmp_path, sample_rate=16000)
    event = queue.capture(_samples(), _start_result())
    def fail(*args):
        raise OSError("Disk full")
    monkeypatch.setattr(queue, "_write_json", fail)
    with pytest.raises(OSError):
        queue.teach(event, "start", config.start_phrase.name, config)
    assert not list((tmp_path / config.start_phrase.name).glob("*.wav"))
    assert queue.audio_path(event, "start.wav").exists()


def test_existing_template_is_never_overwritten(tmp_path, config):
    queue = TriggerCaptureQueue(tmp_path, sample_rate=16000)
    event = queue.capture(_samples(), _start_result())
    destination = tmp_path / "lights_on" / f"{event}_start.wav"
    destination.parent.mkdir()
    destination.write_bytes(b"existing")
    with pytest.raises(ValueError, match="already exists"):
        queue.teach(event, "start", "lights_on", config)
    assert destination.read_bytes() == b"existing"


def test_false_wake_original_survives_trimming_and_queue_pruning(tmp_path, config):
    queue = TriggerCaptureQueue(tmp_path, sample_rate=16000, max_events=1)
    samples = np.concatenate((np.zeros(8000, dtype=np.float32), _samples(), np.zeros(8000, dtype=np.float32)))
    event = queue.capture(samples, _start_result())
    original = queue.audio_path(event, "start.wav").read_bytes()
    result = queue.teach(event, "start", "_not_start_phrase", config)
    saved = tmp_path / "_diagnostics" / "labeled_false_wakes" / event / "original.wav"
    assert saved.read_bytes() == original
    assert (tmp_path / "_not_start_phrase" / result["filename"]).read_bytes() != original
    queue.capture(_samples(), _start_result())
    assert not (queue.root / event).exists()
    assert saved.read_bytes() == original
    assert queue.teach(event, "start", "_not_start_phrase", config)["already_taught"]


def test_legacy_promotion_preserves_original_false_wake(tmp_path):
    queue = TriggerCaptureQueue(tmp_path, sample_rate=16000)
    event = queue.capture(_samples(), _start_result())
    original = queue.audio_path(event, "start.wav").read_bytes()
    queue.promote_false_trigger(event)
    assert not (queue.root / event).exists()
    assert (queue.root.parent / "labeled_false_wakes" / event / "original.wav").read_bytes() == original


def _wake_attempt(config, **overrides) -> dict[str, object]:
    name = config.start_phrase.name
    result: dict[str, object] = {
        "kind": "ignored",
        "accepted": False,
        "score": config.start_phrase.max_distance + 0.3,
        "margin": 0.0,
        "audio_seconds": 0.8,
        "scores": {name: config.start_phrase.max_distance + 0.3, "_not_start_phrase": 9.0},
    }
    result.update(overrides)
    return result


def test_near_miss_wake_is_saved_when_an_accepted_wake_follows(tmp_path, config):
    queue = TriggerCaptureQueue(tmp_path, sample_rate=16000, config=config)
    short = config.start_phrase.min_audio_seconds - 0.05
    assert queue.capture(_samples(), _wake_attempt(config)) is None
    assert queue.capture(_samples(short), _wake_attempt(
        config, rejection_reason="start_too_short", audio_seconds=short, scores={})) is None
    assert queue.list_events() == []

    wake = queue.capture(_samples(), _start_result())

    events = queue.list_events()
    assert events[0]["id"] == wake
    attempts = events[1:]
    assert len(attempts) == 2
    assert all(event["auto_capture"]["wake_event"] == wake for event in attempts)
    assert all(event["id"] < wake for event in attempts)
    assert all(event["attempt"]["audio_url"].endswith("/attempt.wav") for event in attempts)


@pytest.mark.parametrize("overrides", [
    {"score": 9.0},
    {"rejection_reason": "start_too_short", "audio_seconds": 0.2},
    {"rejection_reason": "start_too_long", "audio_seconds": 2.4},
    {"rejection_reason": "duration_limit", "audio_seconds": 2.5},
])
def test_distant_or_unrelated_rejections_are_not_saved(tmp_path, config, overrides):
    if "score" in overrides:
        overrides = {"scores": {config.start_phrase.name: overrides["score"]}}
    else:
        overrides = {**overrides, "scores": {}}
    queue = TriggerCaptureQueue(tmp_path, sample_rate=16000, config=config)
    queue.capture(_samples(), _wake_attempt(config, **overrides))
    queue.capture(_samples(), _start_result())
    assert [event.get("auto_capture") for event in queue.list_events()] == [None]


def test_near_misses_expire_and_are_capped_per_wake(tmp_path, config, monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr("ha_voice.diagnostics.time.monotonic", lambda: clock[0])
    queue = TriggerCaptureQueue(tmp_path, sample_rate=16000, config=config)
    queue.capture(_samples(), _wake_attempt(config))
    clock[0] += 30.0
    for _ in range(5):
        queue.capture(_samples(), _wake_attempt(config))
        clock[0] += 1.0
    queue.capture(_samples(), _start_result())
    attempts = [event for event in queue.list_events() if event.get("auto_capture")]
    assert len(attempts) == 3
    assert all(event["auto_capture"]["seconds_before_wake"] <= 3.0 for event in attempts)

    # Saved near misses are consumed; a later wake does not save them again.
    queue.capture(_samples(), _start_result())
    assert len([event for event in queue.list_events() if event.get("auto_capture")]) == 3


def test_captures_at_the_same_instant_get_distinct_ordered_ids(tmp_path, config, monkeypatch):
    # A coarse clock (Windows ticks about every 16 ms) repeats the same time.
    class FrozenClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 1, 2, 3, 4, 5, 678900, tzinfo=tz)

    monkeypatch.setattr("ha_voice.diagnostics.datetime", FrozenClock)
    queue = TriggerCaptureQueue(tmp_path, sample_rate=16000, config=config)
    queue.capture(_samples(), _wake_attempt(config))
    queue.capture(_samples(), _wake_attempt(config))

    first = queue.capture(_samples(), _start_result())
    second = queue.capture(_samples(), _start_result())

    events = queue.list_events()
    assert len({event["id"] for event in events}) == len(events) == 4
    attempts = [event for event in events if event.get("auto_capture")]
    assert len(attempts) == 2
    assert all(event["auto_capture"]["wake_event"] == first for event in attempts)
    assert all(event["id"] < first for event in attempts)
    assert first < second


def test_pause_reset_closes_pending_diagnostic(tmp_path, config):
    queue = TriggerCaptureQueue(tmp_path, sample_rate=16000, config=config)
    queue.capture(_samples(), _start_result())
    queue.reset()
    assert queue.list_events()[0]["command_status"] == "nothing_detected"
    assert queue.capture(_samples(), _command_result()) is None

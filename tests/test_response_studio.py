"""The response core with a fake Drama generator and a fake checker (no Space, no model)."""

import hashlib
import importlib.util
import json
from pathlib import Path
import random
import shutil
import sys
import threading
import time
from uuid import uuid4
import wave

import numpy as np
import pytest

from ha_voice.asset_processing import publish_asset_library
from ha_voice.audio import Audio, encode_wav
from ha_voice.config import load_config
from ha_voice.drama_generation import _INLINE_TAG, DramaReference, max_lines_per_call
from ha_voice.response_studio import ResponseStudio
from ha_voice.take_check import CheckerUnavailable
from ha_voice.voice_generation import GeneratedBatch
from ha_voice.workspace_lock import BUSY_MESSAGE, WorkspaceLock
from response_contract import assert_check_result, assert_workspace

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "commands.toml"
LINES = ["電気をつけますね。", "[優しく]はい、どうぞ。", "少し待ってくださいね。"]


def tone_wav(seconds=0.6, amplitude=0.2, rate=44100, lead=0.1):
    """A 44.1 kHz PCM16 tone after ``lead`` seconds of silence, like a Space take."""
    t = np.arange(int(rate * seconds))
    samples = amplitude * np.sin(2 * np.pi * 220 * t / rate)
    samples[: int(rate * lead)] = 0
    return encode_wav(Audio(samples.astype(np.float32), rate))


def reference_wav(seconds=2):
    samples = .1 * np.sin(np.arange(24000 * seconds) * 2 * np.pi * 180 / 24000)
    return encode_wav(Audio(samples.astype(np.float32), 24000))


class FakeGenerator:
    """Writes short WAVs and per-line metrics like the Space's batch API."""

    space_id = "test/fake-drama"

    def __init__(self, root, *, silent=(), length=(), fail_call=None, block=None, during=None,
                 started=None, log=None):
        self.root = Path(root)
        self.silent, self.length = set(silent), set(length)
        self.fail_call, self.block, self.during, self.started, self.log = fail_call, block, during, started, log
        self.calls = []

    def _log(self, event, count):
        if self.log:
            with open(self.log, "a", encoding="utf-8") as output:
                output.write(f"{event} {time.time()!r} {count}\n")

    def generate_batch(self, *, texts, references=(), settings=None, consent_to_upload=False, captions=None):
        self.calls.append({"texts": list(texts), "references": list(references), "settings": settings,
                           "consent": consent_to_upload, "captions": None if captions is None else list(captions)})
        self._log("start", len(texts))
        if self.started is not None:
            self.started.set()
        if self.during:
            self.during(self)
        if self.block is not None:
            assert self.block.wait(30)
        if len(self.calls) == self.fail_call:
            raise RuntimeError("Simulated GPU failure")
        base = settings.seed if settings.seed != -1 else random.randrange(2**31)
        paths, items = [], []
        for index, text in enumerate(texts):
            path = self.root / f"{uuid4().hex}.wav"
            path.write_bytes(tone_wav(amplitude=1e-4 if text in self.silent else .2))
            paths.append(path)
            items.append({"index": index, "seed": (base + index) % 2**32,
                          "finish_reason": "length" if text in self.length else "eos",
                          "frames": 13, "audio_seconds": .6})
        self._log("end", len(texts))
        return GeneratedBatch(tuple(paths), {"schema_version": 1, "status": "done", "count": len(texts),
                                             "items": items})


def check_dict(text, finish_reason, status="pass", serial=0):
    expected = " ".join(_INLINE_TAG.sub("", text).split())
    if status == "pass":
        issues, heard = [], expected
        diff = [{"op": "equal", "expected": expected, "heard": expected, "issue": None}]
    else:
        issues = [{"kind": "missing_end", "severity": "fail", "detail": "The end of the line was not heard.",
                   "expected_span": None, "heard_span": None, "seconds": None}]
        heard = ""
        diff = [{"op": "missing", "expected": expected, "heard": "", "issue": 0}]
    return {"version": "1", "status": status, "expected_text": expected, "heard_text": heard,
            "expected_kana": "", "heard_kana": "", "diff": diff, "issues": issues,
            "audio": {"duration": .6, "speech_start": .1, "speech_end": .6, "peak_dbfs": -14.0, "end_dbfs": -14.0},
            "asr": {"transcriber": "fake", "seconds": float(serial), "no_speech_prob": .01, "avg_logprob": -.2},
            "finish_reason": finish_reason}


class FakeResult:
    def __init__(self, data):
        self.data = data

    def to_dict(self):
        return self.data


class FakeChecker:
    """Fails lines in ``fail`` and frame-limited takes; records what it read."""

    def __init__(self, *, fail=(), block=None, started=None, during=None, log=None):
        self.fail, self.block, self.started, self.during, self.log = set(fail), block, started, during, log
        self.checked = []
        self.devices = []

    def factory(self, device):
        self.devices.append(device)
        return self

    def check(self, path, text, finish_reason):
        self.checked.append((Path(path), text, finish_reason))
        if self.log:
            with open(self.log, "a", encoding="utf-8") as output:
                output.write(Path(path).name.split(".")[0] + "\n")
        if self.started is not None:
            self.started.set()
        if self.during:
            self.during(self)
        if self.block is not None:
            assert self.block.wait(30)
        status = "fail" if text in self.fail or finish_reason == "length" else "pass"
        return FakeResult(check_dict(text, finish_reason, status, len(self.checked)))


def make_studio(tmp_path, generator=None, checker=None, *, kind="studio", **options):
    generator = generator or FakeGenerator(tmp_path)
    checker = checker or FakeChecker()
    options = {"heartbeat_seconds": .2, "poll_seconds": .05, **options}
    return ResponseStudio(load_config(CONFIG), tmp_path / "response-studio", tmp_path / "assets",
                          generator_factory=lambda: generator, checker_factory=checker.factory,
                          kind=kind, **options)


def assert_contract(studio):
    assert_workspace(json.loads(studio.path.read_text(encoding="utf-8")))
    assert_workspace(studio.snapshot(), snapshot=True)


@pytest.fixture(autouse=True)
def no_model_library():
    before = "faster_whisper" in sys.modules
    yield
    assert before or "faster_whisper" not in sys.modules, "a test imported faster_whisper"


@pytest.fixture
def workspace(tmp_path):
    generator, checker = FakeGenerator(tmp_path), FakeChecker()
    studio = make_studio(tmp_path, generator, checker)
    yield studio, generator, checker
    assert_contract(studio)
    studio.close()


def add_lines(studio, texts=LINES, group="lights_on"):
    return [studio.save_phrase({"group": group, "text": text})["phrase"]["id"] for text in texts]


def add_reference(studio, transcript="これはテスト用の参照音声です。", name=""):
    return studio.add_reference(reference_wav(), name, transcript)["reference"]


def controls(**overrides):
    return {"reference_ids": [], "caption": "", "temperature": 1.0, "top_p": .9, "top_k": 30,
            "max_frames": 512, "seed": -1, "takes": 1, **overrides}


def request(studio, **overrides):
    """A generate payload; by default two takes of one new line with built-in controls."""
    payload = {"request_id": uuid4().hex, "consent_to_upload": True}
    modes = ("candidate_ids", "replace_failed", "like_candidate_id", "retry_job_id", "texts", "phrase_ids")
    if not any(key in overrides for key in modes):
        payload["phrase_ids"] = add_lines(studio, LINES[:1])
    if "controls" not in overrides and ("phrase_ids" in payload or "phrase_ids" in overrides or "texts" in overrides):
        payload["controls"] = controls(takes=2)
    payload.update(overrides)
    return payload


def run(studio, payload, checks=True):
    job = studio.generate(payload)
    return studio.wait(job["id"], timeout=20, checks=checks)


def takes_of(studio, job_id):
    return [c for c in studio.snapshot()["candidates"] if c["job_id"] == job_id]


def take(studio, take_id):
    return next(c for c in studio.snapshot()["candidates"] if c["id"] == take_id)


# ---------------------------------------------------------------- workspace


def test_new_workspace_starts_empty_and_matches_contract(workspace):
    studio, _, _ = workspace
    state = studio.snapshot()
    assert state["phrases"] == [] and state["references"] == [] and state["jobs"] == []
    assert state["version"] == 2 and state["checker"] == {"device": "cpu"}
    assert state["processes"][studio.process_id]["kind"] == "studio"
    assert state["checker_status"]["state"] == "idle"
    assert state["limits"]["max_lines_per_job"] == 32
    assert state["limits"]["frame_seconds"] == pytest.approx(2048 / 44100)
    assert "優しく" in state["tags"]["style"]
    assert not (ROOT / "src/ha_voice/response_examples.json").exists()


def test_cli_kind_refuses_a_missing_workspace(tmp_path):
    with pytest.raises(ValueError, match="no response workspace"):
        make_studio(tmp_path, kind="cli")
    assert not (tmp_path / "response-studio").exists()
    make_studio(tmp_path, kind="cli", create=True).close()
    reopened = make_studio(tmp_path, kind="cli")
    assert reopened.snapshot()["processes"][reopened.process_id]["kind"] == "cli"
    reopened.close()
    assert not list((tmp_path / "response-studio/processes").iterdir())


def test_phrase_edits_archive_restore_and_persistence(workspace):
    studio, generator, checker = workspace
    saved = studio.save_phrase({"group": "lights_on", "text": "[ささやき声で]つけますね。"})
    assert saved["unknown_tags"] == ["ささやき声で"]
    phrase = saved["phrase"]
    assert studio.save_phrase({"group": "lights_on", "text": phrase["text"]})["phrase"]["id"] == phrase["id"]
    assert studio.save_phrase({**phrase, "text": "[優しく]つけますね。"})["unknown_tags"] == []
    studio.archive_phrase(phrase["id"], True)
    for text in ("[優しく]", "[[優しく]]はい", "[優しく", "", "あ" * 301):
        with pytest.raises(ValueError):
            studio.save_phrase({"group": "lights_on", "text": text})
    with pytest.raises(ValueError, match="moved"):
        studio.save_phrase({**phrase, "group": "bye"})
    reopened = make_studio(studio.directory.parent, generator, checker)
    saved = next(p for p in reopened.snapshot()["phrases"] if p["id"] == phrase["id"])
    assert saved["text"] == "[優しく]つけますね。" and saved["archived"]
    reopened.archive_phrase(phrase["id"], False)
    reopened.close()
    assert not next(p for p in studio.snapshot()["phrases"] if p["id"] == phrase["id"])["archived"]


def test_references_add_edit_archive_and_play(workspace):
    studio, _, _ = workspace
    first = add_reference(studio)
    second = add_reference(studio, transcript="", name="Bright")
    assert first["name"] == "Reference 1" and second["name"] == "Bright"
    assert first["sample_rate"] == 24000 and first["seconds"] == pytest.approx(2)
    assert studio.reference_audio_path(first["id"]).read_bytes().startswith(b"RIFF")
    studio.save_controls(controls(reference_ids=[first["id"], second["id"]]))
    with pytest.raises(ValueError, match="transcript"):
        studio.generate(request(studio, controls=controls(reference_ids=[second["id"]])))
    edited = studio.update_reference({"id": second["id"], "transcript": " 今日はいい天気ですね。 ", "name": "Warm"})
    assert edited["reference"]["transcript"] == "今日はいい天気ですね。"
    with pytest.raises(ValueError):
        studio.update_reference({"id": second["id"], "transcript": "あ" * 301})
    studio.update_reference({"id": first["id"], "archived": True})
    assert studio.snapshot()["controls"]["reference_ids"] == [second["id"]]
    with pytest.raises(ValueError, match="Restore"):
        studio.generate(request(studio, controls=controls(reference_ids=[first["id"]])))
    before = studio.snapshot()["references"]
    with pytest.raises(ValueError):
        studio.add_reference(b"not audio", "", "")
    with pytest.raises(ValueError):
        studio.add_reference(reference_wav(seconds=21), "", "")
    assert studio.snapshot()["references"] == before
    assert len(list((studio.directory / "references").glob("*.wav"))) == 2
    with pytest.raises(ValueError):
        studio.reference_audio_path("../references")


def test_controls_are_validated_and_saved_only_when_asked(workspace):
    studio, generator, _ = workspace
    reference = add_reference(studio)
    saved = studio.save_controls(controls(reference_ids=[reference["id"]], caption="落ち着いた声", takes=3))
    assert saved["controls"]["takes"] == 3
    form = studio.snapshot()["controls"]
    for bad in ({"temperature": 0}, {"top_p": 1.5}, {"top_k": 0}, {"max_frames": 2000}, {"seed": -2},
                {"takes": 9}, {"caption": "[優しく]"}, {"caption": "あ" * 301}, {"reference_ids": ["x"]},
                {"reference_ids": [reference["id"]] * 2}, {"token": "x"}, {"temperature": "hot"}):
        with pytest.raises(ValueError):
            studio.save_controls(controls(**bad))
    assert studio.snapshot()["controls"] == form
    job = run(studio, request(studio, controls=controls(caption="明るく元気な声", seed=7)))
    assert job["controls"]["caption"] == "明るく元気な声"
    assert studio.snapshot()["controls"] == form
    run(studio, request(studio, controls=controls(caption="明るく元気な声", takes=1), save_controls=True))
    assert studio.snapshot()["controls"]["caption"] == "明るく元気な声"
    assert generator.calls[0]["settings"].seed == 7


# --------------------------------------------------------------- generation


def test_generate_stores_raw_and_processed_takes_with_metrics(workspace):
    studio, generator, checker = workspace
    reference = add_reference(studio)
    phrases = add_lines(studio)
    job = run(studio, request(studio, phrase_ids=phrases,
                              controls=controls(reference_ids=[reference["id"]], caption="優しい声", takes=2)))
    assert job["status"] == "completed" and job["completed"] == job["total"] == 6
    assert job["origin"] == "studio" and job["owner"] is None and job["started_at"]
    call = generator.calls[0]
    assert call["texts"] == [t for t in LINES for _ in range(2)]
    assert call["references"] == [DramaReference(studio.directory / "references" / f"{reference['id']}.wav",
                                                 reference["transcript"])]
    assert call["settings"].caption == "優しい声" and call["consent"]
    takes = takes_of(studio, job["id"])
    assert [t["text"] for t in takes] == call["texts"]
    for item in takes:
        assert item["backend"] == "drama" and item["processed"]
        assert item["generation"]["space"] == "test/fake-drama"
        assert item["generation"]["finish_reason"] == "eos"
        assert item["settings"] == job["controls"]
        assert item["check_state"] == "done" and item["check"]["status"] == "pass"
        assert_check_result(item["check"])
        raw = studio.directory / "candidates" / f"{item['id']}.raw.wav"
        playback = studio.audio_path(item["id"])
        with wave.open(str(raw)) as source, wave.open(str(playback)) as played:
            assert source.getframerate() == played.getframerate() == 44100
            # Leading silence trimmed, level normalized; the raw file is untouched.
            assert played.getnframes() < source.getnframes()
        assert item["seconds"] == pytest.approx(.52, abs=.02)   # the sound and 20 ms before it
    assert {path for path, _, _ in checker.checked} == {
        studio.directory / "candidates" / f"{t['id']}.raw.wav" for t in takes}
    assert len({t["generation"]["seed"] for t in takes}) == 6
    assert not studio.assets_dir.exists()


def test_process_wav_refusal_stores_the_raw_take_unprocessed(workspace):
    studio, generator, checker = workspace
    generator.silent = {LINES[1]}
    job = run(studio, request(studio, phrase_ids=add_lines(studio), controls=controls()))
    assert job["status"] == "completed"
    takes = {t["text"]: t for t in takes_of(studio, job["id"])}
    assert [t["processed"] for t in takes.values()] == [True, False, True]
    silent = takes[LINES[1]]
    raw = studio.directory / "candidates" / f"{silent['id']}.raw.wav"
    assert studio.audio_path(silent["id"]).read_bytes() == raw.read_bytes()
    assert silent["seconds"] == pytest.approx(.6)
    assert raw in {path for path, _, _ in checker.checked}


def test_texts_and_group_find_or_create_lines(workspace):
    studio, _, _ = workspace
    existing = add_lines(studio, LINES[:1])[0]
    job = run(studio, request(studio, texts=[LINES[0], LINES[2], LINES[2]], group="lights_on",
                              controls=controls(takes=1)))
    phrases = studio.snapshot()["phrases"]
    assert [p["text"] for p in phrases] == [LINES[0], LINES[2]]
    assert [e["phrase_id"] for e in job["entries"]] == [existing, phrases[1]["id"]]
    with pytest.raises(ValueError):
        studio.generate(request(studio, texts=["[優しく]"], group="lights_on", controls=controls()))
    with pytest.raises(ValueError, match="group"):
        studio.generate(request(studio, texts=["はい。"], group="unknown", controls=controls()))
    assert len(studio.snapshot()["phrases"]) == 2


def load_space_batch_api():
    path = ROOT / "deploy/huggingface/drama3-japanese/batch_api.py"
    spec = importlib.util.spec_from_file_location("drama_space_batch_api", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def space_decision(api, texts, max_frames, transcripts, seconds, caption):
    """The most leading lines (≤ 16) that the Space's own budget accepts in one call."""
    best = 0
    for size in range(1, min(16, len(texts)) + 1):
        try:
            api.gpu_seconds(texts[:size], max_frames, transcripts, seconds, caption=caption)
        except ValueError:
            continue
        best = size
    return best


def test_chunk_sizing_equals_the_space_gpu_budget():
    api = load_space_batch_api()
    rng = random.Random(4)
    outcomes = set()
    for _ in range(600):
        texts = ["あ" * rng.randint(1, 300) for _ in range(rng.randint(1, 24))]
        transcripts = ["い" * rng.randint(1, 300) for _ in range(rng.randint(0, 3))]
        seconds = rng.choice([0.0, rng.uniform(0, 60), rng.uniform(100, 400)]) if transcripts else 0.0
        max_frames = rng.choice([1, 40, 256, 512, 700, 1024])
        caption = rng.choice(["", "  ", "優しい声", "う" * 300])
        expected = space_decision(api, texts, max_frames, transcripts, seconds, caption)
        outcomes.add(expected)
        if expected:
            assert max_lines_per_call(texts, max_frames, transcripts, seconds, caption=caption) == expected
        else:
            with pytest.raises(ValueError, match="too long"):
                max_lines_per_call(texts, max_frames, transcripts, seconds, caption=caption)
    assert {0, 1, 16} <= outcomes and len(outcomes) > 6


def test_jobs_are_split_into_calls_the_space_accepts(workspace):
    studio, generator, _ = workspace
    references = [add_reference(studio, transcript="あ" * 300) for _ in range(3)]
    phrases = add_lines(studio, [f"{n}番目の少し長いテスト用の文です。" for n in range(4)])
    job = run(studio, request(studio, phrase_ids=phrases, controls=controls(
        reference_ids=[r["id"] for r in references], max_frames=1024, takes=4)))
    api = load_space_batch_api()
    assert [len(call["texts"]) for call in generator.calls] == [12, 4]
    for call in generator.calls:
        api.gpu_seconds(call["texts"], 1024, [r["transcript"] for r in references], 6.0, caption="")
    assert job["status"] == "completed"


def test_fixed_seeds_are_offset_per_entry_across_chunks(workspace):
    studio, generator, _ = workspace
    job = run(studio, request(studio, phrase_ids=add_lines(studio), controls=controls(seed=100, takes=8)))
    assert [len(c["texts"]) for c in generator.calls] == [16, 8]
    assert [c["settings"].seed for c in generator.calls] == [100, 116]
    seeds = [t["generation"]["seed"] for t in takes_of(studio, job["id"])]
    assert seeds == list(range(100, 124))


def test_like_and_replace_use_new_random_seeds(workspace):
    studio, generator, _ = workspace
    job = run(studio, request(studio, controls=controls(seed=5, caption="静かな声", takes=1)))
    first = takes_of(studio, job["id"])[0]
    like = run(studio, request(studio, like_candidate_id=first["id"], takes=3))
    assert like["total"] == 3 and like["controls"] == {**job["controls"], "seed": -1}
    assert generator.calls[-1]["settings"].seed == -1
    studio.review({"candidate_ids": [first["id"]], "status": "rejected"})
    replaced = run(studio, request(studio, candidate_ids=[first["id"]], controls=controls(seed=9, top_k=50)))
    assert replaced["controls"]["seed"] == -1 and replaced["controls"]["top_k"] == 50
    old, new = take(studio, first["id"]), takes_of(studio, replaced["id"])[0]
    assert old["replacement_id"] == new["id"] and new["replaces"] == first["id"]
    assert old["status"] == "rejected" and studio.audio_path(old["id"]).exists()
    with pytest.raises(ValueError, match="already replaced"):
        studio.generate(request(studio, candidate_ids=[first["id"]], controls=controls()))


def test_replace_failed_takes_is_explicit(workspace):
    studio, generator, checker = workspace
    checker.fail = {LINES[1]}
    generator.length = {LINES[2]}
    job = run(studio, request(studio, phrase_ids=add_lines(studio), controls=controls(caption="穏やか", seed=3, takes=2)))
    calls = len(generator.calls)
    time.sleep(.3)
    assert len(generator.calls) == calls  # nothing is re-rolled automatically
    failed = {t["id"] for t in takes_of(studio, job["id"]) if t["check"]["status"] == "fail"}
    assert len(failed) == 4
    replacement = run(studio, request(studio, replace_failed=job["id"]))
    assert {e["replaces"] for e in replacement["entries"]} == failed
    assert replacement["controls"] == {**job["controls"], "seed": -1}
    linked = {t["replaces"]: t["id"] for t in takes_of(studio, replacement["id"])}
    for item in takes_of(studio, job["id"]):
        assert item["replacement_id"] == linked.get(item["id"])
    with pytest.raises(ValueError, match="no failed takes"):
        studio.generate(request(studio, replace_failed=job["id"]))
    given = studio.generate(request(studio, replace_failed=replacement["id"], controls=controls(caption="別の声")))
    assert given["controls"]["caption"] == "別の声" and given["controls"]["seed"] == -1
    studio.wait(given["id"], timeout=20)


# ---------------------------------------------------------- per-line captions

CAPTIONED = {"welcome": "明るい声", "good_night": "ささやくような声", "lights_on": "落ち着いた声"}


def four_groups(studio):
    """One line in each of four groups: welcome, good_night, lights_on, bye."""
    return {group: add_lines(studio, [text], group)[0] for group, text in (
        ("welcome", "おかえりなさい。"), ("good_night", "[優しく]おやすみなさい。"),
        ("lights_on", "はい、電気つけますね。"), ("bye", "いってらっしゃい。"))}


def captions_of(studio, job):
    return [take(studio, t["id"])["settings"]["caption"] for t in takes_of(studio, job["id"])]


def test_group_and_line_captions_are_decoded_together(workspace):
    studio, generator, _ = workspace
    lines = four_groups(studio)
    refs = [add_reference(studio)["id"] for _ in range(3)]
    job = run(studio, request(studio, phrase_ids=list(lines.values()),
                              controls=controls(reference_ids=refs, caption="普通の声", seed=100),
                              group_captions=CAPTIONED,
                              line_captions={lines["lights_on"]: " 低い声 "}))
    expected = ["明るい声", "ささやくような声", "低い声", "普通の声"]
    assert len(generator.calls) == 1
    call = generator.calls[0]
    assert call["captions"] == expected and call["settings"].caption == "普通の声"
    assert call["settings"].seed == 100 and len(call["references"]) == 3
    assert job["controls"]["caption"] == "普通の声" and job["controls"]["captions"] == expected
    assert captions_of(studio, job) == expected
    for item in takes_of(studio, job["id"]):
        assert "captions" not in item["settings"]
        assert {k: v for k, v in item["settings"].items() if k != "caption"} == {
            k: v for k, v in job["controls"].items() if k not in ("caption", "captions")}
    assert [t["generation"]["seed"] for t in takes_of(studio, job["id"])] == [100, 101, 102, 103]


def test_one_shared_caption_keeps_the_single_caption_call_and_shape(workspace):
    studio, generator, _ = workspace
    lines = four_groups(studio)
    job = run(studio, request(studio, phrase_ids=[lines["welcome"], lines["bye"]],
                              controls=controls(caption="普通の声"), group_captions={"welcome": "普通の声"}))
    assert generator.calls[0]["captions"] is None and generator.calls[0]["settings"].caption == "普通の声"
    assert "captions" not in job["controls"] and job["controls"]["caption"] == "普通の声"
    job = run(studio, request(studio, phrase_ids=[lines["welcome"]], controls=controls(caption="普通の声"),
                              group_captions={"welcome": ""}))
    assert generator.calls[1]["captions"] is None and generator.calls[1]["settings"].caption == ""
    assert job["controls"]["caption"] == "" and captions_of(studio, job) == [""]


def test_captions_follow_each_line_into_chunks_and_retry(workspace):
    studio, generator, _ = workspace
    generator.fail_call = 2
    lines = four_groups(studio)
    phrases = [lines["welcome"], lines["good_night"], lines["bye"]]
    first = run(studio, request(studio, phrase_ids=phrases, controls=controls(seed=50, takes=8),
                                group_captions={"welcome": "明るい声", "good_night": "ささやくような声"}))
    per_entry = ["明るい声"] * 8 + ["ささやくような声"] * 8 + [""] * 8
    assert first["status"] == "failed" and first["controls"]["captions"] == per_entry
    assert generator.calls[0]["captions"] == per_entry[:16]
    assert generator.calls[1]["captions"] is None and generator.calls[1]["settings"].caption == ""
    retry = run(studio, request(studio, retry_job_id=first["id"]))
    assert retry["status"] == "completed" and "captions" not in retry["controls"]
    assert retry["controls"]["caption"] == "" and captions_of(studio, retry) == [""] * 8
    assert [t["generation"]["seed"] for t in takes_of(studio, retry["id"])] == list(range(66, 74))
    with pytest.raises(ValueError, match="own captions"):
        studio.generate(request(studio, retry_job_id=retry["id"], group_captions={"bye": "x"}))


def test_retry_keeps_mixed_captions_of_the_remaining_lines(workspace):
    studio, generator, _ = workspace
    generator.fail_call = 1
    lines = four_groups(studio)
    first = run(studio, request(studio, phrase_ids=list(lines.values()), controls=controls(caption="既定"),
                                group_captions=CAPTIONED))
    assert first["status"] == "failed" and first["completed"] == 0
    generator.fail_call = None
    retry = run(studio, request(studio, retry_job_id=first["id"]))
    expected = ["明るい声", "ささやくような声", "落ち着いた声", "既定"]
    assert retry["controls"]["captions"] == expected and retry["controls"]["caption"] == "既定"
    assert generator.calls[-1]["captions"] == expected and captions_of(studio, retry) == expected


def test_replacing_and_varying_takes_keeps_each_lines_caption(workspace):
    studio, generator, checker = workspace
    lines = four_groups(studio)
    checker.fail = {"おかえりなさい。", "いってらっしゃい。"}
    job = run(studio, request(studio, phrase_ids=list(lines.values()), controls=controls(caption="既定", seed=4),
                              group_captions=CAPTIONED))
    welcome, good_night, lights_on, bye = takes_of(studio, job["id"])

    # Replace failed takes with the job's controls: each keeps its own caption.
    failed = run(studio, request(studio, replace_failed=job["id"]))
    assert failed["controls"]["captions"] == ["明るい声", "既定"] and failed["controls"]["caption"] == "既定"
    assert generator.calls[-1]["captions"] == ["明るい声", "既定"]
    assert {k: v for k, v in failed["controls"].items() if k != "captions"} == {
        **{k: v for k, v in job["controls"].items() if k != "captions"}, "seed": -1}

    # Takes that differ only in caption can be replaced together without controls.
    both = run(studio, request(studio, candidate_ids=[good_night["id"], lights_on["id"]]))
    assert both["controls"]["captions"] == ["ささやくような声", "落ち着いた声"]
    assert captions_of(studio, both) == ["ささやくような声", "落ち着いた声"]

    # With controls: the form's caption, unless keep_captions; group and line captions win.
    given = studio.generate(request(studio, candidate_ids=[t["id"] for t in takes_of(studio, both["id"])],
                                    controls=controls(caption="新しい声", top_k=50)))
    assert given["controls"]["caption"] == "新しい声" and "captions" not in given["controls"]
    studio.wait(given["id"], timeout=20)
    kept = run(studio, request(studio, candidate_ids=[t["id"] for t in takes_of(studio, given["id"])],
                               controls=controls(top_k=40), keep_captions=True,
                               line_captions={lines["lights_on"]: "低い声"}))
    assert kept["controls"]["captions"] == ["新しい声", "低い声"] and kept["controls"]["top_k"] == 40

    # More like a take: its caption, with or without controls.
    like = run(studio, request(studio, like_candidate_id=good_night["id"], takes=2))
    assert like["controls"]["caption"] == "ささやくような声" and "captions" not in like["controls"]
    like = run(studio, request(studio, like_candidate_id=good_night["id"], controls=controls(temperature=.8),
                               keep_captions=True))
    assert like["controls"]["caption"] == "ささやくような声" and like["controls"]["temperature"] == .8
    like = run(studio, request(studio, like_candidate_id=good_night["id"], controls=controls(temperature=.8)))
    assert like["controls"]["caption"] == ""
    like = run(studio, request(studio, like_candidate_id=welcome["id"], group_captions={"welcome": "元気な声"}))
    assert like["controls"]["caption"] == "元気な声"
    assert bye["settings"]["caption"] == "既定"


def test_differing_controls_besides_caption_still_need_controls(workspace):
    studio, _, _ = workspace
    lines = four_groups(studio)
    first = run(studio, request(studio, phrase_ids=[lines["welcome"]], controls=controls(top_k=10)))
    second = run(studio, request(studio, phrase_ids=[lines["bye"]], controls=controls(top_k=20)))
    with pytest.raises(ValueError, match="different controls"):
        studio.generate(request(studio, candidate_ids=[takes_of(studio, first["id"])[0]["id"],
                                                       takes_of(studio, second["id"])[0]["id"]]))


@pytest.mark.parametrize("change, message", [
    ({"group_captions": {"no_such_group": "x"}}, "Unknown response group"),
    ({"group_captions": {"morning": "x"}}, "matches no line"),
    ({"line_captions": {"f" * 32: "x"}}, "matches no line"),
    ({"line_captions": {"not-an-id": "x"}}, "Invalid item identifier"),
    ({"group_captions": {"lights_on": "[優しく]"}}, "square brackets"),
    ({"group_captions": {"lights_on": "あ" * 301}}, "300 characters"),
    ({"group_captions": {"lights_on": 3}}, "must be text"),
    ({"group_captions": ["lights_on"]}, "must be an object"),
    ({"keep_captions": True}, "keep_captions applies only"),
    ({"keep_captions": "yes"}, "true or false"),
])
def test_invalid_captions_never_call_remote(workspace, change, message):
    studio, generator, _ = workspace
    with pytest.raises(ValueError, match=message):
        studio.generate(request(studio, **change))
    assert generator.calls == [] and studio.snapshot()["jobs"] == []


def test_v2_jobs_without_captions_load_retry_and_replace_unchanged(tmp_path):
    directory = tmp_path / "response-studio"
    directory.mkdir()
    fixture = Path(__file__).parent / "fixtures" / "response_pipeline" / "workspace_v2.json"
    shutil.copyfile(fixture, directory / "workspace.json")
    (directory / "references").mkdir()
    for number in (1, 2, 3):
        (directory / "references" / f"{number:032x}.wav").write_bytes(reference_wav())
    before = json.loads(fixture.read_text(encoding="utf-8"))
    generator = FakeGenerator(tmp_path)
    studio = make_studio(tmp_path, generator)
    try:
        jobs = {job["id"]: job for job in studio.snapshot()["jobs"]}
        for job in before["jobs"]:
            assert "captions" not in jobs[job["id"]]["controls"]
            if job["status"] not in ("queued", "running"):  # those are reaped as interrupted
                assert jobs[job["id"]] == job
        failed_job = f"{0x33:032x}"
        retry = run(studio, request(studio, retry_job_id=failed_job), checks=False)
        assert retry["status"] == "completed" and "captions" not in retry["controls"]
        assert retry["controls"]["caption"] == "落ち着いた優しい女性の声"
        assert generator.calls[-1]["captions"] is None
        replaced = run(studio, request(studio, replace_failed=failed_job), checks=False)
        assert replaced["controls"] == {**jobs[failed_job]["controls"], "seed": -1}
        assert captions_of(studio, replaced) == ["落ち着いた優しい女性の声"]
        assert_contract(studio)
    finally:
        studio.close()


def test_failure_keeps_completed_chunks_and_retry_does_only_the_rest(workspace):
    studio, generator, _ = workspace
    generator.fail_call = 2
    first = run(studio, request(studio, phrase_ids=add_lines(studio), controls=controls(seed=50, takes=8)))
    assert first["status"] == "failed" and "Simulated GPU failure" in first["error"]
    assert first["completed"] == 16 and len(takes_of(studio, first["id"])) == 16
    retry = run(studio, request(studio, retry_job_id=first["id"]))
    assert retry["status"] == "completed" and retry["total"] == 8
    assert [t["generation"]["seed"] for t in takes_of(studio, retry["id"])] == list(range(66, 74))
    assert next(j for j in studio.snapshot()["jobs"] if j["id"] == first["id"])["retried_by"] == retry["id"]
    with pytest.raises(ValueError, match="already retried"):
        studio.generate(request(studio, retry_job_id=first["id"]))
    with pytest.raises(ValueError, match="unfinished"):
        studio.generate(request(studio, retry_job_id=retry["id"]))


def test_a_briefly_held_workspace_file_does_not_discard_a_paid_chunk(workspace, monkeypatch):
    import ha_voice.response_studio as module

    studio, generator, _ = workspace
    replace, held = module._replace, {"left": 0, "refused": 0}

    def flaky(source, destination):
        if held["left"]:
            held["left"] -= 1
            held["refused"] += 1
            raise PermissionError("held by a scanner")
        replace(source, destination)

    monkeypatch.setattr(module, "_replace", flaky)
    # More refusals than one save retries, so storing the chunk fails once and is retried.
    generator.during = lambda _generator: held.update(left=15)
    job = run(studio, request(studio, phrase_ids=add_lines(studio, LINES[:1])))
    assert held["refused"] == 15
    assert job["status"] == "completed" and len(takes_of(studio, job["id"])) == job["total"]
    assert all((studio.directory / "candidates" / f"{t['id']}.wav").exists()
               for t in takes_of(studio, job["id"]))


def test_duplicate_request_does_not_charge_for_another_job(workspace):
    studio, generator, _ = workspace
    payload = request(studio)
    first = run(studio, payload)
    second = studio.generate(payload)
    assert second["id"] == first["id"] and len(generator.calls) == 1
    assert len(studio.snapshot()["jobs"]) == 1


def test_jobs_queue_and_cancel_keeps_the_inflight_chunk(workspace):
    studio, generator, _ = workspace
    started, release = threading.Event(), threading.Event()
    generator.started, generator.block = started, release
    job = studio.generate(request(studio, phrase_ids=add_lines(studio), controls=controls(takes=8)))
    assert started.wait(5)
    later = studio.generate(request(studio))
    queued = studio.generate(request(studio))
    assert [j["status"] for j in studio.snapshot()["jobs"]] == ["running", "queued", "queued"]
    assert studio.cancel(queued["id"])["status"] == "cancelled"
    assert studio.cancel(job["id"])["cancel_requested"]
    release.set()
    job = studio.wait(job["id"], timeout=20)
    assert job["status"] == "cancelled" and job["completed"] == 16
    assert studio.wait(later["id"], timeout=20)["status"] == "completed"
    assert [len(c["texts"]) for c in generator.calls] == [16, 2]


@pytest.mark.parametrize("change", [
    {"controls": controls(takes=0)}, {"controls": controls(takes=1.5)}, {"phrase_ids": ["../oops"]},
    {"controls": controls(temperature=float("nan"))}, {"controls": {"token": "x"}}, {"controls": None},
    {"controls": controls(max_frames=0)}, {"phrase_ids": []}, {"request_id": "x"},
    {"candidate_ids": [uuid4().hex]}, {"retry_job_id": uuid4().hex},
])
def test_invalid_generation_never_calls_remote(workspace, change):
    studio, generator, _ = workspace
    with pytest.raises(ValueError):
        studio.generate(request(studio, **change))
    time.sleep(.1)
    assert not generator.calls and not studio.snapshot()["jobs"]


def test_references_need_consent_and_limits_apply(workspace):
    studio, generator, _ = workspace
    reference = add_reference(studio)
    with pytest.raises(ValueError, match="permission"):
        studio.generate(request(studio, consent_to_upload=False, controls=controls(reference_ids=[reference["id"]])))
    assert run(studio, request(studio, consent_to_upload=False))["status"] == "completed"
    phrases = add_lines(studio, [f"{n}です。" for n in range(33)])
    with pytest.raises(ValueError):
        studio.generate(request(studio, phrase_ids=phrases))
    with pytest.raises(ValueError, match="1–64"):
        studio.generate(request(studio, phrase_ids=phrases[:9], controls=controls(takes=8)))
    assert len(generator.calls) == 1


def test_incomplete_batch_or_invalid_audio_leaves_no_partial_takes(workspace):
    studio, generator, _ = workspace
    original = generator.generate_batch

    def incomplete(**kwargs):
        result = original(**kwargs)
        return GeneratedBatch(result.audio_paths[:-1], result.remote_metrics)

    generator.generate_batch = incomplete
    assert run(studio, request(studio))["status"] == "failed"

    def invalid(**kwargs):
        result = original(**kwargs)
        result.audio_paths[-1].write_bytes(b"not audio")
        return result

    generator.generate_batch = invalid
    job = run(studio, request(studio))
    assert job["status"] == "failed" and "unreadable" in job["error"]

    def no_metrics(**kwargs):
        return GeneratedBatch(original(**kwargs).audio_paths, {"status": "done"})

    generator.generate_batch = no_metrics
    assert run(studio, request(studio))["status"] == "failed"
    assert studio.snapshot()["candidates"] == []
    assert not list((studio.directory / "candidates").glob("*"))


# ----------------------------------------------------------------- checking


def test_wait_honours_timeout_and_raises_when_it_cannot_check(tmp_path):
    release = threading.Event()
    generator = FakeGenerator(tmp_path, block=release)

    def unavailable(device):
        raise CheckerUnavailable("Install the 'check' extra to check takes")

    studio = ResponseStudio(load_config(CONFIG), tmp_path / "ws", tmp_path / "assets", poll_seconds=.05,
                            generator_factory=lambda: generator, checker_factory=unavailable)
    try:
        job = studio.generate(request(studio))
        with pytest.raises(TimeoutError):
            studio.wait(job["id"], timeout=.3, checks=False)
        with pytest.raises(CheckerUnavailable, match="check"):
            studio.wait(job["id"], timeout=5)
        release.set()
        assert studio.wait(job["id"], timeout=20, checks=False)["status"] == "completed"
        time.sleep(.3)
        state = studio.snapshot()
        assert state["checker_status"]["state"] == "unavailable"
        assert "'check' extra" in state["checker_status"]["message"]
        assert state["checker_status"]["queued"] == 2
        assert {c["check_state"] for c in state["candidates"]} == {"queued"}
        assert_workspace(state, snapshot=True)
        with pytest.raises(CheckerUnavailable):
            studio.run_checks([])
    finally:
        release.set()
        studio.close()


def test_default_checker_is_never_loaded_without_a_queued_take(tmp_path):
    studio = ResponseStudio(load_config(CONFIG), tmp_path / "ws", tmp_path / "assets", poll_seconds=.05)
    try:
        studio.save_phrase({"group": "bye", "text": "またね。"})
        time.sleep(.3)
        assert studio.snapshot()["checker_status"]["state"] == "idle"
    finally:
        studio.close()
    assert "faster_whisper" not in sys.modules


def test_recheck_while_a_check_runs_discards_the_stale_result(tmp_path):
    started, release = threading.Event(), threading.Event()
    checker = FakeChecker(started=started, block=release)
    studio = make_studio(tmp_path, checker=checker, kind="cli", create=True)
    try:
        job = run(studio, request(studio, controls=controls(takes=1)), checks=False)
        first = takes_of(studio, job["id"])[0]
        worker = threading.Thread(target=studio.run_checks)
        worker.start()
        assert started.wait(5)
        running = take(studio, first["id"])
        assert running["check_state"] == "running" and running["check_owner"] == studio.process_id
        studio.recheck({"candidate_ids": [first["id"]]})
        requeued = take(studio, first["id"])
        assert requeued["check_state"] == "queued" and requeued["check_token"] != running["check_token"]
        release.set()
        worker.join(10)
        final = take(studio, first["id"])
        assert final["check_state"] == "done"
        assert final["check"]["asr"]["seconds"] == 2.0  # the second check's result, not the first
        assert len(checker.checked) == 2
        assert_contract(studio)
    finally:
        release.set()
        studio.close()


def test_run_checks_and_cli_device_stay_in_the_process(tmp_path):
    checker = FakeChecker()
    studio = make_studio(tmp_path, checker=checker, kind="cli", create=True)
    try:
        job = run(studio, request(studio, controls=controls(takes=2)), checks=False)
        assert {t["check_state"] for t in takes_of(studio, job["id"])} == {"queued"}
        assert studio.set_checker({"device": "cuda"}) == {"checker": {"device": "cuda"}}
        assert studio.snapshot()["checker"]["device"] == "cpu"
        assert studio.run_checks() == 2
        assert checker.devices == ["cuda"]
        first = takes_of(studio, job["id"])[0]
        assert studio.run_checks([first["id"]]) == 1
        assert studio.run_checks([]) == 0
        with pytest.raises(ValueError):
            studio.set_checker({"device": "tpu"})
        assert_contract(studio)
    finally:
        studio.close()


def test_studio_checker_device_is_saved_and_used(workspace):
    studio, _, checker = workspace
    studio.set_checker({"device": "cuda"})
    assert studio.snapshot()["checker"] == {"device": "cuda"}
    run(studio, request(studio))
    assert checker.devices[-1] == "cuda"


def test_rechecking_a_migrated_omnivoice_take_is_allowed(tmp_path):
    write_v1_workspace(tmp_path / "response-studio", tmp_path / "assets")
    studio = make_studio(tmp_path)
    try:
        kept = next(c for c in studio.snapshot()["candidates"] if c["status"] == "kept")
        studio.recheck({"candidate_ids": [kept["id"]]})
        deadline = time.monotonic() + 10
        while take(studio, kept["id"])["check_state"] != "done" and time.monotonic() < deadline:
            time.sleep(.05)
        checked = take(studio, kept["id"])
        assert checked["check_state"] == "done" and checked["check"]["finish_reason"] is None
        assert_contract(studio)
    finally:
        studio.close()


# ------------------------------------------------------------------ locking


def test_locks_are_not_held_during_generation_or_checking(tmp_path):
    results = []

    def try_locks(_):
        def probe():
            other = WorkspaceLock(tmp_path / "response-studio" / "workspace.lock", timeout=2)
            with other:
                pass
            other.close()
            with studio.lock:
                results.append(True)

        thread = threading.Thread(target=probe)
        thread.start()
        thread.join(5)

    generator, checker = FakeGenerator(tmp_path, during=try_locks), FakeChecker(during=try_locks)
    studio = make_studio(tmp_path, generator, checker)
    try:
        run(studio, request(studio))
        assert len(results) == 3  # one Space call, two checks
    finally:
        studio.close()


def test_saves_retry_permission_errors_then_roll_back(workspace, monkeypatch):
    import ha_voice.response_studio as module

    studio, _, _ = workspace
    phrase = add_lines(studio, LINES[:1])[0]
    replace, failures = module._replace, []

    def flaky(source, destination):
        if len(failures) < 3:
            failures.append(destination)
            raise PermissionError("held by a scanner")
        replace(source, destination)

    monkeypatch.setattr(module, "_replace", flaky)
    studio.archive_phrase(phrase, True)
    assert len(failures) == 3 and json.loads(studio.path.read_text(encoding="utf-8"))["phrases"][0]["archived"]

    def held(source, destination):
        raise PermissionError("held")

    monkeypatch.setattr(module, "_replace", held)
    persisted = studio.path.read_bytes()
    with pytest.raises(PermissionError):
        studio.archive_phrase(phrase, False)
    monkeypatch.setattr(module, "_replace", replace)
    assert studio.path.read_bytes() == persisted
    assert studio.snapshot()["phrases"][0]["archived"]
    assert not list(studio.directory.glob("*.tmp"))


def test_snapshot_since_revision(workspace):
    studio, _, _ = workspace
    revision = studio.snapshot()["revision"]
    studio._volatile_changed = 0  # as if the checker status settled long ago
    assert studio.snapshot(revision) is None
    time.sleep(.5)  # heartbeats never move the revision
    assert studio.snapshot(revision) is None
    add_lines(studio, LINES[:1])
    assert studio.snapshot(revision)["revision"] == revision + 1
    with pytest.raises(ValueError):
        studio.snapshot("1")


def test_a_fresh_cli_process_reports_an_unchanged_revision(tmp_path):
    make_studio(tmp_path, create=True).close()
    cli = make_studio(tmp_path, kind="cli")
    try:
        revision = cli.snapshot()["revision"]
        assert cli.snapshot(revision) is None  # no 10 s grace for one-shot CLI calls
    finally:
        cli.close()


def test_close_hands_back_this_process_work(tmp_path):
    started, release = threading.Event(), threading.Event()
    studio = make_studio(tmp_path, FakeGenerator(tmp_path, started=started, block=release))
    job = studio.generate(request(studio))
    assert started.wait(5)
    process_file = studio.directory / "processes" / f"{studio.process_id}.json"
    assert process_file.exists()
    studio.close()
    release.set()
    reopened = make_studio(tmp_path)
    try:
        time.sleep(.3)
        closed = next(j for j in reopened.snapshot()["jobs"] if j["id"] == job["id"])
        assert closed["status"] == "interrupted" and closed["owner"] is None and "closed" in closed["error"]
        assert not process_file.exists()
        assert reopened.snapshot()["candidates"] == []
        assert_contract(reopened)
    finally:
        reopened.close()


# ------------------------------------------------------------ review/publish


def test_rating_and_note_never_change_review(workspace):
    studio, _, _ = workspace
    first = takes_of(studio, run(studio, request(studio))["id"])[0]
    rated = studio.rate({"candidate_id": first["id"], "rating": 4, "note": " Warm, a bit slow. "})["candidate"]
    assert rated["rating"] == 4 and rated["note"] == "Warm, a bit slow." and rated["status"] == "pending"
    assert studio.rate({"candidate_id": first["id"], "rating": None})["candidate"]["note"] == "Warm, a bit slow."
    for bad in ({"rating": 6}, {"rating": True}, {"note": "x" * 501}, {}):
        with pytest.raises(ValueError):
            studio.rate({"candidate_id": first["id"], **bad})
    with pytest.raises(ValueError, match="Only kept"):
        studio.publish({"candidate_ids": [first["id"]]})
    rejected = studio.review({"candidate_ids": [first["id"]], "status": "rejected"})["candidates"][0]
    assert rejected["rejected_by"] == "user"
    assert studio.review({"candidate_ids": [first["id"]], "status": "kept"})["candidates"][0]["rejected_by"] is None


def test_select_keep_publish_and_unpublish_preserves_other_audio(workspace):
    studio, _, _ = workspace
    studio.assets_dir.mkdir()
    unrelated = studio.assets_dir / "lights_on_1.wav"
    unrelated.write_bytes(tone_wav())
    before = unrelated.read_bytes()
    one, two = takes_of(studio, run(studio, request(studio))["id"])
    studio.review({"candidate_ids": [one["id"]], "status": "kept"})
    studio.review({"candidate_ids": [two["id"]], "status": "rejected"})
    studio.publish({"candidate_ids": [one["id"]]})
    published = studio.assets_dir / f"lights_on_studio_{one['id']}.wav"
    assert published.read_bytes() == studio.audio_path(one["id"]).read_bytes()
    assert len(list(studio.assets_dir.glob("*.wav"))) == 2 and unrelated.read_bytes() == before
    with pytest.raises(ValueError, match="Remove"):
        studio.review({"candidate_ids": [one["id"]], "status": "rejected"})
    studio.unpublish(one["id"])
    assert list(studio.assets_dir.glob("*.wav")) == [unrelated]
    assert (studio.directory / "unpublished" / published.name).exists()
    assert studio.audio_path(one["id"]).exists() and studio.audio_path(two["id"]).exists()


def test_published_file_modified_elsewhere_is_not_removed(workspace):
    studio, _, _ = workspace
    first = takes_of(studio, run(studio, request(studio))["id"])[0]
    studio.review({"candidate_ids": [first["id"]], "status": "kept"})
    studio.publish({"candidate_ids": [first["id"]]})
    path = next(studio.assets_dir.glob("*.wav"))
    path.write_bytes(b"external change")
    with pytest.raises(ValueError, match="changed outside"):
        studio.unpublish(first["id"])
    assert path.read_bytes() == b"external change"
    assert take(studio, first["id"])["published"]


def test_cli_library_publication_preserves_reviewed_studio_takes(tmp_path):
    source = tmp_path / "welcome/one.wav"
    source.parent.mkdir()
    source.write_bytes(tone_wav())
    reviewed = tmp_path / "welcome_studio_abc.wav"
    reviewed.write_bytes(tone_wav())
    publish_asset_library(tmp_path, prefixes={"welcome"})
    assert reviewed.exists()


def test_publication_failure_restores_files_and_reviews(workspace, monkeypatch):
    import ha_voice.response_studio as module

    studio, _, _ = workspace
    ids = [c["id"] for c in takes_of(studio, run(studio, request(studio))["id"])]
    studio.review({"candidate_ids": ids, "status": "kept"})
    copy, calls = module._atomic_copy, []

    def failing_copy(source, destination):
        calls.append(destination)
        if len(calls) == 2:
            raise OSError("Simulated full disk")
        copy(source, destination)

    monkeypatch.setattr(module, "_atomic_copy", failing_copy)
    with pytest.raises(OSError):
        studio.publish({"candidate_ids": ids})
    assert not list(studio.assets_dir.glob("*.wav"))
    assert all(not c["published"] and c["status"] == "kept" for c in studio.snapshot()["candidates"])


def test_unpublish_save_failure_restores_the_playback_file(workspace, monkeypatch):
    studio, _, _ = workspace
    first = takes_of(studio, run(studio, request(studio))["id"])[0]
    studio.review({"candidate_ids": [first["id"]], "status": "kept"})
    studio.publish({"candidate_ids": [first["id"]]})
    published = next(studio.assets_dir.glob("*.wav"))
    content = published.read_bytes()

    def failing_save():
        raise OSError("Simulated full disk")

    monkeypatch.setattr(studio, "_save", failing_save)
    with pytest.raises(OSError):
        studio.unpublish(first["id"])
    monkeypatch.undo()
    assert published.read_bytes() == content
    assert take(studio, first["id"])["published"]


def test_review_save_failure_preserves_previous_state(workspace, monkeypatch):
    studio, _, _ = workspace
    first = takes_of(studio, run(studio, request(studio))["id"])[0]
    persisted = studio.path.read_bytes()

    def failing_save():
        raise OSError("Simulated full disk")

    monkeypatch.setattr(studio, "_save", failing_save)
    with pytest.raises(OSError):
        studio.review({"candidate_ids": [first["id"]], "status": "kept"})
    monkeypatch.undo()
    assert take(studio, first["id"])["status"] == "pending"
    assert studio.path.read_bytes() == persisted


# ---------------------------------------------------------------- migration


def write_v1_workspace(directory, assets):
    """A version 1 (OmniVoice) workspace with a published, a rejected and a running job."""
    directory.mkdir(parents=True)
    ids = [uuid4().hex for _ in range(8)]
    phrase, reference, job, running, kept, rejected = ids[:6]
    settings = {"speed": 1.0, "guidance_scale": 2.0, "inference_steps": 32, "language": "English",
                "instruct": "", "duration": None, "denoise": True, "preprocess_prompt": True,
                "postprocess_output": True, "reference_text": "Hello there."}
    ref = {"id": reference, "seconds": 2.0, "sample_rate": 24000, "created_at": "2026-01-01T00:00:00+00:00"}
    (directory / "references").mkdir()
    (directory / "references" / f"{reference}.wav").write_bytes(reference_wav())
    (directory / "candidates").mkdir()
    assets.mkdir()
    published = assets / f"lights_on_studio_{kept}.wav"
    for candidate in (kept, rejected):
        (directory / "candidates" / f"{candidate}.wav").write_bytes(tone_wav())
    published.write_bytes(tone_wav())
    entry = {"phrase_id": phrase, "group": "lights_on", "prefix": "lights_on", "text": "Done.", "replaces": None}
    base = {"settings": settings, "reference": ref, "batch_size": 4, "error": "", "cancel_requested": False,
            "created_at": "2026-01-01T00:00:00+00:00"}
    candidate = {**entry, "job_id": job, "created_at": "2026-01-01T00:00:00+00:00", "settings": settings,
                 "reference_id": reference, "seconds": .5}
    data = {
        "version": 1, "settings": settings, "reference": ref,
        "phrases": [{"id": phrase, "group": "lights_on", "text": "Done.", "archived": False}],
        "jobs": [
            {**base, "id": job, "request_id": ids[6], "entries": [entry, entry], "status": "completed",
             "completed": 2, "total": 2, "finished_at": "2026-01-01T00:00:00+00:00"},
            {**base, "id": running, "request_id": ids[7], "entries": [entry], "status": "running",
             "completed": 0, "total": 1},
        ],
        "candidates": [
            {**candidate, "id": kept, "status": "kept", "published": True, "published_file": published.name,
             "published_sha256": hashlib.sha256(published.read_bytes()).hexdigest()},
            {**candidate, "id": rejected, "status": "rejected", "published": False, "replacement_id": None},
        ],
    }
    (directory / "workspace.json").write_text(json.dumps(data), encoding="utf-8")
    return data


def test_migration_from_v1_keeps_takes_publication_and_reviews(tmp_path):
    directory, assets = tmp_path / "response-studio", tmp_path / "assets"
    old = write_v1_workspace(directory, assets)
    original = (directory / "workspace.json").read_bytes()
    published = next(assets.glob("*.wav"))
    published_bytes = published.read_bytes()
    studio = make_studio(tmp_path)
    backup = directory / "workspace.v1.backup.json"
    try:
        assert backup.read_bytes() == original
        state = studio.snapshot()
        assert_contract(studio)
        assert state["references"][0]["name"] == "Reference 1"
        assert state["references"][0]["transcript"] == "Hello there."
        assert state["controls"]["reference_ids"] == [old["reference"]["id"]]
        assert state["omnivoice_settings"] == old["settings"]
        done, interrupted = state["jobs"]
        assert done["backend"] == "omnivoice" and done["controls"] == old["settings"]
        assert interrupted["status"] == "interrupted" and interrupted["owner"] is None
        kept, rejected = state["candidates"]
        assert kept["reference_id"] == old["reference"]["id"] and kept["check_state"] == "skipped"
        assert kept["published"] and rejected["rejected_by"] == "user"
        assert published.read_bytes() == published_bytes
        with pytest.raises(ValueError, match="OmniVoice"):
            studio.generate(request(studio, retry_job_id=interrupted["id"]))
        with pytest.raises(ValueError, match="OmniVoice"):
            studio.generate(request(studio, like_candidate_id=kept["id"]))
        studio.unpublish(kept["id"])
        assert not published.exists()
        studio.review({"candidate_ids": [kept["id"]], "status": "kept"})
        studio.publish({"candidate_ids": [kept["id"]]})
        assert published.read_bytes() == published_bytes
    finally:
        studio.close()
    # The backup is written once: a later migration never replaces it.
    backup.write_text("earlier backup", encoding="utf-8")
    (directory / "workspace.json").write_bytes(original)
    make_studio(tmp_path).close()
    assert backup.read_text(encoding="utf-8") == "earlier backup"


def test_unknown_workspace_version_is_refused_without_writing(tmp_path):
    directory = tmp_path / "response-studio"
    directory.mkdir()
    (directory / "workspace.json").write_text('{"version": 3, "jobs": []}', encoding="utf-8")
    before = (directory / "workspace.json").read_bytes()
    with pytest.raises(ValueError, match="Unsupported"):
        make_studio(tmp_path)
    assert (directory / "workspace.json").read_bytes() == before
    assert not (directory / "workspace.v1.backup.json").exists()


def test_busy_workspace_times_out_with_a_clear_message(workspace):
    studio, _, _ = workspace
    other = WorkspaceLock(studio.directory / "workspace.lock")
    held = threading.Event()

    def hold():
        with other:
            held.set()
            time.sleep(1.0)

    holder = threading.Thread(target=hold)
    holder.start()
    assert held.wait(5)
    studio.lock.timeout = .2
    try:
        with pytest.raises(ValueError, match=BUSY_MESSAGE):
            studio.save_phrase({"group": "bye", "text": "またね。"})
    finally:
        holder.join()
        other.close()
        studio.lock.timeout = 10

from functools import partial
from http.client import HTTPConnection
from io import BytesIO
import json
from pathlib import Path
import threading
from uuid import uuid4
import wave

import av
import numpy as np
import pytest

from ha_voice import studio_server
from ha_voice.config import load_config
from ha_voice.response_studio import ResponseStudio
from ha_voice.studio_server import StudioServer
from response_contract import assert_workspace
from test_response_studio import FakeChecker, FakeGenerator, controls, reference_wav


@pytest.fixture
def server(tmp_path, monkeypatch):
    # Fake generator and checker: no Space call and no model can be loaded.
    monkeypatch.setattr(studio_server, "ResponseStudio", partial(
        ResponseStudio, generator_factory=lambda: FakeGenerator(tmp_path),
        checker_factory=FakeChecker().factory, heartbeat_seconds=.2, poll_seconds=.05))
    config = load_config(Path(__file__).resolve().parents[1] / "commands.toml")
    instance = StudioServer(("127.0.0.1", 0), config, tmp_path / "recordings")
    worker = threading.Thread(target=instance.serve_forever, daemon=True)
    worker.start()
    yield instance
    instance.shutdown()
    instance.server_close()
    worker.join(timeout=5)


def request(server, action, payload=None, *, headers=None, method=None):
    body = payload if isinstance(payload, bytes) else json.dumps(payload) if payload is not None else None
    defaults = {"X-Voice-IO": "response-studio", "Content-Type": "application/json"}
    defaults.update(headers or {})
    connection = HTTPConnection(*server.server_address, timeout=10)
    try:
        connection.request(method or ("GET" if body is None else "POST"), action, body, defaults)
        response = connection.getresponse()
        raw = response.read()
        content = json.loads(raw) if response.getheader("Content-Type", "").startswith("application/json") else raw
        return response.status, content, dict(response.getheaders())
    finally:
        connection.close()


def state(server):
    status, body, _ = request(server, "/api/responses/state")
    assert status == 200
    assert_workspace(body, snapshot=True)
    return body


@pytest.mark.parametrize("path", ["/responses", "/responses.js", "/responses.css"])
def test_static_response_page(server, path):
    status, body, headers = request(server, path)
    assert status == 200 and body
    assert "script-src 'self'" in headers["Content-Security-Policy"]


@pytest.mark.parametrize("headers", [
    {"Host": "evil.example"}, {"Origin": "https://evil.example"},
    {"Host": "[invalid"}, {"Origin": "http://[invalid"}, {"Origin": "null"},
])
def test_cross_origin_requests_cannot_read_private_workspace(server, headers):
    status, _, _ = request(server, "/api/responses/state", headers=headers)
    assert status == 403
    assert server._responses is None


def test_writes_require_explicit_header(server):
    status, _, _ = request(server, "/api/responses/phrases", {"group": "start", "text": "はい。"},
                           headers={"X-Voice-IO": ""})
    assert status == 403
    assert server._responses is None


def test_workspace_is_created_lazily(server):
    assert not server.response_dir.exists()
    assert request(server, "/api/responses/missing")[0] == 404
    assert server.response_dir.exists()
    assert state(server)["phrases"] == []


@pytest.mark.parametrize("payload,headers", [([], {}), (b"{invalid", {}),
    ({}, {"Content-Type": "text/plain"}), (b"{}", {"Content-Length": "70000"})])
def test_invalid_payloads_are_rejected(server, payload, headers):
    assert request(server, "/api/responses/phrases", payload, headers=headers)[0] == 400


@pytest.mark.parametrize("method,path,payload", [
    ("GET", "/api/responses/reference", None),
    ("POST", "/api/responses/reference", reference_wav()),
    ("POST", "/api/responses/settings", {"settings": {}}),
    ("POST", "/api/responses/unknown", {}),
], ids=["get-reference", "post-reference", "settings", "unknown"])
def test_removed_routes_are_gone(server, method, path, payload):
    status, body, _ = request(server, path, payload, method=method)
    assert status == 404 and body["error"]


def test_audio_upload_limit(server):
    status, body, _ = request(server, "/api/responses/reference-audio", b"RIFF",
                              headers={"Content-Length": str(10 * 1024 * 1024 + 1)})
    assert status == 400 and "too large" in body["error"]


def test_http_references_lines_generate_review_publish(server):
    initial = state(server)
    assert initial["checker_status"]["state"] == "idle" and initial["busy"] is False
    status, uploaded, _ = request(server, "/api/responses/reference-audio", reference_wav(),
                                  headers={"Content-Type": "application/octet-stream"})
    assert status == 200 and uploaded["ok"]
    reference = uploaded["reference"]
    assert reference["transcript"] == "" and reference["name"] == "Reference 1"
    status, audio, headers = request(server, f"/api/responses/reference-audio/{reference['id']}")
    assert status == 200 and audio.startswith(b"RIFF") and headers["Content-Type"] == "audio/wav"
    status, edited, _ = request(server, "/api/responses/references",
                                {"id": reference["id"], "transcript": "これはテスト用の参照音声です。"})
    assert status == 200 and edited["reference"]["transcript"] == "これはテスト用の参照音声です。"
    status, saved, _ = request(server, "/api/responses/controls",
                               {"controls": controls(reference_ids=[reference["id"]], takes=2)})
    assert status == 200 and saved["controls"]["takes"] == 2
    assert request(server, "/api/responses/controls", {"controls": controls(top_k=0)})[0] == 400
    status, phrase, _ = request(server, "/api/responses/phrases", {"group": "lights_on", "text": "[優しく]つけますね。"})
    assert status == 200 and phrase["ok"] and phrase["unknown_tags"] == []
    phrase_id = phrase["phrase"]["id"]
    assert request(server, "/api/responses/archive", {"id": phrase_id, "archived": False})[1]["ok"]
    payload = {"request_id": uuid4().hex, "consent_to_upload": True, "save_controls": True,
               "controls": controls(reference_ids=[reference["id"]], caption="明るい声", takes=2),
               "phrase_ids": [phrase_id]}
    status, generated, _ = request(server, "/api/responses/generate", payload)
    assert status == 202 and generated["ok"] and generated["job"]["total"] == 2
    studio = server.response_workspace()
    job = studio.wait(generated["job"]["id"], timeout=20)
    assert job["status"] == "completed"
    assert request(server, "/api/responses/generate", payload)[1]["job"]["id"] == job["id"]
    current = state(server)
    assert current["controls"]["caption"] == "明るい声"
    status, body, headers = request(server, f"/api/responses/state?since={current['revision']}")
    if status == 200:  # checker or process changes are still being announced
        studio._volatile_changed = 0
        status, body, headers = request(server, f"/api/responses/state?since={current['revision']}")
    assert status == 204 and body == b"" and "Content-Length" not in headers
    assert request(server, f"/api/responses/state?since={current['revision'] - 1}")[0] == 200
    assert request(server, "/api/responses/state?since=abc")[0] == 400
    candidates = [c for c in current["candidates"] if c["job_id"] == job["id"]]
    assert {c["check_state"] for c in candidates} == {"done"}
    chosen = candidates[0]["id"]
    status, body, headers = request(server, candidates[0]["audio_url"])
    assert status == 200 and body.startswith(b"RIFF") and headers["Content-Type"] == "audio/wav"
    status, rated, _ = request(server, "/api/responses/rate", {"candidate_id": chosen, "rating": 5, "note": "Warm."})
    assert status == 200 and rated["candidate"]["rating"] == 5
    status, rechecked, _ = request(server, "/api/responses/recheck", {"candidate_ids": [chosen]})
    assert status == 200 and rechecked["candidates"][0]["check_state"] == "queued"
    status, checker, _ = request(server, "/api/responses/checker", {"device": "cuda"})
    assert status == 200 and checker["checker"] == {"device": "cuda"}
    assert request(server, "/api/responses/checker", {"device": "gpu"})[0] == 400
    assert request(server, "/api/responses/review", {"candidate_ids": [chosen], "status": "kept"})[0] == 200
    status, published, _ = request(server, "/api/responses/publish", {"candidate_ids": [chosen]})
    assert status == 200 and published["ok"] and not published["listener_updated"]
    assert len(list(server.assets_dir.glob("*.wav"))) == 1
    assert request(server, "/api/responses/unpublish", {"id": chosen})[0] == 200
    assert not list(server.assets_dir.glob("*.wav"))
    assert studio.audio_path(chosen).exists()
    like = {"request_id": uuid4().hex, "consent_to_upload": True, "like_candidate_id": chosen, "takes": 1}
    status, varied, _ = request(server, "/api/responses/generate", like)
    assert status == 202 and varied["job"]["controls"]["seed"] == -1
    status, cancelled, _ = request(server, "/api/responses/cancel", {"job_id": varied["job"]["id"]})
    assert status == 200 and cancelled["ok"] and cancelled["job"]["id"] == varied["job"]["id"]
    studio.wait(varied["job"]["id"], timeout=20)
    assert request(server, "/api/responses/audio/../secret")[0] == 400
    assert request(server, f"/api/responses/audio/{uuid4().hex}")[0] == 400
    assert request(server, "/api/responses/generate", {**payload, "request_id": uuid4().hex,
                                                       "consent_to_upload": False})[0] == 400
    state(server)


def test_http_generate_with_captions_per_group(server):
    lines = {}
    for group, text in (("welcome", "おかえりなさい。"), ("bye", "いってらっしゃい。")):
        status, phrase, _ = request(server, "/api/responses/phrases", {"group": group, "text": text})
        assert status == 200
        lines[group] = phrase["phrase"]["id"]
    payload = {"request_id": uuid4().hex, "consent_to_upload": True, "controls": controls(caption="既定"),
               "phrase_ids": list(lines.values()), "group_captions": {"welcome": "明るい声"},
               "line_captions": {lines["bye"]: ""}}
    for change in ({"group_captions": {"morning": "x"}}, {"group_captions": {"welcome": "[x]"}},
                   {"line_captions": {"bad": "x"}}, {"keep_captions": True}):
        assert request(server, "/api/responses/generate", {**payload, **change,
                                                           "request_id": uuid4().hex})[0] == 400, change
    status, generated, _ = request(server, "/api/responses/generate", payload)
    assert status == 202 and generated["job"]["controls"]["captions"] == ["明るい声", ""]
    job = server.response_workspace().wait(generated["job"]["id"], timeout=20)
    assert job["status"] == "completed"
    current = state(server)
    takes = [c for c in current["candidates"] if c["job_id"] == job["id"]]
    assert [t["settings"]["caption"] for t in takes] == ["明るい声", ""]
    stored = next(j for j in current["jobs"] if j["id"] == job["id"])
    assert stored["controls"]["caption"] == "既定" and stored["controls"]["captions"] == ["明るい声", ""]
    # Studio's buttons send no controls: each take keeps its caption.
    status, retried, _ = request(server, "/api/responses/generate", {
        "request_id": uuid4().hex, "consent_to_upload": True, "candidate_ids": [t["id"] for t in takes]})
    assert status == 202 and retried["job"]["controls"]["captions"] == ["明るい声", ""]
    server.response_workspace().wait(retried["job"]["id"], timeout=20)
    assert "controls.captions" in (Path(studio_server.__file__).parent / "studio" / "responses.js").read_text(
        encoding="utf-8")
    state(server)


@pytest.mark.parametrize("container_format,codec", [("wav", "pcm_f32le"), ("mp3", "libmp3lame"), ("mp4", "aac")])
def test_upload_converts_before_preview_and_failed_upload_changes_nothing(server, container_format, codec):
    output = BytesIO()
    with av.open(output, "w", format=container_format) as container:
        stream = container.add_stream(codec, rate=48000)
        stream.layout = "stereo"
        frame = av.AudioFrame.from_ndarray(np.full((2, 96000), .1, dtype=np.float32), format="fltp", layout="stereo")
        frame.sample_rate = 48000
        for packet in [*stream.encode(frame), *stream.encode(None)]:
            container.mux(packet)
    status, result, _ = request(server, "/api/responses/reference-audio", output.getvalue(),
                                headers={"Content-Type": "application/octet-stream"})
    assert status == 200
    reference = result["reference"]
    assert reference["sample_rate"] == 24000
    preview = request(server, f"/api/responses/reference-audio/{reference['id']}")[1]
    with wave.open(BytesIO(preview), "rb") as audio:
        assert audio.getsampwidth() == 2 and audio.getnchannels() == 1
        assert audio.getframerate() == 24000
        assert audio.getnframes() / 24000 == pytest.approx(2, abs=.08)
    assert request(server, "/api/responses/reference-audio", b"broken audio")[0] == 400
    assert state(server)["references"] == [{**reference, "audio_url": f"/api/responses/reference-audio/{reference['id']}"}]

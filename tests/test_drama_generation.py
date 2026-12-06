import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from ha_voice.drama_generation import (
    DramaReference,
    DramaSettings,
    HuggingFaceDramaGenerator,
    max_lines_per_call,
)
from ha_voice.voice_generation import GeneratedBatch, VoiceGenerationError

ROOT = Path(__file__).parents[1]


class FakeClient:
    def __init__(self, result=None, errors=()):
        self.result = result
        self.errors = list(errors)
        self.calls = []

    def predict(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        if self.errors:
            raise self.errors.pop(0)
        return self.result


def _wav(path: Path) -> Path:
    path.write_bytes(b"RIFF")
    return path


def _generator(client, **kwargs):
    return HuggingFaceDramaGenerator(
        client=client, file_wrapper=lambda path: {"upload": path}, sleep=lambda _: None, **kwargs,
    )


def _done(files, count=None):
    return files, {"schema_version": 1, "status": "done", "count": count or len(files), "items": []}


def test_batch_sends_texts_settings_and_padded_reference_slots(tmp_path):
    out = [_wav(tmp_path / "a.wav"), _wav(tmp_path / "b.wav")]
    client = FakeClient(_done([str(out[0]), {"path": str(out[1])}]))
    reference = _wav(tmp_path / "ref.wav")
    result = _generator(client).generate_batch(
        texts=[" 一。 ", "二。"],
        references=[DramaReference(reference, " 書き起こし ")],
        settings=DramaSettings(caption=" 優しく ", temperature=0.8, top_p=0.95, top_k=40,
                               max_frames=256, seed=5),
        consent_to_upload=True,
    )
    args, kwargs = client.calls[0]
    assert kwargs == {"api_name": "/synthesize_batch"}
    assert args == (
        ["一。", "二。"], "優しく", 0.8, 0.95, 40, 256, 5,
        {"upload": str(reference.resolve())}, "書き起こし", None, "", None, "",
    )
    assert result.audio_paths == tuple(out)


def test_quiet_ending_is_sent_only_to_turn_it_off(tmp_path):
    client = FakeClient(_done([str(_wav(tmp_path / "a.wav"))]))
    _generator(client).generate_batch(texts=["一"])
    assert len(client.calls[0][0]) == 13  # the Space's default, which is on
    _generator(client).generate_batch(texts=["一"], quiet_ending=False)
    assert client.calls[1][0][13:] == (False,)


def test_references_require_consent_and_transcripts(tmp_path):
    reference = _wav(tmp_path / "ref.wav")
    generator = _generator(FakeClient())
    with pytest.raises(ValueError, match="consent"):
        generator.generate_batch(texts=["一"], references=[DramaReference(reference, "t")])
    with pytest.raises(ValueError, match="transcript"):
        generator.generate_batch(
            texts=["一"], references=[DramaReference(reference, " ")], consent_to_upload=True,
        )
    with pytest.raises(ValueError, match="at most 3"):
        generator.generate_batch(
            texts=["一"], references=[DramaReference(reference, "t")] * 4, consent_to_upload=True,
        )


def test_caption_only_generation_needs_no_upload_consent(tmp_path):
    client = FakeClient(_done([str(_wav(tmp_path / "a.wav"))]))
    _generator(client).generate_batch(texts=["一"], settings=DramaSettings(caption="落ち着いた声"))
    assert client.calls[0][0][7:] == (None, "", None, "", None, "")


@pytest.mark.parametrize("settings", [
    DramaSettings(temperature=0), DramaSettings(top_p=0), DramaSettings(top_k=0),
    DramaSettings(max_frames=1025), DramaSettings(seed=-2), DramaSettings(caption="x" * 301),
])
def test_out_of_range_settings_are_rejected_before_upload(settings):
    client = FakeClient()
    with pytest.raises(ValueError):
        _generator(client).generate_batch(texts=["一"], settings=settings)
    assert client.calls == []


def test_incomplete_batch_is_rejected(tmp_path):
    client = FakeClient(_done([str(_wav(tmp_path / "a.wav"))], count=2))
    with pytest.raises(VoiceGenerationError, match="incomplete"):
        _generator(client).generate_batch(texts=["一", "二"])


def test_transient_failures_are_retried_once(tmp_path):
    client = FakeClient(_done([str(_wav(tmp_path / "a.wav"))]),
                        errors=[RuntimeError("No GPU was available")])
    _generator(client).generate_batch(texts=["一"])
    assert len(client.calls) == 2
    client = FakeClient(errors=[RuntimeError("bad input")])
    with pytest.raises(VoiceGenerationError, match="bad input"):
        _generator(client).generate_batch(texts=["一"])


def test_cli_downloads_candidates_with_report(tmp_path, monkeypatch, capsys):
    import ha_voice.cli as cli

    captured = {}
    sources = [_wav(tmp_path / "x.wav"), _wav(tmp_path / "y.wav")]

    class FakeGenerator:
        def __init__(self, **kwargs):
            captured["init"] = kwargs

        def generate_batch(self, **kwargs):
            captured["batch"] = kwargs
            return GeneratedBatch(tuple(sources), {"count": 2, "items": [
                {"index": 0, "finish_reason": "eos"}, {"index": 1, "finish_reason": "length"},
            ]})

    monkeypatch.setattr(cli, "HuggingFaceDramaGenerator", FakeGenerator)
    lines = tmp_path / "lines.txt"
    lines.write_text("﻿一。\n\n二。\n", encoding="utf-8")
    out = tmp_path / "out"
    cli.main([
        "--config", str(ROOT / "commands.toml"), "drama-generate", "--text-file", str(lines),
        "--output-dir", str(out), "--reference", str(tmp_path / "r.wav"),
        "--reference-text", "書き起こし", "--seed", "3", "--confirm-upload",
    ])
    batch = captured["batch"]
    assert batch["texts"] == ["一。", "二。"]
    assert batch["references"] == [DramaReference((tmp_path / "r.wav").resolve(), "書き起こし")]
    assert batch["settings"].seed == 3 and batch["consent_to_upload"] is True
    assert batch["quiet_ending"] is True
    report = json.loads(next(out.glob("*.json")).read_text(encoding="utf-8"))
    assert report["settings"]["quiet_ending"] is True
    assert [f["text"] for f in report["files"]] == ["一。", "二。"]
    assert len(list(out.glob("*.wav"))) == 2
    assert "line(s) [2] hit --max-frames" in capsys.readouterr().out


def test_cli_requires_paired_transcripts_and_consent(tmp_path):
    import ha_voice.cli as cli

    base = ["--config", str(ROOT / "commands.toml"), "drama-generate", "--text", "一",
            "--output-dir", str(tmp_path), "--reference", str(tmp_path / "r.wav")]
    with pytest.raises(SystemExit, match="reference-text"):
        cli.main(base)
    with pytest.raises(SystemExit, match="confirm-upload"):
        cli.main(base + ["--reference-text", "t"])


def test_transient_connection_failures_are_retried(monkeypatch):
    import ha_voice.drama_generation as drama

    attempts = []

    def factory(space_id, token):
        attempts.append(space_id)
        if len(attempts) == 1:
            raise ConnectionError("An existing connection was forcibly closed by the remote host")
        return FakeClient()

    monkeypatch.setattr(drama, "_gradio_components", lambda: (factory, lambda path: path))
    generator = HuggingFaceDramaGenerator(sleep=lambda _: None)
    assert isinstance(generator.client, FakeClient) and len(attempts) == 2


def test_inline_tags_are_parsed_and_unknown_ones_flagged():
    from ha_voice.drama_generation import inline_tags, known_tags, unknown_tags

    assert {"優しく", "含み笑い", "囁き"} <= known_tags()
    assert inline_tags("ふふ[含み笑い]、[優しく]きれいでしょ？") == ["含み笑い", "優しく"]
    assert unknown_tags("[優しく]ゆっくり[やさしく]してね。") == ["やさしく"]


@pytest.mark.parametrize("text, message", [
    ("[優しく", "unclosed"),
    ("優しく]ね", "unmatched"),
    ("[[優しく]]ね", "nested"),
    ("[優しく] [囁き]", "only inline tags"),
])
def test_malformed_inline_tags_are_rejected_before_upload(text, message):
    client = FakeClient()
    with pytest.raises(ValueError, match=message):
        _generator(client).generate_batch(texts=[text])
    assert client.calls == []


def test_caption_cannot_contain_brackets():
    with pytest.raises(ValueError, match="square brackets"):
        _generator(FakeClient()).generate_batch(
            texts=["一"], settings=DramaSettings(caption="[優しく]穏やかな声"),
        )


def test_lines_may_carry_their_own_caption(tmp_path):
    out = [str(_wav(tmp_path / f"{name}.wav")) for name in "abc"]
    client = FakeClient(_done(out))
    _generator(client).generate_batch(
        texts=["一", "二", "三"], settings=DramaSettings(caption="優しく"),
        captions=[None, " 元気に ", ""],
    )
    args = client.calls[0][0]
    # A line without its own caption stays a plain string and uses the shared one.
    assert args[0] == ["一", {"text": "二", "caption": "元気に"}, {"text": "三", "caption": ""}]
    assert args[1] == "優しく"


@pytest.mark.parametrize("captions, message", [
    (["a"], "one entry per text"),
    ("ab", "one entry per text"),
    ([None, "[優しく]"], "caption of line 2 cannot contain square brackets"),
    (["x" * 301, None], "caption of line 1 is limited"),
    ([3, None], "caption of line 1 must be text"),
])
def test_malformed_line_captions_are_rejected_before_upload(captions, message):
    client = FakeClient()
    with pytest.raises(ValueError, match=message):
        _generator(client).generate_batch(texts=["一", "二"], captions=captions)
    assert client.calls == []


def test_line_captions_count_towards_the_space_budget_as_the_space_counts_them():
    spec = importlib.util.spec_from_file_location(
        "drama_space_batch_api_budget", ROOT / "deploy/huggingface/drama3-japanese/batch_api.py"
    )
    api = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(api)
    texts, transcripts, seconds = ["あ" * 20] * 16, ["t" * 100], 20.0
    outcomes = set()
    for position in (0, 5, 13, 15):
        captions = [None] * 16
        captions[position] = "c" * 300
        sent = ["shared" if own is None else own for own in captions]
        expected = 0
        for size in range(1, 17):
            try:
                api.gpu_seconds(texts[:size], 1024, transcripts, seconds, captions=sent[:size])
            except ValueError:
                continue
            expected = size
        assert max_lines_per_call(
            texts, 1024, transcripts, seconds, caption=" shared ", captions=captions
        ) == expected
        outcomes.add(expected)
    # The long caption costs only once the group reaches its line.
    assert outcomes == {12, 13, 15}
    with pytest.raises(ValueError, match="one entry per text"):
        max_lines_per_call(texts, 512, captions=["a"])


def test_three_references_fill_every_slot_in_order(tmp_path):
    client = FakeClient(_done([str(_wav(tmp_path / "a.wav"))]))
    refs = [DramaReference(_wav(tmp_path / f"r{i}.wav"), f"t{i}") for i in range(1, 4)]
    _generator(client).generate_batch(texts=["一"], references=refs, consent_to_upload=True)
    slots = client.calls[0][0][7:]
    assert slots == tuple(
        value for i in range(1, 4)
        for value in ({"upload": str((tmp_path / f"r{i}.wav").resolve())}, f"t{i}")
    )


def test_cli_lists_tags_and_warns_about_unknown_ones(tmp_path, monkeypatch, capsys):
    import ha_voice.cli as cli

    cli.main(["--config", str(ROOT / "commands.toml"), "drama-generate", "--list-tags"])
    assert "[優しく]" in capsys.readouterr().out.splitlines()

    source = _wav(tmp_path / "x.wav")

    class FakeGenerator:
        def __init__(self, **kwargs):
            pass

        def generate_batch(self, **kwargs):
            return GeneratedBatch((source,), {"count": 1, "items": [
                {"index": 0, "seed": 42, "finish_reason": "eos"}]})

    monkeypatch.setattr(cli, "HuggingFaceDramaGenerator", FakeGenerator)
    out = tmp_path / "out"
    cli.main([
        "--config", str(ROOT / "commands.toml"), "drama-generate", "--text", "[やさしく]一。",
        "--output-dir", str(out), "--caption", "落ち着いた声", "--reference", str(tmp_path / "r.wav"),
        "--reference-text", "書き起こし", "--confirm-upload",
    ])
    assert "undocumented tag(s) [やさしく]" in capsys.readouterr().out
    report = json.loads(next(out.glob("*.json")).read_text(encoding="utf-8"))
    assert report["settings"]["caption"] == "落ち着いた声"
    assert report["references"] == [{"audio": str((tmp_path / "r.wav").resolve()), "transcript": "書き起こし"}]
    assert report["files"][0]["seed"] == 42


def _remote_client(names):
    files = [{"path": f"/tmp/{name}", "url": f"https://space.example/file={name}"} for name in names]
    client = FakeClient(_done(files))
    client.src = "https://space.example/"
    client.headers, client.cookies = {"x-test": "1"}, {}
    return client


def test_remote_outputs_are_downloaded_in_input_order(monkeypatch):
    httpx = pytest.importorskip("httpx")
    seen = []

    def serve(request):
        seen.append((str(request.url), request.headers["x-test"]))
        return httpx.Response(200, content=request.url.path.encode())

    monkeypatch.setattr(
        "ha_voice.drama_generation._http_client",
        lambda client: httpx.Client(transport=httpx.MockTransport(serve), headers=client.headers),
    )
    names = [f"{index}.wav" for index in range(20)]
    result = _generator(_remote_client(names)).generate_batch(texts=["一。"] * 20)
    assert [path.read_bytes() for path in result.audio_paths] == [
        f"/file={name}".encode() for name in names
    ]
    assert sorted(seen) == sorted((f"https://space.example/file={name}", "1") for name in names)


def test_remote_outputs_must_come_from_the_space_and_download_fully(monkeypatch):
    httpx = pytest.importorskip("httpx")
    client = _remote_client(["a.wav"])
    client.result[0][0]["url"] = "https://elsewhere.example/file=a.wav"
    with pytest.raises(VoiceGenerationError, match="outside its Space"):
        _generator(client).generate_batch(texts=["一。"])
    monkeypatch.setattr(
        "ha_voice.drama_generation._http_client",
        lambda client: httpx.Client(transport=httpx.MockTransport(lambda _: httpx.Response(404))),
    )
    with pytest.raises(VoiceGenerationError, match="Could not download"):
        _generator(_remote_client(["a.wav"])).generate_batch(texts=["一。"])

"""Test the Drama 3 Space batch core without loading a GPU model."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "drama_space_batch_api", ROOT / "deploy/huggingface/drama3-japanese/batch_api.py"
)
batch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(batch)

NO_REFS = [(None, ""), (None, ""), (None, "")]


def validate(texts=("こんにちは。",), caption="", temperature=1.0, top_p=0.9, top_k=30,
             max_frames=512, seed=-1, references=NO_REFS):
    return batch.validate_request(
        list(texts), caption, temperature, top_p, top_k, max_frames, seed, list(references),
    )


def test_validation_cleans_texts_and_drops_empty_reference_slots():
    texts, captions, pairs = validate(
        texts=[" 一。 ", "二。"], caption=" 優しく ",
        references=[("a.wav", " 書き起こし "), (None, ""), (None, None)],
    )
    assert texts == ["一。", "二。"]
    assert captions == ["優しく", "優しく"]
    assert pairs == [("a.wav", "書き起こし")]


def test_an_item_may_carry_its_own_caption():
    items = [
        "一。", {"text": " 二。 ", "caption": " 元気に "}, {"text": "三。", "caption": ""},
        {"text": "四。"}, {"text": "五。", "caption": None},
    ]
    texts, captions, _ = validate(texts=items, caption="優しく")
    assert texts == ["一。", "二。", "三。", "四。", "五。"]
    assert captions == ["優しく", "元気に", "", "優しく", "優しく"]
    assert items[1] == {"text": " 二。 ", "caption": " 元気に "}  # the request is not altered


@pytest.mark.parametrize("kwargs, message", [
    ({"texts": []}, "1–32"),
    ({"texts": ["x"] * 33}, "1–32"),
    ({"texts": ["  "]}, "non-empty"),
    ({"texts": ["x" * 301]}, "300"),
    ({"texts": ["x" * 300] * 17}, "4800"),
    ({"temperature": 0}, "temperature"),
    ({"top_p": 1.5}, "top_p"),
    ({"top_k": 2.5}, "top_k"),
    ({"max_frames": 1025}, "max_frames"),
    ({"seed": -2}, "seed"),
    ({"seed": True}, "seed"),
    ({"references": [("a.wav", "")]}, "transcript"),
    ({"references": [(None, "text")]}, "transcript"),
    ({"references": [("a.wav", "t")] * 4}, "at most 3"),
    ({"texts": ["<|speaker:1|> x"]}, "Speaker tags"),
    ({"caption": "[優しく]穏やか"}, "square brackets"),
    ({"texts": [{"text": "x", "caption": "[優しく]"}]}, "caption of item 1 cannot contain square"),
    ({"texts": ["x", {"text": "x", "caption": "c" * 301}]}, "caption of item 2 is limited"),
    ({"texts": [{"text": "x", "caption": 3}]}, "caption of item 1 must be a string"),
    ({"texts": [{"text": "x", "caption": "<|speaker:1|>"}]}, "Speaker tags"),
    ({"texts": [{"text": "x", "seed": 3}]}, "Item 1 may hold only"),
    ({"texts": [{"caption": "c"}]}, "non-empty"),
    ({"texts": [["x"]]}, "non-empty"),
])
def test_validation_rejects_unbounded_or_malformed_requests(kwargs, message):
    with pytest.raises(ValueError, match=message):
        validate(**kwargs)


def test_gpu_allocation_covers_every_line_running_to_the_frame_limit():
    one_round = batch.gpu_seconds(["a"] * 16, 512)
    assert batch.gpu_seconds(["a"], 512) < one_round < batch.gpu_seconds(["a"] * 17, 512)
    assert one_round < batch.gpu_seconds(["a"] * 16, 1024)
    # Long references leave room for fewer lines in a round, so more rounds.
    transcripts, seconds = ["t" * 100] * 3, 60.0
    assert batch.gpu_seconds(["a"] * 16, 512, transcripts, seconds) > one_round
    assert batch.gpu_seconds(["a"] * 32, 512) <= batch.MAX_GPU_SECONDS
    # Every line carries the caption, so a long one also costs rounds.
    assert batch.gpu_seconds(["a"] * 16, 512, caption="c" * 300) > one_round
    assert batch.gpu_seconds(["a"] * 16, 512, caption="   ") == one_round
    # The longest line with its own caption decides, not the request's caption.
    own = [""] * 15 + ["c" * 300]
    assert batch.gpu_seconds(["a"] * 16, 512, caption="unused", captions=own) == batch.gpu_seconds(
        ["a"] * 16, 512, caption="c" * 300
    )
    assert batch.gpu_seconds(["a" * 300] + ["a"] * 15, 300, captions=own) < batch.gpu_seconds(
        ["a" * 300] * 16, 300, caption="c" * 300
    )
    assert batch.gpu_seconds(["a"] * 16, 512, captions=[""] * 16) == one_round
    with pytest.raises(ValueError, match="send fewer lines or lower max_frames"):
        batch.gpu_seconds(["a"] * 32, 1024, transcripts, 90.0)


class Recorder:
    def __init__(self):
        self.encoded = []
        self.calls = []

    def encode(self, audio):
        self.encoded.append(audio)
        return f"tokens:{audio}"

    def synthesize(self, texts, captions, transcripts, tokens, temperature, top_p, top_k, frames, seeds):
        self.calls.append((texts, captions, transcripts, tokens, seeds))
        return [(np.full(4410 * len(text), 0.5), "eos", 3) for text in texts], {"steps": 3}


def test_batch_encodes_references_once_and_synthesizes_lines_together():
    recorder = Recorder()
    audio, metrics = batch.generate_batch(
        ["一", "二二"], ["cap", ""], 1.0, 0.9, 30, 512, 7, [("r1.wav", "t1"), ("r2.wav", "t2")],
        encode_reference=recorder.encode, synthesize=recorder.synthesize, sample_rate=44100,
    )
    assert recorder.encoded == ["r1.wav", "r2.wav"]
    assert recorder.calls == [
        (["一", "二二"], ["cap", ""], ["t1", "t2"], ["tokens:r1.wav", "tokens:r2.wav"], [7, 8])
    ]
    assert metrics["profile"] == {"steps": 3}
    assert [a.dtype for a in audio] == [np.dtype("<i2")] * 2
    assert audio[0][0] == round(0.5 * 32767)
    assert metrics["count"] == 2 and metrics["status"] == "done"
    assert metrics["sample_rate"] == 44100 and metrics["references"] == 2
    assert [item["audio_seconds"] for item in metrics["items"]] == [0.1, 0.2]
    assert metrics["items"][0]["caption"] == "cap"
    assert metrics["items"][1] == {
        "index": 1, "seed": 8, "caption": "", "finish_reason": "eos", "frames": 3,
        "audio_seconds": 0.2,
    }


def test_random_seed_is_drawn_once_for_the_batch():
    recorder = Recorder()
    _, metrics = batch.generate_batch(
        ["一", "二"], ["", ""], 1.0, 0.9, 30, 512, -1, [],
        encode_reference=recorder.encode, synthesize=recorder.synthesize,
        sample_rate=44100, draw_seed=lambda: batch.MAX_SEED,
    )
    assert metrics["base_seed"] == batch.MAX_SEED
    assert recorder.calls[0][4] == [batch.MAX_SEED, 0]


def test_invalid_model_audio_is_rejected():
    def silent(*_args):
        return [(np.array([]), "eos", 0)], {}

    with pytest.raises(RuntimeError, match="line 1"):
        batch.generate_batch(
            ["一"], [""], 1.0, 0.9, 30, 512, 0, [],
            encode_reference=lambda audio: audio, synthesize=silent, sample_rate=44100,
        )


def test_a_line_reports_how_it_ended():
    def ended(*_args):
        ending = {"first_eos_frame": 2, "tail_db": -45.5}
        return [(np.zeros(4410), "eos", 4, ending)], {}

    _, metrics = batch.generate_batch(
        ["一"], [""], 1.0, 0.9, 30, 512, 0, [],
        encode_reference=lambda audio: audio, synthesize=ended, sample_rate=44100,
    )
    assert metrics["items"][0]["first_eos_frame"] == 2
    assert metrics["items"][0]["tail_db"] == -45.5
    assert metrics["items"][0]["frames"] == 4

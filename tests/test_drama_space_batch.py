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
    texts, caption, pairs = validate(
        texts=[" 一。 ", "二。"], caption=" 優しく ",
        references=[("a.wav", " 書き起こし "), (None, ""), (None, None)],
    )
    assert texts == ["一。", "二。"]
    assert caption == "優しく"
    assert pairs == [("a.wav", "書き起こし")]


@pytest.mark.parametrize("kwargs, message", [
    ({"texts": []}, "1–8"),
    ({"texts": ["x"] * 9}, "1–8"),
    ({"texts": ["  "]}, "non-empty"),
    ({"texts": ["x" * 301]}, "300"),
    ({"texts": ["x" * 300] * 5}, "1200"),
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
])
def test_validation_rejects_unbounded_or_malformed_requests(kwargs, message):
    with pytest.raises(ValueError, match=message):
        validate(**kwargs)


def test_gpu_allocation_scales_with_lines_and_is_capped():
    assert batch.gpu_seconds(["a"]) == 26
    assert batch.gpu_seconds(["a"] * 8) == 68
    assert batch.gpu_seconds(["a"] * 100) == 120


class Recorder:
    def __init__(self):
        self.encoded = []
        self.calls = []

    def encode(self, audio):
        self.encoded.append(audio)
        return f"tokens:{audio}"

    def synthesize(self, text, caption, transcripts, tokens, temperature, top_p, top_k, frames, seed):
        self.calls.append((text, caption, transcripts, tokens, seed))
        return np.full(4410 * len(text), 0.5), "eos", 3


def test_batch_encodes_references_once_and_seeds_each_line():
    recorder = Recorder()
    audio, metrics = batch.generate_batch(
        ["一", "二二"], "cap", 1.0, 0.9, 30, 512, 7, [("r1.wav", "t1"), ("r2.wav", "t2")],
        encode_reference=recorder.encode, synthesize=recorder.synthesize, sample_rate=44100,
    )
    assert recorder.encoded == ["r1.wav", "r2.wav"]
    assert [call[4] for call in recorder.calls] == [7, 8]
    assert recorder.calls[0][2:4] == (["t1", "t2"], ["tokens:r1.wav", "tokens:r2.wav"])
    assert [a.dtype for a in audio] == [np.dtype("<i2")] * 2
    assert audio[0][0] == round(0.5 * 32767)
    assert metrics["count"] == 2 and metrics["status"] == "done"
    assert metrics["sample_rate"] == 44100 and metrics["references"] == 2
    assert [item["audio_seconds"] for item in metrics["items"]] == [0.1, 0.2]
    assert metrics["items"][1] == {
        "index": 1, "seed": 8, "finish_reason": "eos", "frames": 3, "audio_seconds": 0.2,
    }


def test_random_seed_is_drawn_once_for_the_batch():
    recorder = Recorder()
    _, metrics = batch.generate_batch(
        ["一", "二"], "", 1.0, 0.9, 30, 512, -1, [],
        encode_reference=recorder.encode, synthesize=recorder.synthesize,
        sample_rate=44100, draw_seed=lambda: batch.MAX_SEED,
    )
    assert metrics["base_seed"] == batch.MAX_SEED
    assert [call[4] for call in recorder.calls] == [batch.MAX_SEED, 0]


def test_invalid_model_audio_is_rejected():
    def silent(*_args):
        return np.array([]), "eos", 0

    with pytest.raises(RuntimeError, match="line 1"):
        batch.generate_batch(
            ["一"], "", 1.0, 0.9, 30, 512, 0, [],
            encode_reference=lambda audio: audio, synthesize=silent, sample_rate=44100,
        )

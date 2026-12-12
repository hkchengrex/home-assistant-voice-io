"""Take checker: kana diff, nonverbal handling and signal checks with a fake transcriber."""

import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import wave

import numpy as np
import pytest

from ha_voice import take_check
from ha_voice.drama_generation import known_tags
from ha_voice.take_check import (
    CHECKER_VERSION,
    SOUND_TAGS,
    CheckerUnavailable,
    CheckResult,
    Segment,
    Transcript,
    check_take,
    whisper_transcriber,
)
from response_contract import assert_check_result

RATE = 16_000
FIXTURES = Path(__file__).parent / "fixtures" / "response_pipeline"


class FakeTranscriber:
    name = "fake:test"

    def __init__(self, text, segments=None, no_speech_prob=0.01):
        self.text = text
        self.segments = segments
        self.no_speech_prob = no_speech_prob
        self.calls = []

    def transcribe(self, samples, sample_rate):
        self.calls.append((samples, sample_rate))
        segments = self.segments
        if segments is None:
            segments = (Segment(0.0, 1.0, self.text, self.no_speech_prob, -0.2),) if self.text else ()
        return Transcript(self.text, tuple(segments))


def _speech(seconds=0.8, *, lead=0.1, tail=0.2, amplitude=0.3, rate=RATE, fade=True):
    """A tone standing in for speech, with silence before and after."""
    tone = amplitude * np.sin(2 * np.pi * 220 * np.arange(round(rate * seconds)) / rate)
    if fade:
        ramp = round(rate * 0.02)
        tone[-ramp:] *= np.linspace(1.0, 0.0, ramp)
    return np.concatenate([np.zeros(round(rate * lead)), tone, np.zeros(round(rate * tail))])


def _write(path, samples, rate=RATE):
    data = np.asarray(samples, dtype=np.float64)
    data = data[:, None] if data.ndim == 1 else data
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(data.shape[1])
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(np.round(np.clip(data, -1, 1) * 32767).astype("<i2").tobytes())
    return path


def _write_raw(path, payload, *, encoding, channels, rate, bits):
    block = channels * bits // 8
    fmt = (encoding.to_bytes(2, "little") + channels.to_bytes(2, "little")
           + rate.to_bytes(4, "little") + (rate * block).to_bytes(4, "little")
           + block.to_bytes(2, "little") + bits.to_bytes(2, "little"))
    body = b"WAVE" + b"fmt " + len(fmt).to_bytes(4, "little") + fmt
    body += b"data" + len(payload).to_bytes(4, "little") + payload
    path.write_bytes(b"RIFF" + len(body).to_bytes(4, "little") + body)
    return path


def _run(tmp_path, line, heard, *, audio=None, rate=RATE, finish_reason="eos",
         pitch_limit_hz=None, **fake):
    path = _write(tmp_path / "take.raw.wav", _speech() if audio is None else audio, rate)
    return _checked(check_take(path, line, transcriber=FakeTranscriber(heard, **fake),
                               finish_reason=finish_reason, pitch_limit_hz=pitch_limit_hz))


def _checked(result):
    data = result.to_dict()
    assert_check_result(data)
    assert CheckResult.from_dict(json.loads(json.dumps(data))) == result
    return result


def _kinds(result):
    return [(issue.kind, issue.severity) for issue in result.issues]


def _diff(result):
    return [(s.op, s.expected, s.heard) for s in result.diff]


def test_clean_take_passes(tmp_path):
    result = _run(tmp_path, "おはようございます。", "おはようございます。")

    assert result.status == "pass"
    assert result.version == CHECKER_VERSION == "4"
    assert result.issues == ()
    assert _diff(result) == [("equal", "おはようございます。", "おはようございます。")]
    assert result.expected_kana == result.heard_kana == "おはようございます"
    assert result.asr.transcriber == "fake:test"
    assert result.audio.duration == 1.1
    assert result.audio.speech_start == pytest.approx(0.1)
    assert result.audio.speech_end == pytest.approx(0.9, abs=0.02)
    assert result.finish_reason == "eos"


@pytest.mark.parametrize("name", ["pass", "nonverbal", "missing_start", "missing_middle"])
def test_contract_examples_are_reproduced(tmp_path, name):
    example = json.loads((FIXTURES / "checks.json").read_text(encoding="utf-8"))[name]
    result = _run(tmp_path, example["expected_text"], example["heard_text"]).to_dict()

    for key in ("status", "expected_text", "heard_text", "expected_kana", "heard_kana", "diff"):
        assert result[key] == example[key], key
    assert [{k: v for k, v in issue.items() if k != "seconds"} for issue in result["issues"]] == [
        {k: v for k, v in issue.items() if k != "seconds"} for issue in example["issues"]
    ]


# --- silent and frame limit ----------------------------------------------------


def test_silent_audio_fails_without_speech_times(tmp_path):
    result = _run(tmp_path, "ふふ、いい天気ですね。", "", audio=np.zeros(RATE))

    assert _kinds(result) == [("silent", "fail")]
    assert result.status == "fail"
    assert result.audio.speech_start is None and result.audio.speech_end is None
    assert result.audio.peak_dbfs == take_check.DBFS_FLOOR
    assert _diff(result) == [("missing", "ふふ、いい天気ですね。", "")]
    assert result.diff[0].issue == 0


def test_empty_transcript_of_loud_audio_is_silent(tmp_path):
    assert _kinds(_run(tmp_path, "はい", "")) == [("silent", "fail")]


@pytest.mark.parametrize(("seconds", "silent"), [(0.15, False), (0.14, True)])
def test_silent_needs_150_ms_above_minus_50_dbfs(tmp_path, seconds, silent):
    audio = _speech(seconds, lead=0.2, tail=0.3, fade=False)   # 10 ms frame aligned
    result = _run(tmp_path, "はい", "はい", audio=audio)

    assert (("silent", "fail") in _kinds(result)) is silent


@pytest.mark.parametrize(("no_speech", "silent"), [(0.6, True), (0.5, False)])
def test_known_hallucination_is_silent_only_when_whisper_doubts_speech(tmp_path, no_speech, silent):
    result = _run(tmp_path, "電気をつけますね。", "ご視聴ありがとうございました。",
                  no_speech_prob=no_speech)

    assert (_kinds(result)[0] == ("silent", "fail")) is silent
    assert result.status == "fail"
    assert result.asr.no_speech_prob == no_speech


def test_frame_limit_fails_and_repeated_words_are_extra(tmp_path):
    result = _run(tmp_path, "楽しかったですね。", "楽しかったですね。楽しかったですね。",
                  finish_reason="length")

    assert _kinds(result) == [("frame_limit", "fail"), ("extra", "fail")]
    assert _diff(result) == [
        ("equal", "楽しかったですね。", "楽しかったですね。"),
        ("extra", "", "楽しかったですね。"),
    ]
    assert result.diff[1].issue == 1
    assert result.issues[1].heard_span == (9, 18)
    assert _kinds(_run(tmp_path, "楽しかったですね。", "楽しかったですね。")) == []


# --- missing, extra and substituted kana ---------------------------------------


@pytest.mark.parametrize(("line", "heard", "expected"), [
    ("電気をつけますね。", "つけますね。", [("missing_start", "fail")]),
    ("おやすみなさい", "やすみなさい", [("missing_start", "warn")]),
    ("はいはい、わかりました。", "はいはい、わかり", [("missing_end", "fail")]),
    ("わかりました", "わかりまし", [("missing_end", "warn")]),
])
def test_missing_start_and_end_fail_from_two_kana(tmp_path, line, heard, expected):
    assert _kinds(_run(tmp_path, line, heard)) == expected


def test_missing_start_after_a_style_tag(tmp_path):
    result = _run(tmp_path, "[優しく]電気をつけますね。", "つけますね。")

    assert result.expected_text == "電気をつけますね。"
    assert _kinds(result) == [("missing_start", "fail")]
    assert result.issues[0].expected_span == (0, 4)


def test_a_heard_laugh_does_not_anchor_the_start_or_end(tmp_path):
    result = _run(tmp_path, "ふふ、電気をつけますね。", "ふふ、つけますね。")
    assert _kinds(result) == [("missing_start", "fail")]

    result = _run(tmp_path, "わかりました、ふふ。", "わかり、ふふ。")
    assert _kinds(result) == [("missing_end", "fail")]


def test_a_take_cut_after_its_leading_laugh_is_missing_the_end(tmp_path):
    result = _run(tmp_path, "ふふ、明るくなりましたね。", "ふふ")
    assert _kinds(result) == [("missing_end", "fail")]
    assert result.issues[0].detail == "The end of the line is missing: あかるくなりましたね."

    result = _run(tmp_path, "[くすくす笑い]ふふ、明るくなりましたね。", "ふっ")
    assert ("missing_end", "fail") in _kinds(result)

    # Only a trailing laugh heard: everything before it is missing.
    assert _kinds(_run(tmp_path, "明るくなりましたね、ふふ。", "ふふ。")) == [("missing_start", "fail")]


@pytest.mark.parametrize(("line", "heard", "lost"), [
    ("いい気分ですね。", "いい気分", "ですね"),
    ("うーん、いい気分です。", "うーん、いい気", "ぶんです"),
    ("気分", "きぶ", "ん"),
])
def test_truncation_next_to_n_is_still_missing(tmp_path, line, heard, lost):
    result = _run(tmp_path, line, heard)

    assert [issue.kind for issue in result.issues] == ["missing_end"]
    issue = result.issues[0]
    assert result.expected_kana[issue.expected_span[0]:issue.expected_span[1]] == lost
    assert issue.severity == ("warn" if len(lost) == 1 else "fail")


LONG = "明日の朝は七時に起こしてください"   # 18 kana: limits 3.6 missing, 4.5 extra


@pytest.mark.parametrize(("heard", "expected"), [
    ("明日の朝は七時にしてください", [("missing_middle", "warn")]),         # おこ: run 2
    ("明日の朝は七時にてください", [("missing_middle", "fail")]),           # おこし: run 3
    ("明日のは七時にこしてください", [("missing_middle", "warn")] * 2),     # 2 + 1 < 3.6
    ("明日のは七時にしてください", [("missing_middle", "fail")] * 2),       # 2 + 2 >= 3.6
])
def test_missing_middle_run_and_total_limits(tmp_path, heard, expected):
    result = _run(tmp_path, LONG, heard)

    assert result.expected_kana == "あすのあさはななじにおこしてください"
    assert _kinds(result) == expected


def test_missing_middle_total_has_an_absolute_floor(tmp_path):
    # n = 9, so 20 % is 1.8 and the floor of 3 decides: three single gaps fail.
    result = _run(tmp_path, "電気をつけますね", "でんをつけまね")
    assert result.expected_kana == "でんきをつけますね"
    assert _kinds(result) == [("missing_middle", "warn")] * 2

    result = _run(tmp_path, "電気をつけますね", "でんをつまね")
    assert _kinds(result) == [("missing_middle", "fail")] * 3


@pytest.mark.parametrize(("line", "heard", "severity"), [
    ("はい", "はいね", "warn"),                         # floor 4 on a short line
    ("電気をつけますね", "電気をつけますかなかね", "warn"),     # 3 extra
    ("電気をつけますね", "電気をつけますかなかなね", "fail"),   # 4 extra
    (LONG, LONG + "かなかな", "warn"),                  # 4 < 25 % of 18
    (LONG, LONG + "かなかなか", "fail"),                # 5 >= 4.5
])
def test_extra_limit_has_floor_and_ratio(tmp_path, line, heard, severity):
    result = _run(tmp_path, line, heard)

    assert _kinds(result) == [("extra", severity)]
    assert "extra" in [segment.op for segment in result.diff]


def test_substitute_warns_with_both_spans(tmp_path):
    result = _run(tmp_path, "おやすみなさい。", "おやすみなさえ。")

    assert _kinds(result) == [("substitute", "warn")]
    issue = result.issues[0]
    assert (issue.expected_span, issue.heard_span) == ((6, 7), (6, 7))
    assert issue.detail == "Heard え instead of い."
    assert ("substitute", "なさい。", "なさえ。") in _diff(result)


def test_issue_seconds_come_from_the_whisper_segment(tmp_path):
    segments = (Segment(0.0, 0.5, "電気を", 0.01, -0.2), Segment(0.5, 1.1, "つけま", 0.02, -0.3))
    result = _run(tmp_path, "電気をつけますね。", "電気をつけま", segments=segments)

    assert _kinds(result) == [("missing_end", "fail")]
    assert result.issues[0].seconds == (0.5, 1.1)
    assert result.asr.no_speech_prob == 0.02


# --- normalization -------------------------------------------------------------


@pytest.mark.parametrize(("line", "heard"), [
    ("綺麗ですね", "きれいですね"),
    ("ほーら、見て", "ほら見て"),
    ("いいねー", "いいね"),
    ("おはよう", "おはよー"),
    ("10時です", "十時です"),
    ("２５日です", "25日です"),
    ("ＯＫです", "OKです"),
    ("電気を、つけますね。", "電気をつけますね"),
    ("待ってね", "まてね"),
])
def test_normalization_makes_these_equal(tmp_path, line, heard):
    result = _run(tmp_path, line, heard)

    assert result.issues == ()
    assert [segment.op for segment in result.diff] == ["equal"]


def test_whisper_annotations_and_inline_tags_are_removed(tmp_path):
    result = _run(tmp_path, "[優しく] 電気を  つけますね。[ため息]",
                  "（笑）電気を、(拍手)つけますね ♪ [音楽]")

    assert result.expected_text == "電気を つけますね。"
    assert result.heard_text == "電気を、つけますね"
    assert result.issues == ()


# --- lines in Latin letters ------------------------------------------------------


@pytest.mark.parametrize(("line", "heard"), [
    # Observed with faster-whisper large-v3 (these failed or warned before).
    ("Ready.", "レディ"),
    ("Ready.", "レディー"),
    ("Listening.", "リスニング"),
    ("Yes?", "イエス?"),
    ("Yes?", "イエス。"),
    # Plausible katakana for the other English lines.
    ("Lights on.", "ライツオン"),
    ("Lights on.", "ライトオン。"),
    ("Lights off.", "ライツオフ"),
    ("Good night.", "グッドナイト。"),
    ("Good night.", "グッナイ"),
    ("Welcome back!", "ウェルカムバック!"),
    ("Welcome back!", "ウエルカムバック！"),
    ("Good morning!", "グッドモーニング!"),
    ("Good morning!", "グッモーニング"),
    ("Bye bye.", "バイバイ"),
    ("Bye bye.", "バイバーイ。"),
    # Whisper sometimes writes the Latin word; either side may be Latin.
    ("Ready.", "Ready."),
    ("レディ。", "Ready"),
    ("Lights on.", "lights on"),
    ("ＯＫです", "オーケーです"),
])
def test_latin_line_heard_in_katakana_passes(tmp_path, line, heard):
    result = _run(tmp_path, line, heard)

    assert result.status == "pass", result.issues
    assert result.issues == ()
    assert [segment.op for segment in result.diff] == ["equal"]


def test_latin_line_reading_is_shown_in_kana(tmp_path):
    result = _run(tmp_path, "Ready.", "レディー")

    assert (result.expected_kana, result.heard_kana) == ("れでぃ", "れでぃー")
    assert _diff(result) == [("equal", "Ready.", "レディー")]
    # The reading that fits the take is used: ライト for Lights when that was heard.
    assert _run(tmp_path, "Lights on.", "ライトオン").expected_kana == "らいとおん"


@pytest.mark.parametrize(("line", "heard", "lost"), [
    ("Ready.", "レ", "でぃ"),
    ("Listening.", "リスニ", "んぐ"),
    ("Lights on.", "ライツ", "おん"),
    ("Good night.", "グッド", "ない"),     # the グッナイ reading is the closer one
    ("Welcome back!", "ウェルカム", "ばっく"),
    ("Good morning!", "グッド", "もーにんぐ"),
    ("Bye bye.", "バイ", "ばい"),
])
def test_cut_off_latin_line_fails(tmp_path, line, heard, lost):
    result = _run(tmp_path, line, heard)

    assert _kinds(result) == [("missing_end", "fail")]
    assert result.issues[0].detail == f"The end of the line is missing: {lost}."


@pytest.mark.parametrize(("line", "heard", "word"), [
    ("Lights on.", "ライツオフ", "on"),
    ("Lights off.", "ライツオン", "off"),
    ("Good night.", "グッドモーニング", "night"),
    ("Ready.", "リスニング", "Ready"),
])
def test_latin_word_heard_as_a_different_word_fails(tmp_path, line, heard, word):
    result = _run(tmp_path, line, heard)

    assert result.status == "fail"
    issue = result.issues[0]
    assert (issue.kind, issue.severity) == ("substitute", "fail")
    assert issue.detail.endswith(f": {word} was heard as a different word.")


def test_latin_line_replaced_by_other_words_fails(tmp_path):
    assert _run(tmp_path, "Yes?", "ノー").status == "fail"
    assert _run(tmp_path, "Ready.", "ご視聴ありがとうございました").status == "fail"
    assert _run(tmp_path, "Welcome back!", "おかえりなさい").status == "fail"


def test_one_sound_off_in_a_latin_word_only_warns(tmp_path):
    # ライツ heard as ライス: one of three sounds, an accent rather than another word.
    result = _run(tmp_path, "Lights on.", "ライスオン")
    assert _kinds(result) == [("substitute", "warn")]
    assert result.issues[0].detail == "Heard す instead of つ."


def test_japanese_substitutions_still_only_warn(tmp_path):
    # The different-word rule is for Latin words; Japanese lines are checked as before.
    # Half of はい substituted would fail a Latin word.
    assert _kinds(_run(tmp_path, "はい、つけます", "かい、つけます")) == [("substitute", "warn")]


def test_latin_readings_from_lexicon_letters_and_spelling():
    assert take_check._latin_readings("Ready") == ("れでぃ",)
    assert take_check._latin_readings("LIGHTS") == ("らいつ", "らいと")
    assert take_check._latin_readings("TV") == ("てぃーぶい",)         # an abbreviation
    assert take_check._latin_readings("rooms") == ("るーむず",)        # plural of a lexicon word
    for word in ("kitchen", "nice", "cake", "phone", "singer", "x", "gh", "rhythm"):
        reading = take_check._latin_readings(word)[0]
        assert reading and all("ぁ" <= char <= "ゖ" or char == "ー" for char in reading), word
    assert take_check._latin_readings("cake") == ("けいく",)
    assert take_check._latin_readings("singer") == ("しんがー",)


# --- nonverbal ------------------------------------------------------------------


def test_dropped_laugh_is_info_and_marked_nonverbal(tmp_path):
    result = _run(tmp_path, "ふふ、いい天気ですね。", "いい天気ですね。")

    assert result.status == "pass"
    assert _kinds(result) == [("nonverbal_dropped", "info")]
    assert result.diff[0] == take_check.DiffSegment("nonverbal", "ふふ、", "", 0)
    assert result.issues[0].detail == "The laugh ふふ was not heard; listen to confirm."


def test_changed_laugh_and_added_filler_are_info(tmp_path):
    result = _run(tmp_path, "うふふ、そうですね", "ふふ、そうですね")
    assert _kinds(result) == [("nonverbal_changed", "info")]
    assert result.issues[0].heard_span == (0, 2)

    result = _run(tmp_path, "電気をつけますね。", "えっと、電気をつけますね。")
    assert _kinds(result) == [("nonverbal_changed", "info")]
    assert result.diff[0] == take_check.DiffSegment("nonverbal", "", "えっと、", 0)


def test_greetings_are_words_not_nonverbal(tmp_path):
    # UniDic tags ありがとう and はい as interjections; they still count.
    assert _kinds(_run(tmp_path, "ありがとうございます", "ございます")) == [("missing_start", "fail")]
    result = _run(tmp_path, "はい、つけます", "つけます")
    assert _kinds(result) == [("missing_start", "fail")]


def test_laugh_at_a_sound_tag_slot_is_info(tmp_path):
    result = _run(tmp_path, "[ため息]そうですね", "さしすせそうですね")

    assert result.status == "pass"
    assert _kinds(result) == [("nonverbal_changed", "info")]
    assert "[ため息]" in result.issues[0].detail
    assert result.diff[0] == take_check.DiffSegment("nonverbal", "", "さしすせ", 0)


def test_sound_slot_absorbs_only_up_to_its_length(tmp_path):
    # ため息 reads ためいき: four kana are absorbed, the rest is extra.
    result = _run(tmp_path, "[ため息]そうですね", "さしすせそさそうですね")
    assert _kinds(result) == [("nonverbal_changed", "info"), ("extra", "warn")]

    # A style tag makes no slot.
    assert _kinds(_run(tmp_path, "[優しく]そうですね", "さしすせそうですね")) == [("extra", "fail")]


def test_sound_tags_are_documented_sound_events():
    assert SOUND_TAGS <= known_tags()
    assert {"笑い", "くすくす笑い", "含み笑い", "ため息", "吐息", "あくび", "咳払い",
            "息を吸う音"} <= SOUND_TAGS
    assert not {"優しく", "明るく", "囁き", "笑いながら", "ゆっくりと", "エコー"} & SOUND_TAGS


def test_unknown_tag_is_info(tmp_path):
    result = _run(tmp_path, "[ささやくように]内緒ですよ。", "内緒ですよ。")

    assert result.status == "pass"
    assert _kinds(result) == [("unknown_tag", "info")]
    assert result.issues[0].detail == "[ささやくように] is not a documented tag and may be read aloud."


# --- diff invariants --------------------------------------------------------------


@pytest.mark.parametrize(("line", "heard"), [
    ("はいはい、わかりました。", "はいはい、わか"),
    ("少し待ってくださいね。", "少しまってさいね。"),
    ("今日は25日です", "今日は二十六日です"),
    ("ふふ、電気をつけますね！", "えー、電気をつけるね"),
    ("[笑い]そうですね、またね。", "ひひそうですねまたね"),
    ("おやすみなさい。", "おやすみ、なさい。また明日。"),
])
def test_diff_rebuilds_both_texts_on_morpheme_boundaries(tmp_path, line, heard):
    result = _run(tmp_path, line, heard)   # the contract check covers rebuild and issue links

    for text, side in ((result.expected_text, "expected"), (result.heard_text, "heard")):
        starts = {token.start for token in take_check._tokens(text)} | {0, len(text)}
        position = 0
        for segment in result.diff:
            position += len(getattr(segment, side))
            assert position in starts, (side, segment)


# --- signal checks ----------------------------------------------------------------


def test_abrupt_end_needs_a_loud_end(tmp_path):
    loud_end = _speech(0.8, tail=0.0, fade=False)
    result = _run(tmp_path, "はい", "はい", audio=loud_end)
    assert _kinds(result) == [("abrupt_end", "warn")]
    assert result.issues[0].seconds == (0.87, 0.9)

    quiet_end = _speech(0.8, tail=0.0, fade=False, amplitude=0.01)   # about -43 dBFS
    assert _kinds(_run(tmp_path, "はい", "はい", audio=quiet_end)) == []
    ends_early = _speech(0.8, tail=0.06, fade=False)
    assert _kinds(_run(tmp_path, "はい", "はい", audio=ends_early)) == []


@pytest.mark.parametrize(("clipped", "warns"), [(32, False), (33, True)])
def test_clipping_above_a_tenth_of_a_percent(tmp_path, clipped, warns):
    audio = _speech(1.7)   # 2.0 s = 32000 samples; 0.1 % is 32
    audio[RATE // 2:RATE // 2 + clipped] = 1.0
    result = _run(tmp_path, "はい", "はい", audio=audio)

    assert (("clipping", "warn") in _kinds(result)) is warns


def _voice(pitch, seconds=0.8, *, rate=RATE):
    """A falling-harmonic tone at ``pitch`` Hz, with silence around it."""
    time = np.arange(round(rate * seconds)) / rate
    tone = sum(np.sin(2 * np.pi * pitch * k * time) / k for k in (1, 2, 3))
    return np.concatenate([np.zeros(rate // 10), 0.15 * tone, np.zeros(rate // 5)])


@pytest.mark.parametrize("pitch", [110, 220, 330, 480, 700])
def test_pitch_is_the_median_of_the_voiced_part(tmp_path, pitch):
    result = _run(tmp_path, "はい", "はい", audio=_voice(pitch))

    assert result.audio.pitch_hz == pytest.approx(pitch, rel=0.02)
    assert result.audio.voiced_seconds == pytest.approx(0.8, abs=0.05)
    assert _kinds(result) == []   # no limit, no warning


def test_pitch_follows_most_of_the_take(tmp_path):
    # 0.6 s at 250 Hz, then 0.3 s at 500 Hz: the median is the longer part.
    audio = np.concatenate([_voice(250, 0.6)[:-RATE // 5], _voice(500, 0.3)[RATE // 10:]])
    assert _run(tmp_path, "はい", "はい", audio=audio).audio.pitch_hz == pytest.approx(250, rel=0.02)


@pytest.mark.parametrize(("limit", "warns"), [(None, False), (300, True), (360, False)])
def test_high_pitch_warns_above_the_limit(tmp_path, limit, warns):
    result = _run(tmp_path, "はい", "はい", audio=_voice(330), pitch_limit_hz=limit)

    assert _kinds(result) == ([("high_pitch", "warn")] if warns else [])
    assert result.status == ("warn" if warns else "pass")
    if warns:
        assert result.issues[0].detail == "The median pitch is 330 Hz, above the limit of 300 Hz."


def test_too_little_voiced_sound_has_no_pitch(tmp_path):
    # 0.1 s of voice, then noise: too little to tell, so no pitch and no warning.
    noise = 0.1 * np.random.default_rng(5).standard_normal(RATE // 2)
    audio = np.concatenate([_voice(600, 0.1)[:-RATE // 5], noise, np.zeros(RATE // 5)])
    result = _run(tmp_path, "はい", "はい", audio=audio, pitch_limit_hz=300)

    assert result.audio.pitch_hz is None
    assert result.audio.voiced_seconds < 0.15
    assert _kinds(result) == []


def test_results_without_pitch_still_load():
    old = json.loads((FIXTURES / "checks.json").read_text(encoding="utf-8"))["pass"]
    assert "pitch_hz" not in old["audio"]
    audio = CheckResult.from_dict(old).audio
    assert audio.pitch_hz is None and audio.voiced_seconds == 0.0


def test_signal_checks_read_the_raw_take(tmp_path):
    # A 48 kHz stereo take clipped in one channel: the check measures that file,
    # and Whisper gets 16 kHz mono float32 kept within [-1, 1].
    mono = _speech(1.0, rate=48_000)
    stereo = np.stack([mono, mono], axis=1)
    stereo[30_000:30_400, 0] = 1.0
    path = _write(tmp_path / "take.raw.wav", stereo, 48_000)
    fake = FakeTranscriber("はい")
    result = _checked(check_take(path, "[優しく]はい", transcriber=fake))

    assert _kinds(result) == [("clipping", "warn")]
    samples, rate = fake.calls[0]
    assert rate == 16_000 and samples.dtype == np.float32 and samples.ndim == 1
    assert len(samples) == round(1.3 * 16_000)
    assert np.abs(samples).max() <= 1.0


@pytest.mark.parametrize(("gap", "tail", "expected"), [
    (1.3, 0.2, [("long_silence", "info")]),
    (1.1, 0.2, []),
    (0.2, 1.1, [("long_silence", "info")]),
    (0.2, 0.9, []),
])
def test_long_internal_or_trailing_silence_is_info(tmp_path, gap, tail, expected):
    audio = np.concatenate([_speech(0.5, tail=gap), _speech(0.5, lead=0.0, tail=tail)])
    result = _run(tmp_path, "はい", "はい", audio=audio)

    assert _kinds(result) == expected


# --- audio files ------------------------------------------------------------------


def _pcm24(samples):
    values = np.round(np.clip(samples, -1, 1) * (2**23 - 1)).astype("<i4")
    return values.view(np.uint8).reshape(-1, 4)[:, :3].tobytes()


@pytest.mark.parametrize("encoding", ["pcm24-stereo-48k", "float32-44k", "pcm8-8k"])
def test_reads_other_wav_encodings(tmp_path, encoding):
    path = tmp_path / "take.wav"
    if encoding == "pcm24-stereo-48k":
        mono = _speech(rate=48_000)
        _write_raw(path, _pcm24(np.stack([mono, mono], axis=1).reshape(-1)),
                   encoding=1, channels=2, rate=48_000, bits=24)
    elif encoding == "float32-44k":
        _write_raw(path, _speech(rate=44_100).astype("<f4").tobytes(),
                   encoding=3, channels=1, rate=44_100, bits=32)
    else:
        samples = np.round(_speech(rate=8_000) * 127 + 128).astype(np.uint8)
        _write_raw(path, samples.tobytes(), encoding=1, channels=1, rate=8_000, bits=8)
    fake = FakeTranscriber("はい")
    result = _checked(check_take(path, "はい", transcriber=fake))

    assert result.status == "pass"
    assert result.audio.duration == pytest.approx(1.1, abs=0.001)
    assert len(fake.calls[0][0]) == pytest.approx(1.1 * 16_000, abs=1)


def test_empty_data_is_a_silent_take(tmp_path):
    path = _write_raw(tmp_path / "take.wav", b"", encoding=1, channels=1, rate=24_000, bits=16)
    fake = FakeTranscriber("はい")
    result = _checked(check_take(path, "はい", transcriber=fake))

    assert _kinds(result) == [("silent", "fail")]
    assert fake.calls == []


@pytest.mark.parametrize("content", [None, b"", b"not a wav file at all", b"RIFF\0\0\0\0WAVEjunk"])
def test_unreadable_audio_raises_value_error(tmp_path, content):
    path = tmp_path / "take.wav"
    if content is not None:
        path.write_bytes(content)
    with pytest.raises(ValueError):
        check_take(path, "はい", transcriber=FakeTranscriber("はい"))


# --- checker availability ---------------------------------------------------------


def test_missing_whisper_raises_checker_unavailable_with_hint(monkeypatch):
    monkeypatch.setitem(sys.modules, "faster_whisper", None)
    with pytest.raises(CheckerUnavailable, match=r"voice-io\[check\]"):
        whisper_transcriber()


def test_missing_tokenizer_raises_checker_unavailable(monkeypatch, tmp_path):
    path = _write(tmp_path / "take.wav", _speech())
    take_check._tagger.cache_clear()
    monkeypatch.setitem(sys.modules, "fugashi", None)
    try:
        with pytest.raises(CheckerUnavailable, match=r"voice-io\[check\]"):
            check_take(path, "はい", transcriber=FakeTranscriber("はい"))
        with pytest.raises(CheckerUnavailable, match=r"voice-io\[check\]"):
            whisper_transcriber()
    finally:
        take_check._tagger.cache_clear()


def _fake_faster_whisper(monkeypatch, *, fail=False, run_fail=False, cached=True):
    created = {"runs": 0, "loads": []}

    class WhisperModel:
        def __init__(self, model, **kwargs):
            created["loads"].append(kwargs.pop("local_files_only", False))
            if fail:
                raise RuntimeError("no CUDA driver")
            if created["loads"][-1] and not cached:
                raise RuntimeError("not in the local cache")
            created.update(model=model, init=kwargs)

        def transcribe(self, audio, **kwargs):
            created["runs"] += 1
            if run_fail:
                raise RuntimeError("Library cublas64_12.dll is not found or cannot be loaded")
            created.update(audio=audio, options=kwargs)
            segments = [SimpleNamespace(start=0.0, end=0.8, text="はい。", no_speech_prob=0.02,
                                        avg_logprob=-0.1)]
            return iter(segments), SimpleNamespace(language="ja")

    module = ModuleType("faster_whisper")
    module.WhisperModel = WhisperModel
    monkeypatch.setitem(sys.modules, "faster_whisper", module)
    return created


def test_whisper_transcriber_loads_now_on_cpu_with_fixed_decoding(monkeypatch):
    created = _fake_faster_whisper(monkeypatch)
    transcriber = whisper_transcriber()

    assert created["model"] == "large-v3"
    assert created["init"] == {"device": "cpu", "compute_type": "int8", "cpu_threads": 4,
                               "num_workers": 1}
    assert transcriber.name == "faster-whisper:large-v3:cpu:int8"
    assert created["runs"] == 0  # no warm-up on CPU
    assert created["loads"] == [True]  # cached model: Hugging Face is not contacted
    transcript = transcriber.transcribe(np.zeros(16_000, dtype=np.float32), 16_000)
    assert transcript == Transcript("はい。", (Segment(0.0, 0.8, "はい。", 0.02, -0.1),))
    assert created["options"] == {
        "language": "ja", "beam_size": 5, "temperature": 0.0,
        "condition_on_previous_text": False, "vad_filter": False, "initial_prompt": None,
    }
    with pytest.raises(ValueError):
        transcriber.transcribe(np.zeros(100, dtype=np.float32), 24_000)


def test_whisper_transcriber_downloads_only_when_the_model_is_not_cached(monkeypatch):
    created = _fake_faster_whisper(monkeypatch, cached=False)
    assert whisper_transcriber().name == "faster-whisper:large-v3:cpu:int8"
    assert created["loads"] == [True, False]


def test_whisper_transcriber_cuda_is_opt_in_and_load_failures_are_unavailable(monkeypatch):
    created = _fake_faster_whisper(monkeypatch)
    assert whisper_transcriber("cuda", cpu_threads=2).name == "faster-whisper:large-v3:cuda:float16"
    assert created["init"]["compute_type"] == "float16"
    assert created["runs"] == 1  # warmed up at load, so a broken CUDA install fails here

    _fake_faster_whisper(monkeypatch, run_fail=True)
    with pytest.raises(CheckerUnavailable, match="cublas64_12.dll.*back to CPU"):
        whisper_transcriber("cuda")

    _fake_faster_whisper(monkeypatch, fail=True)
    with pytest.raises(CheckerUnavailable, match="no CUDA driver"):
        whisper_transcriber("cuda")
    with pytest.raises(ValueError):
        whisper_transcriber("tpu")
    with pytest.raises(ValueError):
        whisper_transcriber(cpu_threads=0)


def test_a_cuda_failure_never_falls_back_to_cpu(monkeypatch):
    created = _fake_faster_whisper(monkeypatch, run_fail=True)
    with pytest.raises(CheckerUnavailable):
        whisper_transcriber("cuda")
    assert created["init"]["device"] == "cuda"
    assert created["loads"] == [True]  # one CUDA load, no second attempt on the CPU


# --- CUDA libraries from the NVIDIA wheels (Windows) ----------------------------------


def _find_nvidia(*roots):
    def find_spec(name):
        return SimpleNamespace(submodule_search_locations=list(roots)) if name == "nvidia" else None

    return SimpleNamespace(util=SimpleNamespace(find_spec=find_spec))


@pytest.fixture(autouse=True)
def _no_real_cuda_libraries(monkeypatch):
    """Keep this process's DLL directories and PATH as they were, whatever is installed."""
    monkeypatch.setattr(take_check, "importlib", _find_nvidia())
    monkeypatch.setattr(take_check, "_cuda_library_dirs", [])
    monkeypatch.setattr(take_check, "_cuda_dll_handles", [])
    monkeypatch.setenv("PATH", take_check.os.environ.get("PATH", ""))


@pytest.fixture
def nvidia_wheels(monkeypatch, tmp_path):
    """A fake ``site-packages/nvidia`` with cuBLAS, cuDNN and NVRTC, on Windows."""
    root = tmp_path / "site-packages" / "nvidia"
    bins = [root / name / "bin" for name in ("cublas", "cuda_nvrtc", "cudnn")]
    for path in bins:
        path.mkdir(parents=True)
    (root / "cudnn" / "include").mkdir()  # only bin folders are registered
    added = []

    take_check._tagger()  # load the tokenizer first: it may add DLL directories of its own
    monkeypatch.setattr(take_check, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(take_check, "importlib", _find_nvidia(str(root)))
    monkeypatch.setattr(take_check.os, "add_dll_directory", lambda path: added.append(path) or path,
                        raising=False)
    monkeypatch.setenv("PATH", "C:\\Windows")
    return SimpleNamespace(bins=[str(path) for path in bins], added=added)


def test_windows_registers_nvidia_wheel_dlls_before_loading_whisper(monkeypatch, nvidia_wheels):
    seen = {}

    class WhisperModel:
        def __init__(self, model, **kwargs):
            # CTranslate2 must already find the DLLs when the model is created.
            seen["added"] = list(nvidia_wheels.added)
            seen["path"] = take_check.os.environ["PATH"]

        def transcribe(self, audio, **kwargs):
            return iter(()), SimpleNamespace(language="ja")

    module = ModuleType("faster_whisper")
    module.WhisperModel = WhisperModel
    monkeypatch.setitem(sys.modules, "faster_whisper", module)

    assert whisper_transcriber("cuda").name == "faster-whisper:large-v3:cuda:float16"
    assert seen["added"] == nvidia_wheels.bins
    # Prepended, so these DLLs win over any older CUDA on PATH (cuDNN loads by name).
    assert seen["path"].split(take_check.os.pathsep) == [*nvidia_wheels.bins, "C:\\Windows"]


def test_nvidia_dll_registration_is_idempotent(nvidia_wheels):
    assert take_check._register_cuda_libraries() == nvidia_wheels.bins
    assert take_check._register_cuda_libraries() == nvidia_wheels.bins
    assert nvidia_wheels.added == nvidia_wheels.bins
    assert take_check.os.environ["PATH"].split(take_check.os.pathsep) == [*nvidia_wheels.bins, "C:\\Windows"]


def test_nvidia_dll_registration_does_nothing_off_windows(monkeypatch, nvidia_wheels):
    monkeypatch.setattr(take_check, "sys", SimpleNamespace(platform="linux"))
    assert take_check._register_cuda_libraries() == []
    assert nvidia_wheels.added == []
    assert take_check.os.environ["PATH"] == "C:\\Windows"


def test_windows_cuda_failure_without_nvidia_wheels_says_to_reinstall(monkeypatch, nvidia_wheels):
    monkeypatch.setattr(take_check, "importlib", _find_nvidia())
    _fake_faster_whisper(monkeypatch, run_fail=True)
    with pytest.raises(CheckerUnavailable, match="back to CPU.*check extra.*none are installed"):
        whisper_transcriber("cuda")
    assert nvidia_wheels.added == []


def test_windows_cuda_failure_names_the_registered_nvidia_folders(monkeypatch, nvidia_wheels):
    _fake_faster_whisper(monkeypatch, run_fail=True)
    with pytest.raises(CheckerUnavailable, match="cublas64_12.dll.*back to CPU") as caught:
        whisper_transcriber("cuda")
    assert all(path in str(caught.value) for path in nvidia_wheels.bins)


def test_check_extra_adds_cuda_wheels_only_on_windows():
    import tomllib

    project = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text("utf-8"))
    nvidia = [spec for spec in project["project"]["optional-dependencies"]["check"]
              if spec.startswith("nvidia-")]
    assert {spec.split("==")[0] for spec in nvidia} == {"nvidia-cublas-cu12", "nvidia-cudnn-cu12"}
    # The Surface Go (Linux, CPU only) must not install them.
    assert all(spec.endswith("; sys_platform == 'win32' and platform_machine == 'AMD64'")
               for spec in nvidia)

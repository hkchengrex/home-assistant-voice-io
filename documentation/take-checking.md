# Check response takes

Every generated take is checked locally before you listen to it. The checker
transcribes the raw take with Whisper, compares what it heard with the line in kana,
and measures the audio. It marks the take **pass**, **warn**, or **fail**, lists the
issues it found, and shows a word-level diff. A check is a hint for review, not a
verdict: you still decide which takes to keep.

## Install the checker

The checker is the optional `check` extra (faster-whisper, fugashi, and unidic-lite):

=== "From a checkout"

    ```shell
    python -m pip install -e ".[check]"
    ```

=== "From a package release"

    ```shell
    python -m pip install "voice-io[check]"
    ```

Checking runs on your computer and sends no audio or text anywhere. The first time
the checker starts, it downloads the Whisper `large-v3` model (about 3 GB) from
Hugging Face into its usual cache; later runs reuse it. The checker runs on the CPU with four threads by default. A
CUDA GPU can be selected instead, but only explicitly: a broken CUDA installation can
stop the process rather than report an error. On CUDA the checker transcribes half a
second of silence while loading, so missing cuBLAS or cuDNN libraries make it report
itself unavailable (switch back to CPU) instead of failing or hanging on a take. It
never falls back to the CPU on its own: each result records the device it ran on, such
as `faster-whisper:large-v3:cuda:float16`.

On 64-bit Windows the `check` extra also installs the CUDA 12 cuBLAS and cuDNN wheels
(`nvidia-cublas-cu12` and `nvidia-cudnn-cu12`, about 1.3 GB), and the checker adds
their DLL folders to the library search path before loading the model, so a GPU
checker needs only the NVIDIA driver, not the CUDA toolkit. On Linux and macOS the
extra leaves CUDA to the system.

If the extra or the model is missing, the checker reports itself as unavailable with
the install command instead of checking.

## Status

| Status | Meaning |
| --- | --- |
| **pass** | No issue, or only `info` notes (things worth a listen that are usually fine). |
| **warn** | Something small differs, such as one sound or a different reading. Listen before keeping it. |
| **fail** | The take is very likely unusable: silent, cut off, missing words, or with extra speech. |

The status is the most severe issue. Each result also records the checker version,
so a later change to the rules never silently relabels old results.

## How the line and the transcript are compared

Both texts are turned into hiragana readings with the unidic-lite dictionary, so
spelling differences that sound the same do not count:

- Kanji and kana spellings of a word match: 綺麗 and きれい, 電気 and でんき.
- Full-width letters and digits match their normal forms (ＯＫ and OK), and Arabic
  numerals match kanji numerals (10時 and 十時, 25 and 二十五).
- Words in Latin letters are read in katakana (Ready and レディ); see
  [Lines in Latin letters](#lines-in-latin-letters).
- Punctuation, symbols, and spaces are ignored.
- Lengthening is free: `ー`, a small `っ`, and a vowel that only stretches the
  previous sound (ほーら and ほら, ねー and ね, おはよう and おはよー) cost nothing.
- Inline tags such as `[優しく]` are removed from the line. Whisper annotations such
  as `（笑）`, `(拍手)`, `[音楽]`, and `♪` are removed from the transcript.

The two readings are then aligned sound by sound. Counts below are in kana and leave
out lengthening and nonverbal sounds.

### Lines in Latin letters

A line can write an English word in Latin letters, such as `Ready.`, `Lights on.`,
or `Good night.`, for the model to say with a Japanese accent. Whisper writes what
it hears in katakana (レディ, ライツオン) and now and then in Latin letters. The
dictionary has no reading for Latin words, so the checker gives each one a katakana
reading, on both sides, before comparing:

- Common words come from a built-in list, which also holds the other spellings
  Whisper uses for a word: Lights as ライツ or ライト, Good night as グッドナイト or
  グッナイ, Welcome as ウェルカム or ウエルカム, Yes as イエス or イェス. The
  comparison uses the spelling that fits the take best, so `Lights on.` heard as
  ライトオン passes. Long vowels need no list entry: レディ and レディー match because
  lengthening is free.
- A word in capitals that is not in the list, such as `TV`, is read letter by
  letter (ティーブイ). A plural of a listed word adds ズ.
- Any other word gets a rough reading from its spelling (kitchen → キッチン). It is
  only close, so such a word can show as `substitute` (a warning) although it was
  said correctly; it does not by itself make the take fail.

A cut-off Latin line still fails as `missing_end` (`Ready.` heard as レ is missing
でぃ). A Latin word heard as a different word also fails: when at least half of a
Latin word's sounds are substituted (`Lights on.` heard as ライツオフ), the
`substitute` issue is a `fail` and names the word. One sound off in a longer word
(ライス for Lights) stays a warning. Japanese words are compared exactly as before.

### Nonverbal sounds

Whisper often drops laughs and fillers, or writes them differently from the line.
These differences are reported as `info`, not as errors:

- **Interjections and fillers** on either side: words such as ふふ, うふふ, あはは,
  えへへ, ほら, えっと, うーん, and others the dictionary tags as interjections or
  fillers. Greetings, thanks, and yes or no (おはよう, ありがとう, はい, うん, いいえ)
  are words of the line and still count when missing.
- **Sound-event tags** in the line, such as `[笑い]`, `[くすくす笑い]`, `[ため息]`,
  `[吐息]`, `[あくび]`, `[咳払い]`, and `[息を吸う音]`. Whatever Whisper hears at the
  tag's position (for example a laugh written as ひひ) is accepted, up to the length
  of the tag's own reading. Style tags such as `[優しく]` describe how to speak and
  leave no such slot.

Only the nonverbal word or tag itself is forgiven. Anything beyond it counts normally,
so a cut-off word next to a filler is still reported as missing.

## Issues

| Issue | Severity | What it means |
| --- | --- | --- |
| `silent` | fail | No speech in the take: no 150 ms in total louder than −50 dBFS, an empty transcript, or only a phrase Whisper invents for silence (ご視聴ありがとうございました…) while it also doubts there is speech. |
| `frame_limit` | fail | Generation ran to the frame limit, so the take was cut off or kept talking. Raise the frame limit or shorten the line. |
| `missing_start` | fail from 2 kana, warn for 1 | The beginning of the line was not heard. |
| `missing_end` | fail from 2 kana, warn for 1 | The end of the line was not heard; the take may have stopped early. A take that stops right after its opening laugh counts here. |
| `missing_middle` | fail for a gap of 3 kana or more, or when all missing kana reach 20 % of the line (at least 3); otherwise warn | Sounds inside the line were not heard. |
| `extra` | fail when extra kana reach 25 % of the line (at least 4); otherwise warn | Whisper heard speech that is not in the line, such as a repeated phrase or a tag read aloud. |
| `substitute` | warn; fail when at least half of a Latin word's sounds differ | A different sound was heard in place: a mispronunciation, or a different reading of a kanji. For a word in Latin letters, half or more of it substituted means a different word was heard (ライツオフ for `Lights on.`). |
| `nonverbal_dropped` | info | A laugh, interjection, or filler in the line was not heard. Listen to confirm it is there. |
| `nonverbal_changed` | info | A nonverbal sound was heard differently, was added, or was heard at a sound-event tag. |
| `abrupt_end` | warn | The audio is still loud in its last 30 ms (above −35 dBFS) and speech runs to the very end, so the last sound may be cut. |
| `clipping` | warn | More than 0.1 % of samples are at full scale; the take may sound distorted. |
| `long_silence` | info | A pause longer than 1.2 s inside the take, or more than 1.0 s of silence at the end. |
| `high_pitch` | warn | The take's median pitch is above the configured limit. Only reported when a [pitch limit](#pitch) is set. |
| `unknown_tag` | info | An inline tag is not in the model's documented list and may be read aloud as text. |

Each issue has a one-line explanation. Where possible it also gives the kana
involved and the time range (in seconds) of the transcript segment that contains the
problem, so you can jump to it while listening. Signal checks (`abrupt_end`,
`clipping`, `long_silence`, `high_pitch`) use the raw take exactly as the Space
returned it, before trimming and normalization for playback.

## Pitch

A cloned voice can come out much higher than its reference, mostly on bright or
excited lines. Each result records the take's median pitch in Hz (`audio.pitch_hz`),
measured over the voiced part of the take, and how long that part is
(`audio.voiced_seconds`). Studio shows the pitch under the take's issues.

To be warned about high takes, set a limit in the configuration:

```toml
[response_check]
pitch_limit_hz = 450
```

A take whose median pitch is above the limit gets a `high_pitch` warning. There is no
default limit, because the right value depends on the voice. After changing it,
recheck the takes you want judged against the new limit.

Pitch needs at least 0.15 s of voiced sound. A shorter take, such as a single short
interjection, a laugh, or a whisper, has no pitch reading and never gets the warning.

## Read the diff

The diff shows the line and the transcript side by side, split into whole words with
punctuation kept on the word before it. Each piece is one of:

| Piece | Meaning |
| --- | --- |
| `equal` | Both sides sound the same, even if spelled differently (電気 and でんき). |
| `missing` | Words of the line that were not heard, completely or partly. |
| `extra` | Words that were heard but are not in the line. |
| `substitute` | The words were heard with a different sound. |
| `nonverbal` | A laugh, filler, or sound-event difference that was forgiven; shown apart from `missing`. |

Every piece that is not `equal` links to the issue that explains it. For example,
for the line ふふ、いい天気ですね。 heard as いい天気ですね。, the diff shows
`ふふ、` as nonverbal (linked to a `nonverbal_dropped` note) and the rest as equal,
and the take passes.

A whole word is marked even when only part of it differs. If 気分です is heard as
気, the piece 気分です。 is shown as missing against 気, and the issue names the
exact kana that are missing (ぶんです).

## Limits

- The checker trusts Whisper. A take that Whisper mishears can be flagged although it
  sounds right, and an unclear take can pass because Whisper guessed the line. Listen
  to every take you keep.
- Kanji with several readings can be read differently on the two sides, which shows
  as `substitute`.
- English words outside the built-in list get a rough reading from their spelling,
  so a correct take of such a word can warn. Write the line in katakana if the
  warning keeps coming back.
- Apart from the median pitch, the checker does not judge voice, emotion, or
  naturalness.

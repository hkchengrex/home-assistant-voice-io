# Drama 3 Japanese Space batch extension

An optional second generation backend beside OmniVoice. It runs
[Aratako/Drama-3-Japanese](https://huggingface.co/Aratako/Drama-3-Japanese), a
Japanese fine-tune of Fish Audio Drama 3, on a private ZeroGPU Space
(`size="large"`, half an RTX Pro 6000 Blackwell, 48 GB; the FP8 MoE experts keep
the 41.5 GB checkpoint within it). The OmniVoice Space and client are unchanged.

## Files and licenses

- `app.py` is derived from `Aratako/Drama-3-Japanese-Demo` revision
  `98c2982775e900ec6fc6966b887dc9d1159782fb`; `batched_generate.py` and
  `decode_kernels.py` are derived from `fishaudio/fish-speech` revision
  `541566932abbaebcb0a40e562a1f846738383f38`. All three stay under the Fish Audio
  Community License in `LICENSE` and are built with Fish Audio. Generating an
  assistant's own spoken replies is outside that license's "Hosted Service"
  definition; check the license before any commercial use.
- `batch_api.py` and `deploy.py` are Apache-2.0, like the rest of this repository.

## Deploy

Use a local Hugging Face login with write access (`hf auth login`); never commit
credentials, reference recordings or transcripts. An environment `HF_TOKEN`
overrides the saved login, so unset a read-only one in the deploying shell.

```powershell
uv sync --extra voice-clone
python deploy/huggingface/drama3-japanese/deploy.py --create
```

`--create` checks that the upstream demo is still at the pinned revision,
duplicates it as a private ZeroGPU Space, and uploads `app.py`, `batch_api.py`,
`batched_generate.py`, `decode_kernels.py` and `requirements.txt`. The requirements
are the demo's without its `spaces` pin, which conflicts with the version the
ZeroGPU builder installs.
For an existing Space, inspect its current commit and pass
`--expected-revision COMMIT` instead; the script refuses to overwrite changes made
since inspection. The first build downloads about 41.5 GB and may take a while.

## API

`/synthesize` is the upstream single-clip endpoint; it runs through the same GPU
task as a batch of one. `/synthesize_batch` takes a JSON list of 1–32 texts (300
characters each, 4800 total; inline tags such as `[優しく]` stay in the text), an
optional caption without square brackets (the prompt wraps it as `[caption]`),
temperature, top-p, top-k (at most 100), maximum frames per line (at most 1024,
about 47.5 s), a base seed (-1 draws one), and up to three reference clips (at
most 30 s each) with their exact transcripts.

A line can carry its own caption: send its item as `{"text": "...", "caption":
"..."}` instead of a string. That caption replaces the request's for this line,
and an empty one means none, so lines with different captions decode together in
one request at no extra cost:

```json
["おかえり。", {"text": "おかえり。", "caption": "元気な声"}, {"text": "おかえり。", "caption": ""}]
```

It returns 44.1 kHz mono PCM16 WAV files in input order and a JSON report with
reference-encoding, generation and GPU-task seconds, a `profile` of the decoding
phases, the GPU seconds reserved, the seconds spent getting a GPU
(`allocation_seconds`), and each line's seed, caption, frame count and finish reason
(`eos`, or `length` when cut off by the frame limit), the frame at which it first
drew end-of-speech (`first_eos_frame`) and how loud its end is (`tail_db`, see
below). Validation happens before allocation, and both endpoints share a one-job
queue.

**Quiet ending** (the last input of both endpoints, on by default; a client that
does not send it gets it on). The model sometimes draws end-of-speech while the
voice is still loud, so the take stops mid-sound. With quiet ending on, the Space
decodes the last 32 frames of a line each time it draws end-of-speech and lets it
end only when the power of its last two frames (93 ms) is at least 40 dB below
the loudest of those frames. Otherwise the line goes on with the frame it would
have drawn without end-of-speech, from the same sampling noise. A line that finds
no quiet ending within 16 frames (0.74 s) of its first end-of-speech, or before
the frame limit, ends at the quietest one it drew, so it is never cut earlier than
without the option. Off, every line ends at its first end-of-speech, as before.

Line `i` uses `base_seed + i`. Sampling noise is a function of the line's seed and
decode step, so repeating a request reproduces its takes. Rounding depends on how
many lines decode together, so a line can come out differently in a request of a
different size. Takes for the same request also changed once between two builds
of the Space with the same decoder, for a reason not identified, so keep the
audio of a take worth keeping rather than its seed. Seeds do not reproduce takes
made before batched decoding.

## How a request runs

- **Lines decode together.** `batched_generate.py` runs one decode step for up to
  16 lines, each with its own position, caches and seed. The prompt rows all lines
  share (system turn and references) are prefilled once. A request with more lines
  than fit takes several rounds in the same GPU task. How many fit depends on the
  rows a line needs (prompt plus frames): 16 lines up to 1024 rows, 8 up to 2048,
  4 up to 4096, 1 up to 8192.
- **Fused kernels.** `decode_kernels.py` runs each delta-rule update and each RMS
  norm of a decode step as one Triton kernel. The remaining step time is mostly
  reading expert weights, which is bound by memory bandwidth.
- **The codec decodes the lines together**, bounded so its activations fit beside
  the model.
- **Quiet-ending checks** decode 32 frames per line that drew end-of-speech, all
  such lines of a step in one codec call, while the other lines wait. The
  profile reports them as `end_checks` and `end_check_seconds`. They need no extra
  reservation: a line that is checked ends at most 16 frames after its first
  end-of-speech, far inside the frame limit the reservation assumes.
- **GPU time reserved** is what the request needs if every line runs to the frame
  limit: 12 s of setup, the decode steps of each round and the codec. A request
  that could not finish within 120 s is refused before allocation; send fewer
  lines or lower the frame limit.
- **ZeroGPU may start each GPU task in a new process.** It keeps a task's process
  only while it considers the GPU idle since the last request, which this Space
  cannot control. A new process costs about 3–9 s before the task starts and about
  2–3 s of first-use initialization inside it. Encoded references are therefore
  kept in the serving process, and the decode graph is recorded from a request's
  first step instead of from extra warm-up steps.

## Measured

The same eight mood-light lines (1.2–3.3 s each, cycled for longer batches), one
4.6 s reference, default sampling, on the 48 GB slice.

Before batched decoding (December 3, 2026): six 8-line batches took 11.6–14.6 s of
GPU time (about 0.9 s reference encoding, then about 1.6 s per line) and 26–32 s
of client wall time.

With batched decoding (December 4, 2026), reference already encoded:

| Lines | GPU task, process kept | GPU task, new process | Client wall |
| ----: | ---------------------: | --------------------: | ----------: |
| 1     | 1.4 s                  |                       | 3.6 s       |
| 8     | 2.0–2.1 s              | 4.0–4.9 s             | 7.3–15.6 s  |
| 16    | 2.4–3.4 s              | 4.3–4.6 s             |             |
| 32    | 4.9–5.0 s              | 6.8–7.4 s             | 15.7–16.2 s |

A reference not seen before adds about 1 s. In one GPU task, the stock decoder
took 11.1 s for the eight lines and the batched one 2.0 s. A decode step takes 16,
20, 23 and 27 ms for 1, 4, 8 and 16 lines; the stock decoder's takes 24 ms for one.
Every line ended at `eos`. Connection resets between this client and the Hub were
common, so the client retries transient connection failures.

Output is not bit-identical to the stock decoder, and cannot be: the model runs in
bfloat16, where accumulated rounding moves logits by a few units, so any change in
evaluation order (batch size alone is enough) changes which of two nearly tied
tokens wins. Checks made instead:

- On a small float32 model, batched decoding returns exactly the stock decoder's
  frames under greedy sampling, on CPU and CUDA, with and without the fused
  kernels (`tests/test_drama_batched_generate.py`).
- Given the stock decoder's own greedy frames as history, the batched decoder
  chose the same main token in 277 of 302 steps. Every other choice was within 4
  logits of the stock one, 14 of the 25 within 0.5.
- A Whisper large-v3 round trip of the eight lines gave the same result before
  and after: every word present, apart from the laugh in one line that Whisper
  drops in both.
- Line lengths have the same distribution: over 208 stock and 288 batched takes
  the eight lines averaged 382.3 and 387.1 frames, per-line medians differed by at
  most 3 frames, and takes far from their line's median (under 0.6x or over 1.6x,
  usually a line cut short) were 2.4% of the stock takes and 1.4% of the batched
  ones. Either decoder occasionally drops words, so review takes as before.
- The batched codec's waveforms differ from one-line decoding by at most 0.0012
  of full scale.

Live checks on December 4, 2026 (before batched decoding) covered a caption alone,
tags with one reference, and a caption with tags and three references: all lines
ended at `eos`, and a Whisper round-trip found no tag read aloud and no dropped
words.

Quiet ending (December 5, 2026): twelve short lines with three references,
temperature 1.0, top-p 0.9, top-k 30, base seed 100, each request made with the
option off and on. Off, the last 100 ms of a take sat 15–39 dB below its loudest
frame (−34 to −53 dBFS), 7 of 12 within 25 dB. On, 11 takes went on 1–3 frames
(46–139 ms) and ended 38–77 dB below it (−56 to −93 dBFS); the twelfth already
ended quietly and was unchanged. No line needed the 16-frame fallback. Up to the
original ending the waveforms differed by at most 0.0021 of full scale. The
checks took 0.35 s for 21 line-checks in an 8-line request (about 17 ms each) and
0.71 s for 9 in the first request after a restart, while the request's decode
steps grew by one.

## Tests

`tests/test_drama_space_batch.py` needs no model. `tests/test_drama_batched_generate.py`
needs PyTorch and a checkout of fish-speech at the pinned revision on `PYTHONPATH`,
and is skipped without them; its kernel tests also need CUDA and Triton.

## Client

```powershell
voice-io drama-generate --text-file lines.txt --output-dir drama-candidates `
  --reference ref.wav --reference-text "exact transcript" --confirm-upload
```

This only downloads candidates and a JSON report for review; it never publishes to
a playback library. `--caption` applies to every line; from Python,
`HuggingFaceDramaGenerator.generate_batch(captions=[...])` gives lines their own
(one entry per line: a caption, `""` for none, or `None` for the shared one).
`--no-quiet-ending` (`quiet_ending=False` from Python) turns quiet ending off. The client fetches the clips of a batch over shared
connections, several at a time. Asset processing trims and normalizes but keeps the
44.1 kHz rate, so resample approved takes first if a library expects another rate.

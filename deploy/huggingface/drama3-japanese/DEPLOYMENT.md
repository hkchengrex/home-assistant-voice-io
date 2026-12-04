# Drama 3 Japanese Space batch extension

An optional second generation backend beside OmniVoice. It runs
[Aratako/Drama-3-Japanese](https://huggingface.co/Aratako/Drama-3-Japanese), a
Japanese fine-tune of Fish Audio Drama 3, on a private ZeroGPU Space
(`size="large"`, half an RTX Pro 6000 Blackwell, 48 GB; the FP8 MoE experts keep
the 41.5 GB checkpoint within it). The OmniVoice Space and client are unchanged.

## Files and licenses

- `app.py` is derived from `Aratako/Drama-3-Japanese-Demo` revision
  `98c2982775e900ec6fc6966b887dc9d1159782fb` and stays under the Fish Audio
  Community License in `LICENSE`. It is built with Fish Audio. Generating an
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
duplicates it as a private ZeroGPU Space, and uploads `app.py`, `batch_api.py` and
`requirements.txt`. The requirements are the demo's without its `spaces` pin, which
conflicts with the version the ZeroGPU builder installs.
For an existing Space, inspect its current commit and pass
`--expected-revision COMMIT` instead; the script refuses to overwrite changes made
since inspection. The first build downloads about 41.5 GB and may take a while.

## API

`/synthesize` is the unchanged upstream single-clip endpoint. `/synthesize_batch`
takes a JSON list of 1–8 texts (300 characters each, 1200 total; inline tags such
as `[優しく]` stay in the text), an optional caption without square brackets (the
prompt wraps it as `[caption]`), temperature, top-p, top-k, maximum frames per line (at most 1024, about
47.5 s), a base seed (-1 draws one), and up to three reference clips (at most
30 s each) with their exact transcripts. Drama 3 decodes one sequence at a time,
so the lines are generated sequentially inside one GPU allocation that reuses the
encoded references. Line `i` uses `base_seed + i`, so any take can be reproduced.

It returns 44.1 kHz mono PCM16 WAV files in input order and a JSON report with
reference-encoding, generation and GPU-task seconds, plus each line's seed, frame
count and finish reason (`eos`, or `length` when cut off by the frame limit).
The GPU allocation is `20 + 6 × lines` seconds, capped at 120. Validation happens
before allocation, and both endpoints share a one-job queue.

## Measured

On December 3, 2026, six 8-line mood-light batches (one reference each, 0.9–3.1 s
lines) took 11.6–14.6 s of GPU time (about 0.9 s reference encoding, then about
1.6 s per line) and 26–32 s of client wall time on the 48 GB slice. Every line
ended at `eos`. Connection resets between this client and the Hub were common, so
the client retries transient connection failures.

Live checks on December 4, 2026 covered a caption alone, tags with one reference,
and a caption with tags and three references: all lines ended at `eos`, and a
Whisper round-trip found no tag read aloud and no dropped words.

## Client

```powershell
voice-io drama-generate --text-file lines.txt --output-dir drama-candidates `
  --reference ref.wav --reference-text "exact transcript" --confirm-upload
```

This only downloads candidates and a JSON report for review; it never publishes to
a playback library. Asset processing trims and normalizes but keeps the 44.1 kHz
rate, so resample approved takes first if a library expects another rate.

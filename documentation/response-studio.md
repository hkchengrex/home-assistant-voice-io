# Response Studio

Use **Response generation** in the local Studio to write reply lines, generate takes
with the [Drama 3 Japanese Space](response-generation.md), read the automatic check of
every take, and choose which takes enter playback. This is separate from
command-recognition training.

An agent can do the same work from the command line with `voice-io responses …`
([agent guide](response-agents.md)) on the same workspace while Studio is open; the
workspace is the hand-off between the two. Agents never publish: publishing to
playback is done only here.

## Start Studio

Install the optional clients from the repository checkout. The `check` extra adds the
local take checker (faster-whisper and a Japanese tokenizer); Studio starts and
generates without it, but then takes stay unchecked.

```shell
python -m pip install -e ".[capture,voice-clone,check]"
voice-io --config voice-data/commands.toml --recordings voice-data/recordings studio
```

Open `http://127.0.0.1:8765/responses`. The page does not need a microphone. Keep
Studio on its default loopback address; it is a local tool, not an authenticated web
service.

!!! warning "References and lines are uploaded"
    Generating sends the selected reference recordings, their transcripts, the
    caption and the lines to the Hugging Face Space. Use a voice only with the
    speaker's permission. Saving a reference stays local; checking is local.

## Lines

Choose a response group, then add or edit lines. A new workspace starts with no lines.
Commands sharing a response group share its lines. Adding a line whose exact text is
already active in the group reuses it.

Lines may carry inline delivery tags in square brackets, such as `[優しく]` (a style)
or `[くすくす笑い]` (a sound). The tag palette lists the documented tags; Studio
warns about a tag it does not know, because the model may read it aloud. Tags cannot
be nested, and a line needs words besides its tags. Lines are 1–300 characters.

**Archive** hides a line from generation without deleting its takes; **Show archived**
lets you restore it. Editing a line never relabels old audio: each take keeps the text
it was generated with.

## References

Use up to three references per run from the workspace's reference library. Each is a
recording of the target speaker with its **exact transcript** (at most 300 characters);
a reference without a transcript is listed but cannot be used until you add one.

Upload 1–20 seconds, at most 10 MB: WAV (including 24-bit, 32-bit and floating
point), MP3, M4A/AAC, FLAC, OGG, WebM or AIFF. Studio converts it locally to mono
24 kHz 16-bit WAV with PyAV (part of the `voice-clone` extra) without trimming it; the
preview and the uploaded reference are the same file. An invalid upload changes
nothing. Rename, re-transcribe, play or archive references at any time; archiving a
reference removes it from the form.

## Controls

Every control applies to one run and is stored with each take, so any take's
controls can be reused exactly. There are no presets.

| Control | Range | Notes |
| --- | --- | --- |
| References | 0–3, in order | Sent in the order chosen, each with its transcript |
| Caption | ≤ 300 characters, no square brackets | Describes the voice and delivery for every line in the run |
| Temperature | greater than 0, at most 2 | Default 1.0 |
| Top-p | greater than 0, at most 1 | Default 0.9 |
| Top-k | 1–100 | Default 30 |
| Max frames | 1–1024 | Per line; one frame is 2048/44100 s (512 ≈ 24 s). A take that reaches it is cut off |
| Seed | −1 (random) or 0–4294967295 | A fixed seed S gives the n-th take of the run (from 0) seed S + n |
| Takes | 1–8 per selected line | |

Studio remembers the form between visits; the command line never reads or changes it.

The form gives one caption to every line of a run. A job can also give each group or
line its own caption; such jobs are made from the command line (`--group-caption`,
`--line-caption`, see [Generate responses as an agent](response-agents.md#captions-per-group-or-line)).
Studio shows them like any other job: the job lists its distinct captions, and each
take shows the exact caption it was made with.

## Generate

Select lines, set the controls and choose **Generate**. A job
holds 1–32 lines and at most 64 takes. Studio sends it to the Space in calls of up to
16 lines, as many as fit the Space's GPU time budget: long references and a high max
frames mean fewer lines per call. Each take is saved twice: the Space's WAV exactly as
received (44.1 kHz, for the checker) and a playback copy whose leading silence is
trimmed, whose silent pauses inside the line (below −70 dBFS, so a word's decay stays)
are shortened to 0.4 s, and whose level is normalized. The copy starts 20 ms before
the first sound above −50 dBFS, so a quiet breath, sigh or soft consonant that opens
the line stays. The ending is never cut. The level is set from the speech as a small
speaker plays it: its RMS above a 400 Hz high-pass is brought to −21 dBFS (never
lifting the peak above −1 dBFS), so a low hum plays as loud as a bright word. The
audio itself is not filtered. A
**long pause** in a take's check refers to the raw take, so the playback copy may no
longer have it. A near-silent take that cannot be normalized is
kept as it is and marked unprocessed; its check calls it silent.

One job runs at a time per workspace, because the Space runs one call at a time and
its quota is shared. Further jobs wait in the order they were created, whichever
process queued them, and the page says when your job waits behind an agent's run (or
the other way round). **Cancel** stops a queued job at once, or a running job after
the call in flight; the takes already received are kept.

If a job fails or is interrupted, its finished takes stay. **Retry** generates only
the unfinished lines, with the same controls (a fixed seed continues where it stopped)
and each line's own caption.
Nothing is ever retried or re-rolled automatically, so quota is spent only when you or
an agent asks.

## Checking

Every Drama take is checked locally, oldest first: faster-whisper large-v3 transcribes
the raw take, the transcript is compared with the line in kana, and the audio is
checked for silence, clipping, an abrupt end, long pauses, the frame limit and, when a
limit is configured, a high pitch. A take
gets **pass**, **warn** or **fail**, a word-level diff of what was heard against the
line, and the issues located in the line. Differences in laughs, sighs and fillers are
shown separately and do not fail a take. See [how checking works](take-checking.md).

The model is downloaded on first use and runs on the CPU by default; choose **cuda**
in the checker settings to use a GPU (on Windows the `check` extra brings the CUDA
libraries it needs). If CUDA cannot run, the checker reports itself unavailable rather
than switching to the CPU. **Recheck** queues a take again (its last result
stays visible until the new one replaces it); upgraded OmniVoice takes can be
rechecked too. The checker status shows whether it is loading, checking, idle or
unavailable; without the `check` extra it says how to install it, and takes wait as
**queued** until a process that can check picks them up.

## Replace failed takes

**Replace failed takes** on a job creates a new job with one take per failed take,
new random seeds, and the job's controls unless you change them; each replacement keeps
the caption of the take it replaces. Each replacement is linked to the take it
replaces. **Regenerate** does the same for the takes you select, in any review state,
with the form's controls (its caption included). **More like this** makes more takes of
one line with a take's controls, caption included, and new seeds.

## Review

Play each take, then **Keep** or **Reject** it, rate it 1–5 and write a note. Ratings
and notes never change the review, and agents read them on their next round. Select
several takes for bulk review. Pause any live listener before playing previews near
its microphone. **Blind mode** hides the controls and check results while you listen.

## Compare

The comparison table groups takes made with identical references, caption, sampling
and max frames (the seed is not part of a group), with their check results, ratings
and reviews, so you can see which controls work best. Each take counts with the caption
it was made with, so the lines of a job with several captions fall into several groups.
**Copy controls** puts a take's controls into the form for the next run.

## Publish

**Publish kept takes** adds the kept, unpublished takes of the current group to
playback, as `<prefix>_studio_<id>.wav` in the assets folder. Pending and rejected
takes never enter playback, existing clips are never overwritten, and a published
take's review cannot change until it is removed. **Remove from playback** deletes the
playback copy (keeping a backup) and refuses if the file changed outside Studio. A
managed listener is refreshed after publication; otherwise restart the listener
yourself. Command-line library publishing preserves these Studio-managed clips.

## Keyboard

Shortcuts act on the selected take (click it or press N) and are ignored while you
type in a field. Press **?** or choose **Keyboard shortcuts** to show the list.

| Key | Action |
| --- | --- |
| N, or ↓ while a take has focus | Next take |
| P, or ↑ while a take has focus | Previous take |
| Space | Play or pause the selected take |
| K | Keep, then move to the next take |
| R | Reject, then move to the next take |
| U | Back to awaiting review |
| 1–5 | Rate |
| 0 | Clear the rating |
| E | Edit the note: Enter saves, Shift+Enter adds a line, Esc returns to the take |
| ? | Show or hide the shortcut list |

## Working alongside agent CLI runs

Studio and any number of `voice-io responses` runs may use one workspace at the same
time. Takes, checks, reviews, ratings and notes made elsewhere appear on the page
within a few seconds without a reload, and the page shows which processes are active
("this Studio", "agent CLI run").

- Every change is written under a lock shared by all processes, and each process
  re-reads the workspace when another one changed it, so no change is lost.
- Each process owns the jobs it queued and the checks it is running, and announces
  itself every 10 s. When a process stops (closed, crashed, or silent for 90 s), its
  queued and running jobs become **interrupted** (never replayed; retry them
  explicitly) and its running checks return to the queue, where Studio picks them up.
- Studio checks any queued take, including takes an agent left unchecked; an agent run
  checks its own takes. No take is checked twice.
- **Cancel** works on any process's job.

## Storage and recovery

Closing the browser does not stop a job while Studio runs. Defaults beside the
recordings directory:

```text
voice-data/
  commands.toml
  recordings/
  assets/                         # published playback files
  response-studio/
    workspace.json                # lines, references, controls, jobs, takes, checks, reviews
    workspace.lock                # shared lock (contents unused)
    processes/                    # one file per running Studio or agent process
    references/                   # converted reference recordings
    candidates/                   # <id>.raw.wav as received, <id>.wav for playback
    unpublished/                  # backups of removed playback copies
```

Use `studio --assets PATH --response-workspace PATH` to override these locations.
Back up these folders privately; references, transcripts, generated audio and review
history do not belong in the public source repository. The default `response-studio/`
directory is ignored by Git.

A workspace from an earlier version (OmniVoice) is upgraded when first opened: the old
file is kept as `workspace.v1.backup.json`, its reference becomes "Reference 1" with
the old reference text as its transcript, and its takes stay playable, reviewable and
publishable (marked unchecked). OmniVoice jobs cannot be retried; Studio now generates
with Drama only. An older Studio refuses the upgraded workspace without changing it.

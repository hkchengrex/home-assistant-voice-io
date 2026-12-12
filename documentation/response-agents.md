# Generate responses as an agent

This page is for an AI agent (or a script) that creates spoken response takes from the
command line while a person reviews them in Studio. Read it from top to bottom before
running anything.

`voice-io responses` works on the same response workspace as the Studio **Responses**
page, through the same code, so both can be open at once: takes you generate appear in
Studio while you work, and the verdicts, ratings and notes the user gives in Studio
appear in your `status` output. The workspace folder is the hand-off between you and
the user.

## Rules

- **Never publish.** The CLI has no publish command on purpose. Putting a take into
  playback is the user's decision, made in Studio.
- **Never upload a reference voice without the user's permission.** A run that uses
  references sends their audio to the Hugging Face Space and needs `--confirm-upload`.
  Add that flag only after the user has told you the speaker agreed.
- **Always pass the user's workspace** with `--response-workspace`. There is no default,
  so you cannot end up in a different workspace from the user's Studio by accident. Ask
  the user for the path if you don't know it. Do not pass `--create-workspace` unless
  the user asked for a new workspace; without it a mistyped path is refused.
- **Run one `generate` at a time.** The Space runs one call at a time and the quota is
  shared, so a second `generate` (yours or Studio's) only waits for the first.
- **Spend quota deliberately.** Nothing is regenerated automatically. Replacing failed
  takes is a command you choose to run; say in your report how many takes you generated.

## Before you start

The response commands need the `voice-clone` extra; automatic checking also needs the
`check` extra (faster-whisper and a Japanese tokenizer). From a checkout:

```shell
python -m pip install -e ".[capture,voice-clone,check]"
```

The first check downloads the Whisper `large-v3` speech model (about 3 GB) from Hugging
Face; later runs use the local copy. Checking runs on the CPU with at most 4 threads.
Pass `--device cuda` to `generate` or `check` only if the user says CUDA works on this
machine. If the checker can't load, `generate` stops before spending any quota and
prints the install hint; `--no-check` generates anyway and leaves the takes for Studio
or a later `check`.

## How every command behaves

Every command has the same shape. The global `--config` comes before `responses`; the
other options can go anywhere after it:

```text
voice-io --config CONFIG responses COMMAND [OPTIONS] --response-workspace WORKSPACE --json
```

The examples below use `voice-data/commands.toml` and `voice-data/response-studio`;
replace them with the user's paths. Replace the uppercase placeholders (`LINE_ID`,
`REFERENCE_ID`, `JOB_ID`, `TAKE_ID`, `REQUEST_ID`, `REVISION`) with values from earlier
JSON output. Ids are 32 lowercase hex characters. On PowerShell, put each command on one
line or replace each trailing `\` with a backtick.

- With `--json`, stdout is exactly one JSON document, and it always has `"workspace"`,
  the absolute workspace path. Progress and warnings go to stderr. Without `--json` the
  output is plain text for people.
- Exit code `0`: success. `2`: a usage or validation error; nothing was changed or spent;
  the JSON is `{"workspace": ..., "error": "..."}`. `1`: a remote or system failure (the
  Space failed, the checker could not load, the workspace stayed busy, Ctrl-C); the JSON
  has `"error"` and, for `generate`, the job and the takes that were saved. While
  `generate` waits for its job, a briefly busy workspace only delays it.
- A take whose check failed is **not** an error: `generate` still exits 0.
- Nothing is interactive. Japanese text is printed as UTF-8; if the console cannot
  show it, set `PYTHONUTF8=1`. JSON then falls back to `\u` escapes and stays valid.

## The loop

### 1. Look at the workspace

```shell
voice-io --config voice-data/commands.toml responses status --response-workspace voice-data/response-studio --json
```

The document has `revision`, `groups` (response groups from the configuration, with
the commands that use them), `phrases` (lines), `references`, `controls` (the Studio
form; the CLI never uses it), `checker`, `jobs` and `takes`. Archived lines and
references are hidden unless you add `--include-archived`. Narrow the output with
`--group lights_on`, `--job JOB_ID` or `--take TAKE_ID TAKE_ID_2`.

### 2. Add references (only with permission)

A reference is a 1–20 second clip of the target speaker with its exact transcript
(at most 300 characters). It is converted and stored locally; nothing is uploaded yet.

```shell
voice-io --config voice-data/commands.toml responses references add voice-data/references/calm.wav \
  --transcript "これはテスト用の参照音声です。" --name "Calm voice" \
  --response-workspace voice-data/response-studio --json
```

The output is `{"reference": {"id", "name", "transcript", "seconds", ...}}`. Fix a
transcript or name with `references edit`, hide a reference with `references archive`
(`--restore` brings it back):

```shell
voice-io --config voice-data/commands.toml responses references edit REFERENCE_ID --transcript "正しい書き起こしです。" --response-workspace voice-data/response-studio --json
```

### 3. Add lines

Lines belong to a response group (`groups[].name` in `status`). Write them in Japanese;
put inline delivery tags such as `[優しく]` or `[くすくす笑い]` in the text where they
apply. List the documented tags with:

```shell
voice-io drama-generate --list-tags
```

Add one or more lines; an exact duplicate in the group is reused, not added twice:

```shell
voice-io --config voice-data/commands.toml responses lines add --group lights_on \
  --text "電気をつけますね。" "[優しく]はい、つけました。" \
  --response-workspace voice-data/response-studio --json
```

Or from a UTF-8 file with one line per non-empty line:

```shell
voice-io --config voice-data/commands.toml responses lines add --group lights_on \
  --text-file voice-data/lines/lights_on.txt --response-workspace voice-data/response-studio --json
```

The output is `{"phrases": [...], "unknown_tags": {"<line id>": ["tag", ...]}}`. An
unknown tag may be read aloud: fix the line with `lines edit` or confirm the tag with
the user. `lines archive LINE_ID` hides a line from generation without deleting its
takes.

```shell
voice-io --config voice-data/commands.toml responses lines edit LINE_ID --text "電気をつけました。" --response-workspace voice-data/response-studio --json
```

### 4. Generate

`generate` creates a job, runs it in your process, checks every take, and returns when
all of that is done. It prints `{"job": ..., "takes": [...]}` with the job's takes in
their final state.

```shell
voice-io --config voice-data/commands.toml responses generate --group lights_on \
  --text "電気をつけますね。" "[優しく]はい、つけました。" \
  --reference REFERENCE_ID --caption "落ち着いた優しい女性の声" --takes 2 \
  --confirm-upload --request-id REQUEST_ID \
  --response-workspace voice-data/response-studio --json
```

Choose what to generate with exactly one of:

| Option | Generates |
| --- | --- |
| `--group G --text T …` or `--group G --text-file F` | the lines (found or created in the group), `--takes` each |
| `--phrase LINE_ID …` | existing lines, `--takes` each; they may come from several groups |
| `--like TAKE_ID [--takes N]` | more like this take: its controls, new random seeds |
| `--replace TAKE_ID …` | one new take per given take (linked by `replaces`), new random seeds |
| `--replace-failed JOB_ID` | one new take per take of that job whose check failed: its controls, new seeds |
| `--retry JOB_ID` | the unfinished lines of a failed, interrupted or cancelled job, with its controls |

Controls are explicit on every run. Each flag you leave out takes the built-in default
below, never what the user last typed in Studio, so the same command always means the
same thing. `--like` and `--replace-failed` start from the source's controls instead,
and the flags you give override them. `--like`, `--replace` and `--replace-failed` also
keep each take's own caption (see [Captions per group or line](#captions-per-group-or-line)).
The resolved controls are in `job.controls` and in every take's `settings`.

| Flag | Default | Range and meaning |
| --- | --- | --- |
| `--reference ID …` | none | 0–3 references, sent in this order; needs `--confirm-upload` |
| `--caption` | empty | voice and style description, at most 300 characters, no square brackets; for every line without a group or line caption |
| `--group-caption GROUP CAPTION` | none | the caption of that group's lines; repeat once per group |
| `--line-caption LINE_ID CAPTION` | none | the caption of that line, over its group's; repeat once per line |
| `--temperature` | 1.0 | above 0, at most 2; higher is more varied |
| `--top-p` | 0.9 | above 0, at most 1 |
| `--top-k` | 30 | 1–100 |
| `--max-frames` | 512 | 1–1024 per line; one frame is about 46 ms, so 512 is about 24 s |
| `--seed` | -1 | -1 random; a fixed seed S gives the i-th take of the job seed S + i |
| `--takes` | 1 | 1–8 takes per line |

A job holds 1–32 lines and at most 64 takes. `--like`, `--replace` and
`--replace-failed` always use new random seeds, so `--seed` is refused with them.

#### Captions per group or line

A caption describes the voice and delivery, and the right one depends on the line: a
welcome may be bright and a good-night soft. Give each group (or line) its own caption
and generate them all in one job; lines with different captions still go to the Space
together, in one call where they fit. For each line the most specific caption wins:

1. `--line-caption LINE_ID CAPTION` for that line;
2. `--group-caption GROUP CAPTION` for the line's group;
3. `--caption`;
4. otherwise: the caption of the take being replaced or varied (`--like`, `--replace`,
   `--replace-failed`), or none for new lines.

An empty caption (`""`) means no caption for those lines. A group or line caption must
match a line of the job, and each group or line may be named once. `--retry` keeps
each remaining line's caption and accepts no caption flags.

Lines from several groups are generated together with `--phrase`. For example, one line
from each of four groups, each group with its own caption, three references in this
order, fixed seed 100, one take each:

```shell
voice-io --config voice-data/commands.toml responses generate \
  --phrase LINE_ID LINE_ID_2 LINE_ID_3 LINE_ID_4 \
  --group-caption welcome "明るく親しみやすい若い女性の声。" \
  --group-caption good_night "落ち着いた優しい若い女性の声。穏やかで、少しゆっくりした話し方。" \
  --group-caption lights_on "落ち着いた優しい若い女性の声。" \
  --group-caption bye "明るく親しみやすい若い女性の声。自然で軽やかな話し方。" \
  --reference REFERENCE_ID REFERENCE_ID_2 REFERENCE_ID_3 --seed 100 --takes 1 \
  --confirm-upload --response-workspace voice-data/response-studio --json
```

The fixed seed counts across the whole job: the i-th take gets seed 100 + i whichever
group it belongs to.

Every take's `settings.caption` is the exact caption that take used, so comparing the
`settings` of takes still tells which controls work. When a job's lines have different
captions, `job.controls.captions` lists the caption of each entry of `job.entries`, in
order, and `job.controls.caption` is the default for lines without their own: `--caption`,
or the source job's caption for `--replace-failed` and `--retry`. When
they all share one caption, `captions` is absent and `caption` is that caption.

While you wait, stderr says what is happening, for example that another job (from
Studio or another agent) is running and yours starts after it. The command has no
time limit of its own: run it in the background if your tool times out. If you get cut
off, run the **same command with the same `--request-id`** again: you get the same job
back instead of paying twice. Without `--request-id` each run is new. Ctrl-C asks the
job to stop after the chunk in flight, then exits 1 with the takes saved so far.
`cancel JOB_ID` does the same for any job, including one started elsewhere.

```shell
voice-io --config voice-data/commands.toml responses cancel JOB_ID --response-workspace voice-data/response-studio --json
```

### 5. Read the checks

Each take carries the automatic check. The fields to read:

| Field | Meaning |
| --- | --- |
| `id`, `text`, `group` | the take and the line exactly as generated |
| `check_state` | `done`, `queued` (not checked yet), `running`, `error` (see `check_error`), `skipped` (old takes) |
| `check.status` | `pass`, `warn` or `fail` |
| `check.issues[]` | `kind`, `severity` and a one-sentence `detail`, e.g. `missing_end` / `fail` |
| `check.heard_text`, `check.diff` | what the speech recognizer heard, and a word-level diff against the line |
| `check.audio.pitch_hz` | the take's median pitch in Hz, or `null` when too little of it is voiced; above the configured limit it is a `high_pitch` warning |
| `generation` | `seed`, `finish_reason` (`length` means it hit `--max-frames`), `frames`, `audio_seconds` |
| `settings` | the exact controls of this take |
| `audio_path` | the take's WAV file |

The issue kinds and their thresholds are described in [Take checking](take-checking.md).
A check is a hint, not a verdict: a `pass` can still sound wrong and a dropped laugh is
only `info`. The user decides by listening.

If takes stayed `queued` (you used `--no-check`, or a run was stopped), check them:

```shell
voice-io --config voice-data/commands.toml responses check --response-workspace voice-data/response-studio --json
```

`check --take TAKE_ID …` checks (or rechecks) just those takes. The output is
`{"checked": n, "takes": [...]}`.

### 6. Replace failed takes

Replace every failed take of a job once, with new seeds and otherwise the same
controls (add flags to change some of them, such as a larger `--max-frames` after a
`frame_limit` failure):

```shell
voice-io --config voice-data/commands.toml responses generate --replace-failed JOB_ID \
  --confirm-upload --response-workspace voice-data/response-studio --json
```

The new takes have `replaces` set to the take they replace; the old take gets
`replacement_id`. Do not loop on this: if a line keeps failing, change the line, its
tags or the controls, or report it to the user.

### 7. Hand over to the user

Tell the user what you generated and what to review: the group, the job ids, how many
takes passed, warned and failed, and anything you could not fix. Then ask them to open
Studio on the **same workspace**, for example:

```shell
voice-io --config voice-data/commands.toml --recordings voice-data/recordings studio --response-workspace voice-data/response-studio
```

and the **Responses** page at `http://127.0.0.1:8765/responses` (use the user's own
launcher or port if they have one). In Studio they listen, keep or reject, rate 1–5,
write notes, fine-tune and publish. Studio picks up your takes live; there is no need to
stop it while you generate.

### 8. Read the user's verdicts

```shell
voice-io --config voice-data/commands.toml responses status --group lights_on --response-workspace voice-data/response-studio --json
```

For each take read `status` (`pending`, `kept`, `rejected`; `rejected_by` is `"user"`
when the user rejected it), `rating` (1–5 or `null`), `note` and `published`. Notes say
what to change ("too fast", "try a calmer caption"). Compare the `settings` of the takes
the user kept with those they rejected to see which controls work.

To see whether anything changed since you last looked, pass the `revision` you read:

```shell
voice-io --config voice-data/commands.toml responses status --since REVISION --response-workspace voice-data/response-studio --json
```

It prints `{"changed": false, "revision": ...}` when nothing changed, otherwise the full
status with `"changed": true`.

### 9. Adjust and repeat

Change what the notes ask for and generate again: new lines, `--like TAKE_ID` for more
of a kept take, or `--replace TAKE_ID` with the controls you want for rejected takes
(`--replace` starts from the built-in defaults, so give every control you need again,
copying them from the take's `settings`; only the caption is kept from each replaced
take unless you give a caption flag):

```shell
voice-io --config voice-data/commands.toml responses generate --like TAKE_ID --takes 3 \
  --confirm-upload --response-workspace voice-data/response-studio --json
```

```shell
voice-io --config voice-data/commands.toml responses generate --replace TAKE_ID TAKE_ID_2 \
  --reference REFERENCE_ID --caption "ゆっくり話す落ち着いた声" --temperature 0.8 \
  --confirm-upload --response-workspace voice-data/response-studio --json
```

Then go back to step 5.

## Recording your own review

You may record a verdict when the user asks you to, or note what you noticed for them.
Ratings and notes never change the review status, and you cannot change the review of a
published take.

```shell
voice-io --config voice-data/commands.toml responses review --status rejected --take TAKE_ID TAKE_ID_2 --response-workspace voice-data/response-studio --json
```

```shell
voice-io --config voice-data/commands.toml responses rate --take TAKE_ID --rating 2 --note "Ends abruptly." --response-workspace voice-data/response-studio --json
```

`review --status` accepts `kept`, `rejected` or `pending`. `rate` takes `--rating 1-5`
or `--clear`, and `--note` (an empty string clears it); a flag you leave out keeps its
current value.

## Command summary

| Command | Output with `--json` (besides `workspace`) |
| --- | --- |
| `status [--group G] [--job J] [--take T …] [--since REVISION] [--include-archived]` | `changed`, `revision`, `groups`, `phrases`, `references`, `controls`, `checker`, `jobs`, `takes` |
| `lines add --group G (--text T … \| --text-file F)` | `phrases`, `unknown_tags` |
| `lines edit ID --text T` | `phrase`, `unknown_tags` |
| `lines archive ID [--restore]` | `phrase` |
| `references add AUDIO --transcript T [--name N]` | `reference` |
| `references edit ID [--name N] [--transcript T]` | `reference` |
| `references archive ID [--restore]` | `reference` |
| `generate …` | `job`, `takes` |
| `check [--take T …] [--device cpu\|cuda]` | `checked`, `takes` |
| `review --status kept\|rejected\|pending --take T …` | `takes` |
| `rate --take T [--rating 1-5 \| --clear] [--note TEXT]` | `take` |
| `cancel JOB` | `job` |

Takes and references also carry `audio_path`, the absolute path of their WAV file.
`voice-io responses COMMAND --help` lists every option.

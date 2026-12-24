# Configuration

`commands.toml` describes what can be recognized and how the local listener behaves. It should contain no credentials or private automation endpoints.

## Minimal example

```toml
[recognizer]
sample_rate = 16000
max_distance = 3.6
min_margin = 0.03
top_k = 2

[start_phrase]
enabled = true
utterance = "Hello house"
target_samples = 15
command_timeout_seconds = 3.0

[commands.lights_on]
description = "Turn on the room lights"
utterance = "Lights on"
target_samples = 10
intent_group = "day_lighting"
response = "lights_on"

[responses]
lights_on = "lights_on"
```

## Recognition settings

| Setting | Purpose | Default |
| --- | --- | --- |
| `sample_rate` | Audio sample rate used for recordings and matching. | `16000` |
| `max_distance` | Largest template distance that can be accepted. Lower is stricter. | `4.0` |
| `min_margin` | Required separation from the runner-up. Higher is stricter. | `0.12` |
| `min_bank_margin` | Minimum separation from the median distance to individual templates. Applies to commands only. | `0.0` (off) |
| `top_k` | Number of nearest templates combined for each command. | `3` |
| `command_template_limit` | Candidates per command in Studio and the continuous listener. `0` compares every template with DTW; positive values use a faster approximate shortlist that can omit good matches. Does not change wake matching. | `8` |

Use `voice-io calibrate` to choose a sensible starting distance for your own recordings.

**Comparing a command with the whole bank**

A command can beat the runner-up while sounding much like most of the saved
examples. To reject those cases, set `min_bank_margin` between 0 (off) and 1
(exclusive). For example, `0.08` requires the winning top-k mean distance to be
at least 8% below the median distance across the templates compared for that
query. The absolute distance and runner-up requirements still apply. A zero
median provides no separation and fails an enabled check.

Every compared recording counts once, including rejection examples. With a
shortlist, only selected templates count. Use `command_template_limit = 0` to
compare the full bank in Studio and continuous listening, as the one-shot CLI
does. Recheck settings on held-out commands and unrelated speech after changing
the bank or its limits. Calibration alone does not tune this margin.

## Commands

Each `[commands.name]` entry has:

- `utterance`: the phrase shown while recording.
- `description`: a human-readable explanation.
- `target_samples`: the desired number of examples.
- `intent_group`: the logical action shared by alternate phrases.
- `response`: an optional key from `[responses]`.

Names, intent groups, and response keys may contain letters, numbers, `_`, and `-`.

## Start phrase

The `[start_phrase]` section has its own distance, margin, and `top_k` because wake recognition is a different decision from command recognition. It also controls:

- `command_timeout_seconds`: how long to wait for the command after waking.
- `min_audio_seconds` and `max_audio_seconds`: accepted wake-phrase duration.
- `min_command_audio_seconds`: shortest command evaluated after waking.
- `response`: optional local acknowledgment.

## Calibration and negative examples

`[calibration]` describes unrelated phrases used to measure rejection. Record varied speech under `_not_command`. The continuous listener and Studio reject a command if this group scores as well as or better than the command, even with `min_margin = 0`.

## Local control events

`[control_events]` can map loopback-only HTTP paths to response groups when `run --control-port` is enabled:

```toml
[control_events]
"/welcome" = "welcome"
```

The server binds to `127.0.0.1`. Treat it as local process coordination, not a network API.

## Response take checks

`[response_check]` holds limits for the [automatic check](take-checking.md) of generated
response takes. Both Studio and `voice-io responses` read it.

```toml
[response_check]
pitch_limit_hz = 450
```

`pitch_limit_hz` is the highest median pitch a take may have before its check warns
with `high_pitch`. Leave it out for no limit. The right value depends on the voice:
listen to a few takes, read their pitch in Studio, and set the limit just below the
ones that sound too high.
## Command PCEN tuning

PCEN reduces the impact of steady room noise, microphone gain, and speaker
distance before matching a command. Leave its settings at their defaults unless
recordings from the actual listening position show a repeatable problem. These
optional `[recognizer]` keys apply consistently to command templates, CLI
queries, Studio, and the command phase after a wake; wake-phrase features are
unchanged.

```toml
[recognizer]
# Defaults; change only one value at a time.
pcen_smoothing = 0.05
pcen_alpha = 0.98
pcen_high_order_weight = 1.0
```

| Setting | Default and range | Effect of increasing it |
| --- | --- | --- |
| `pcen_smoothing` | `0.05`; greater than 0 and at most 1 | Makes the energy baseline follow new sound levels more quickly. Lower values adapt more gradually. |
| `pcen_alpha` | `0.98`; between 0 and 1 | Applies stronger normalization for recent per-frequency energy levels. |
| `pcen_high_order_weight` | `1.0`, between 0 and 1 | Gives more weight to fine spectral detail. The default weights every cepstral order equally. |

Lowering `pcen_high_order_weight` emphasizes the broad spectral envelope.
Weights decrease linearly from 1 at the first coefficient to the configured
value at the last, then scale to unit root mean square. This applies to both
the normalized coefficients and their deltas, including rejection templates.
Recalibrate the acceptance settings after changing the weights.

Tune safely:

1. Keep the defaults as a baseline and collect examples in the location and with
   the microphone used for normal listening.
2. Change one setting by a small amount, restart Studio or the listener so it
   reloads the configuration and regenerates templates from the WAV files.
3. Run `voice-io calibrate` and repeat real listening tests. Recheck
   `recognizer.max_distance` and `recognizer.min_margin`, because PCEN changes
   the distances on which those acceptance settings depend.
4. Keep a change only when it improves the accepted/rejected behavior on
   recordings not used to choose it. Otherwise restore the defaults.

For a reproducible offline comparison of preset PCEN candidates on a labeled
recording bank, see the [PCEN parameter sweep](pcen-sweep.md). Its results are
experimental rather than universal recommendations.

## Original false-wake recordings

When a diagnostic clip is taught as `_not_start_phrase`, its original untrimmed
WAV and event metadata are preserved under
`recordings/_diagnostics/labeled_false_wakes/<event-id>/`. These copies survive
rolling diagnostic-queue pruning. Training still uses the trimmed labeled WAV;
the preserved original is for replay and evaluation, not an extra template.
Legacy false-trigger promotion also preserves its original wake clip. Users can
remove a preserved event directory explicitly when it is no longer needed.

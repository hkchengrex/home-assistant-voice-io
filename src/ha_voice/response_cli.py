"""``voice-io responses``: the response workspace from the command line, for agents.

A thin front end over :class:`ha_voice.response_studio.ResponseStudio`, the same core
Studio uses, so an agent and a person in Studio can work on one workspace at once.
Every command is non-interactive. With ``--json`` it prints exactly one JSON document
on stdout (progress and warnings go to stderr). Exit codes: 0 success, 2 usage or
validation error, 1 remote or system failure. A take whose check failed is not an
error. Publishing to playback is deliberately not offered here: that stays in Studio.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import re
import sys
import traceback
from typing import Any, Callable, Iterable
from uuid import uuid4

from .config import AppConfig, load_config
from .drama_generation import DramaSettings, unknown_tags
from .take_check import ASR_DEVICES, CheckerUnavailable
from .workspace_lock import BUSY_MESSAGE

CHECKER_THREADS = 4
WAIT_POLL_SECONDS = 5.0
CHECK_INSTALL_HINT = (
    'Install the checker with: python -m pip install "voice-io[check]" '
    "(or pass --no-check and let Studio check the takes)."
)
GUIDE = "documentation/response-agents.md"
_HEX32 = re.compile(r"[a-f0-9]{32}")
_CONTROL_FLAGS = ("caption", "temperature", "top_p", "top_k", "max_frames", "seed")
_FINISHED_JOB = {"completed", "failed", "cancelled", "interrupted"}


# --------------------------------------------------------------------------- core


def open_core(
    config: AppConfig, directory: Path, assets_dir: Path, *, create: bool,
    checker_factory: Callable[[str], Any], generator_factory: Callable[[], Any] | None = None,
) -> Any:
    """The only place the CLI constructs the response core."""
    from .response_studio import ResponseStudio

    return ResponseStudio(
        config, directory, assets_dir,
        generator_factory=generator_factory, checker_factory=checker_factory,
        kind="cli", create=create,
    )


class _TakeChecker:
    def __init__(self, transcriber: Any, pitch_limit_hz: float | None = None) -> None:
        self.transcriber = transcriber
        self.pitch_limit_hz = pitch_limit_hz

    def check(self, path: Path, text: str, finish_reason: str | None = None) -> Any:
        from .take_check import check_take

        return check_take(Path(path), text, transcriber=self.transcriber, finish_reason=finish_reason,
                          pitch_limit_hz=self.pitch_limit_hz)


def load_checker(device: str, pitch_limit_hz: float | None = None) -> Any:
    """Load the local checker now (faster-whisper is imported lazily, here)."""
    from .take_check import whisper_transcriber

    return _TakeChecker(whisper_transcriber(device, cpu_threads=CHECKER_THREADS), pitch_limit_hz)


class _Checker:
    """The checker of this process: loaded once, with ``--device``, before quota is spent.

    The core calls it as its ``checker_factory(device)``; the CLI's ``--device`` wins
    over the workspace setting, which belongs to Studio.
    """

    def __init__(self, device: str, pitch_limit_hz: float | None = None) -> None:
        self.device = device
        self.pitch_limit_hz = pitch_limit_hz
        self.instance: Any = None

    def load(self) -> Any:
        if self.instance is None:
            try:
                self.instance = load_checker(self.device, self.pitch_limit_hz)
            except CheckerUnavailable:
                raise
            except (ImportError, OSError, RuntimeError) as exc:
                raise CheckerUnavailable(
                    f"The take checker could not load ({type(exc).__name__}: {exc})"
                ) from exc
        return self.instance

    def __call__(self, _workspace_device: str) -> Any:
        return self.load()


# ------------------------------------------------------------------------ errors


class UsageError(Exception):
    """Exit 2: the command or its values are wrong; nothing was spent."""


def _busy(exc: BaseException) -> bool:
    """A moment of contention: the workspace lock, or a file another program holds."""
    return isinstance(exc, PermissionError) or (isinstance(exc, ValueError) and str(exc) == BUSY_MESSAGE)


class Failure(Exception):
    """Exit 1: something outside the command failed; ``payload`` says what was saved."""

    def __init__(self, message: str, payload: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.payload = payload or {}


# ------------------------------------------------------------------------ parser


class _AgentParser(argparse.ArgumentParser):
    """Usage errors as ``{"error": ...}`` on stdout when ``--json`` was given."""

    _agent_root: "_AgentParser | None" = None
    _agent_argv: list[str] | None = None

    def parse_known_args(self, args=None, namespace=None):  # type: ignore[override]
        self._agent_argv = list(sys.argv[1:] if args is None else args)
        namespace, extras = super().parse_known_args(args, namespace)
        if extras:
            self.error(f"unrecognized arguments: {' '.join(extras)}")
        return namespace, extras

    def error(self, message: str):  # type: ignore[override]
        root = self._agent_root or self
        argv = root._agent_argv or self._agent_argv or []
        if "--json" in argv:
            _write(sys.stdout, _dumps({"workspace": _workspace_from_argv(argv), "error": message}))
            self.exit(2)
        super().error(message)


def _workspace_from_argv(argv: list[str]) -> str | None:
    value = None
    for index, item in enumerate(argv):
        if item == "--response-workspace" and index + 1 < len(argv):
            value = argv[index + 1]
        elif item.startswith("--response-workspace="):
            value = item.split("=", 1)[1]
    return str(Path(value).expanduser().resolve()) if value else None


def _path(value: str) -> Path:
    return Path(value).expanduser().resolve()


def _hex32(value: str) -> str:
    if not _HEX32.fullmatch(value):
        raise argparse.ArgumentTypeError("expected a 32-character lowercase hex id")
    return value


def _common(parser: argparse.ArgumentParser, *, root: bool) -> None:
    """Options accepted before or after the command (``SUPPRESS`` keeps the root's)."""
    default = (lambda value: value) if root else (lambda value: argparse.SUPPRESS)
    group = parser.add_argument_group("workspace and output")
    group.add_argument(
        "--response-workspace", type=_path, default=default(None),
        help="response workspace folder (required; the one Studio uses)",
    )
    group.add_argument(
        "--create-workspace", action="store_true", default=default(False),
        help="create the workspace if it does not exist yet",
    )
    group.add_argument(
        "--json", action="store_true", default=default(False),
        help="print one JSON document on stdout",
    )
    if not root:
        group.add_argument("--config", type=_path, default=argparse.SUPPRESS,
                           help="same as the global --config")


def _child(commands: argparse._SubParsersAction, root: _AgentParser, name: str, **kwargs) -> _AgentParser:
    parser = commands.add_parser(name, **kwargs)
    parser._agent_root = root
    _common(parser, root=False)
    return parser


def _subcommands(parser: _AgentParser, dest: str) -> argparse._SubParsersAction:
    return parser.add_subparsers(dest=dest, required=True, metavar="COMMAND", parser_class=_AgentParser)


def add_parser(subparsers: argparse._SubParsersAction) -> None:
    """Register ``voice-io responses`` on the top-level subcommands."""
    root = subparsers.add_parser(
        "responses",
        help="work on a response workspace from the command line (for agents)",
        description="Add references and lines, generate and check Drama takes, and read "
                    f"review verdicts in a response workspace. Guide: {GUIDE}",
    )
    # Adopt the parser created by the top-level subcommands so its usage errors are
    # JSON too; argparse offers no other way to choose one subparser's class.
    root.__class__ = _AgentParser
    _common(root, root=True)
    commands = _subcommands(root, "responses_command")

    status = _child(commands, root, "status", help="show lines, references, jobs and takes")
    status.add_argument("--group", help="only this response group")
    status.add_argument("--job", type=_hex32, help="only this job and its takes")
    status.add_argument("--take", type=_hex32, nargs="+", action="extend", help="only these takes")
    status.add_argument("--since", type=int, metavar="REVISION",
                        help="print only whether anything changed after this revision")
    status.add_argument("--include-archived", action="store_true",
                        help="include archived lines and references")

    lines = _child(commands, root, "lines", help="add, edit or archive lines")
    line_commands = _subcommands(lines, "lines_command")
    add = _child(line_commands, root, "add", help="add lines to a group (duplicates are reused)")
    add.add_argument("--group", required=True)
    add_text = add.add_mutually_exclusive_group(required=True)
    add_text.add_argument("--text", nargs="+", action="extend", help="one line per value")
    add_text.add_argument("--text-file", type=_path, help="UTF-8 file, one line per non-empty line")
    edit = _child(line_commands, root, "edit", help="change a line's text")
    edit.add_argument("id", type=_hex32)
    edit.add_argument("--text", required=True)
    archive = _child(line_commands, root, "archive", help="archive (or restore) a line")
    archive.add_argument("id", type=_hex32)
    archive.add_argument("--restore", action="store_true")

    references = _child(commands, root, "references", help="add, edit or archive references")
    reference_commands = _subcommands(references, "references_command")
    ref_add = _child(reference_commands, root, "add", help="add a reference clip with its transcript")
    ref_add.add_argument("audio", type=_path, metavar="AUDIO")
    ref_add.add_argument("--transcript", required=True, help="exact words of the clip (≤ 300 characters)")
    ref_add.add_argument("--name", help="display name (default: the file name)")
    ref_edit = _child(reference_commands, root, "edit", help="change a reference's name or transcript")
    ref_edit.add_argument("id", type=_hex32)
    ref_edit.add_argument("--name")
    ref_edit.add_argument("--transcript")
    ref_archive = _child(reference_commands, root, "archive", help="archive (or restore) a reference")
    ref_archive.add_argument("id", type=_hex32)
    ref_archive.add_argument("--restore", action="store_true")

    generate = _child(commands, root, "generate", help="generate takes, check them, and wait")
    what = generate.add_argument_group("what to generate (choose one)")
    what.add_argument("--group", help="response group for --text / --text-file")
    what.add_argument("--text", nargs="+", action="extend", help="lines (found or created in --group)")
    what.add_argument("--text-file", type=_path, help="UTF-8 file, one line per non-empty line")
    what.add_argument("--phrase", type=_hex32, nargs="+", action="extend", metavar="ID",
                      help="existing line ids")
    what.add_argument("--like", type=_hex32, metavar="TAKE",
                      help="more like this take: its controls, new seeds")
    what.add_argument("--replace", type=_hex32, nargs="+", action="extend", metavar="TAKE",
                      help="replace these takes (built-in defaults plus your flags, new seeds)")
    what.add_argument("--replace-failed", type=_hex32, metavar="JOB",
                      help="replace every failed take of a job (its controls, new seeds)")
    what.add_argument("--retry", type=_hex32, metavar="JOB",
                      help="retry the unfinished lines of a failed, interrupted or cancelled job")
    controls = generate.add_argument_group("controls (omitted ones use the built-in defaults)")
    controls.add_argument("--reference", type=_hex32, nargs="+", action="extend", metavar="ID",
                          help="0-3 reference ids, in order")
    controls.add_argument("--caption", help="voice and style description (no square brackets) for every "
                          "line without a --group-caption or --line-caption")
    controls.add_argument("--group-caption", nargs=2, action="append", metavar=("GROUP", "CAPTION"),
                          help="caption for this group's lines (repeat per group; \"\" for none)")
    controls.add_argument("--line-caption", nargs=2, action="append", metavar=("LINE_ID", "CAPTION"),
                          help="caption for this line, over its group's (repeat per line; \"\" for none)")
    controls.add_argument("--temperature", type=float)
    controls.add_argument("--top-p", type=float)
    controls.add_argument("--top-k", type=int)
    controls.add_argument("--max-frames", type=int, help="per line; 512 is about 24 s")
    controls.add_argument("--seed", type=int, help="-1 random; a fixed seed S gives line i seed S + i")
    controls.add_argument("--takes", type=int, help="takes per line (default 1)")
    run_options = generate.add_argument_group("running")
    run_options.add_argument("--confirm-upload", action="store_true",
                             help="confirm the reference voices may be sent to the Hugging Face Space")
    run_options.add_argument("--no-check", action="store_true",
                             help="leave takes unchecked (queued for Studio or a later `check`)")
    run_options.add_argument("--device", choices=ASR_DEVICES, default="cpu", help="checker device")
    run_options.add_argument("--request-id", type=_hex32,
                             help="idempotency key: the same id returns the same job (default random)")

    check = _child(commands, root, "check", help="check queued (or the given) takes now")
    check.add_argument("--take", type=_hex32, nargs="+", action="extend")
    check.add_argument("--device", choices=ASR_DEVICES, default="cpu")

    review = _child(commands, root, "review", help="keep, reject or reset takes")
    review.add_argument("--status", required=True, choices=("kept", "rejected", "pending"))
    review.add_argument("--take", type=_hex32, nargs="+", action="extend", required=True)

    rate = _child(commands, root, "rate", help="rate a take 1-5 and/or write a note")
    rate.add_argument("--take", type=_hex32, required=True)
    rating = rate.add_mutually_exclusive_group()
    rating.add_argument("--rating", type=int, choices=range(1, 6), metavar="1-5")
    rating.add_argument("--clear", action="store_true", help="remove the rating")
    rate.add_argument("--note", help="replaces the note; an empty string clears it")

    cancel = _child(commands, root, "cancel", help="cancel a queued or running job")
    cancel.add_argument("job", type=_hex32, metavar="JOB")


# ------------------------------------------------------------------------ output


def _dumps(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2)


def _write(stream: Any, text: str) -> None:
    try:
        print(text, file=stream, flush=True)
    except UnicodeEncodeError:  # a console that cannot show Japanese
        if text.lstrip().startswith("{"):
            text = json.dumps(json.loads(text), ensure_ascii=True, indent=2)
        else:
            text = text.encode("ascii", "backslashreplace").decode("ascii")
        print(text, file=stream, flush=True)


def _progress(message: str) -> None:
    _write(sys.stderr, message)


# ------------------------------------------------------------------------ helpers


def _unwrap(value: Any, key: str) -> Any:
    """Accept either the item itself or ``{key: item, ...}`` from the core."""
    if isinstance(value, dict) and isinstance(value.get(key), dict):
        return value[key]
    return value


def _find(items: Iterable[dict[str, Any]], item_id: str, what: str) -> dict[str, Any]:
    for item in items:
        if item.get("id") == item_id:
            return item
    raise UsageError(f"No {what} with id {item_id} in this workspace.")


def _read_lines(path: Path) -> list[str]:
    try:
        text = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError) as exc:
        raise UsageError(f"Cannot read {path}: {exc}") from exc
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        raise UsageError(f"{path} has no non-empty lines.")
    return lines


def _texts(values: list[str] | None, path: Path | None) -> list[str]:
    if path is not None:
        return _read_lines(path)
    texts = [value.strip() for value in values or []]
    if not texts or not all(texts):
        raise UsageError("Each --text must be a non-empty line.")
    return texts


def _warn_tags(texts: Iterable[str]) -> None:
    for text in texts:
        tags = unknown_tags(text)
        if tags:
            _progress(f"Warning: {text} uses undocumented tag(s) "
                      f"{', '.join(f'[{tag}]' for tag in tags)}; they may be read aloud.")


class _Session:
    def __init__(self, args: argparse.Namespace, workspace: Path, core: Any, checker: _Checker) -> None:
        self.args = args
        self.workspace = workspace
        self.core = core
        self.checker = checker

    def snapshot(self) -> dict[str, Any]:
        state = self.core.snapshot()
        if state is None:  # only happens with a revision argument
            raise Failure("The response core returned no state.")
        return state

    def take(self, candidate: dict[str, Any]) -> dict[str, Any]:
        return {**candidate, "audio_path": str(self.workspace / "candidates" / f"{candidate['id']}.wav")}

    def reference(self, reference: dict[str, Any]) -> dict[str, Any]:
        return {**reference, "audio_path": str(self.workspace / "references" / f"{reference['id']}.wav")}

    def takes(self, state: dict[str, Any], ids: Iterable[str]) -> list[dict[str, Any]]:
        return [self.take(_find(state["candidates"], item_id, "take")) for item_id in ids]

    def load_checker(self) -> None:
        try:
            self.checker.load()
        except CheckerUnavailable as exc:
            raise Failure(_checker_message(exc)) from exc


def _checker_message(exc: BaseException) -> str:
    message = str(exc).strip() or "The take checker is not available."
    return message if "[check]" in message else f"{message} {CHECK_INSTALL_HINT}"


# ------------------------------------------------------------------------ commands


def _status(session: _Session) -> dict[str, Any]:
    args = session.args
    state = session.core.snapshot(args.since) if args.since is not None else session.snapshot()
    if state is None:
        return {"changed": False, "revision": args.since}
    phrases = [p for p in state["phrases"] if args.include_archived or not p.get("archived")]
    references = [r for r in state["references"] if args.include_archived or not r.get("archived")]
    jobs, takes = list(state["jobs"]), list(state["candidates"])
    if args.group is not None:
        if args.group not in {group["name"] for group in state.get("groups", [])}:
            raise UsageError(f"Unknown response group {args.group!r}.")
        phrases = [p for p in phrases if p["group"] == args.group]
        jobs = [j for j in jobs if any(e.get("group") == args.group for e in j["entries"])]
        takes = [t for t in takes if t["group"] == args.group]
    if args.job is not None:
        _find(state["jobs"], args.job, "job")
        jobs = [j for j in jobs if j["id"] == args.job]
        takes = [t for t in takes if t["job_id"] == args.job]
    if args.take:
        wanted = set(args.take)
        for item_id in wanted:
            _find(state["candidates"], item_id, "take")
        takes = [t for t in takes if t["id"] in wanted]
    return {
        "changed": True,
        "revision": state["revision"],
        "groups": state.get("groups", []),
        "phrases": phrases,
        "references": [session.reference(r) for r in references],
        "controls": state["controls"],
        "checker": state["checker"],
        "jobs": jobs,
        "takes": [session.take(t) for t in takes],
    }


def _lines(session: _Session) -> dict[str, Any]:
    args, core = session.args, session.core
    command = args.lines_command
    if command == "add":
        texts = _texts(args.text, args.text_file)
        existing = {
            p["text"].strip(): p for p in session.snapshot()["phrases"]
            if p["group"] == args.group and not p.get("archived")
        }
        phrases: dict[str, dict[str, Any]] = {}
        for text in texts:
            phrase = existing.get(text)
            if phrase is None:
                phrase = _unwrap(core.save_phrase({"group": args.group, "text": text}), "phrase")
                existing[text] = phrase
            phrases.setdefault(phrase["id"], phrase)
        tags = {pid: unknown_tags(p["text"]) for pid, p in phrases.items()}
        _warn_tags(p["text"] for p in phrases.values())
        return {"phrases": list(phrases.values()), "unknown_tags": {pid: t for pid, t in tags.items() if t}}
    phrase = _find(session.snapshot()["phrases"], args.id, "line")
    if command == "edit":
        updated = _unwrap(core.save_phrase({"id": args.id, "group": phrase["group"], "text": args.text}), "phrase")
        if not isinstance(updated, dict):
            updated = _find(session.snapshot()["phrases"], args.id, "line")
        _warn_tags([updated["text"]])
        return {"phrase": updated, "unknown_tags": unknown_tags(updated["text"])}
    core.archive_phrase(args.id, not args.restore)
    return {"phrase": _find(session.snapshot()["phrases"], args.id, "line")}


def _references(session: _Session) -> dict[str, Any]:
    args, core = session.args, session.core
    command = args.references_command
    if command == "add":
        try:
            audio = args.audio.read_bytes()
        except OSError as exc:
            raise UsageError(f"Cannot read {args.audio}: {exc}") from exc
        name = args.name if args.name is not None else args.audio.stem
        reference_id = _unwrap(core.add_reference(audio, name, args.transcript), "reference")["id"]
    else:
        reference_id = args.id
        _find(session.snapshot()["references"], reference_id, "reference")
        change: dict[str, Any] = {"id": reference_id}
        if command == "edit":
            if args.name is None and args.transcript is None:
                raise UsageError("Give --name, --transcript or both.")
            change.update({key: getattr(args, key) for key in ("name", "transcript")
                           if getattr(args, key) is not None})
        else:
            change["archived"] = not args.restore
        core.update_reference(change)
    return {"reference": session.reference(_find(session.snapshot()["references"], reference_id, "reference"))}


def _default_controls() -> dict[str, Any]:
    return {"reference_ids": [], **asdict(DramaSettings()), "takes": 1}


def _source_controls(settings: dict[str, Any], what: str) -> dict[str, Any]:
    """A take's or job's stored Drama controls in the form ``generate`` accepts."""
    if not isinstance(settings, dict) or not set(_CONTROL_FLAGS) <= settings.keys():
        raise UsageError(f"{what} was not made with Drama, so its controls cannot be reused.")
    return {
        "reference_ids": [ref["id"] for ref in settings.get("references", [])],
        **{key: settings[key] for key in _CONTROL_FLAGS},
        "takes": 1,
    }


def _overrides(args: argparse.Namespace) -> dict[str, Any]:
    changed = {key: getattr(args, key) for key in _CONTROL_FLAGS if getattr(args, key) is not None}
    if args.reference is not None:
        changed["reference_ids"] = list(args.reference)
    return changed


def _caption_flags(args: argparse.Namespace) -> dict[str, dict[str, str]]:
    """``group_captions`` and ``line_captions`` for the core, from the repeated flags."""
    result: dict[str, dict[str, str]] = {}
    for flag, key, pairs in (("--group-caption", "group_captions", args.group_caption),
                             ("--line-caption", "line_captions", args.line_caption)):
        captions: dict[str, str] = {}
        for name, caption in pairs or []:
            if name.startswith("--") or caption.startswith("--"):
                # argparse hands over the next option when a value is missing.
                raise UsageError(f"{flag} takes two values, a name and a caption; "
                                 f"got {name!r} {caption!r}.")
            if flag == "--line-caption" and not _HEX32.fullmatch(name):
                raise UsageError(f"{flag} needs a 32-character lowercase hex line id, not {name!r}.")
            if name in captions:
                raise UsageError(f"{flag} {name} is given twice.")
            captions[name] = caption
        if captions:
            result[key] = captions
    return result


def _generate_request(session: _Session) -> tuple[dict[str, Any], list[str]]:
    """The core ``generate`` body and the reference ids it will upload."""
    args = session.args
    modes = [name for name, given in (
        ("--text/--text-file/--phrase", bool(args.text or args.text_file or args.phrase)),
        ("--like", args.like is not None), ("--replace", bool(args.replace)),
        ("--replace-failed", args.replace_failed is not None), ("--retry", args.retry is not None),
    ) if given]
    if len(modes) != 1:
        raise UsageError("Choose exactly one of --group with --text or --text-file, --phrase, "
                         "--like, --replace, --replace-failed or --retry.")
    if sum(bool(value) for value in (args.text, args.text_file, args.phrase)) > 1:
        raise UsageError("Use only one of --text, --text-file and --phrase.")
    if args.group is not None and not (args.text or args.text_file):
        raise UsageError("--group goes with --text or --text-file.")
    overrides = _overrides(args)
    fresh_seeds = args.like or args.replace or args.replace_failed
    if fresh_seeds and args.seed is not None:
        raise UsageError("--like, --replace and --replace-failed always use new random seeds; drop --seed.")
    if (args.replace or args.replace_failed or args.retry) and args.takes is not None:
        raise UsageError("--takes applies to new lines and --like only.")
    captions = _caption_flags(args)
    if args.retry and (overrides or captions):
        raise UsageError("--retry reuses the job's own controls and captions; drop the control flags.")
    body: dict[str, Any] = {"request_id": args.request_id or uuid4().hex,
                            "consent_to_upload": True, "save_controls": False, **captions}
    if fresh_seeds and args.caption is None:
        # Each new take keeps the caption of the take it replaces or varies, unless
        # --caption (or a group or line caption) says otherwise.
        body["keep_captions"] = True
    state = session.snapshot()

    if args.like:
        source = _find(state["candidates"], args.like, "take")
        controls = {**_source_controls(source.get("settings"), f"Take {args.like}"), **overrides,
                    "seed": -1, "takes": args.takes or 1}
        body.update(like_candidate_id=args.like, takes=args.takes or 1)
        if overrides:
            body["controls"] = controls
    elif args.replace_failed:
        job = _find(state["jobs"], args.replace_failed, "job")
        controls = {**_source_controls(job.get("controls"), f"Job {args.replace_failed}"), **overrides,
                    "seed": -1}
        body["replace_failed"] = args.replace_failed
        if overrides:
            body["controls"] = controls
    elif args.retry:
        job = _find(state["jobs"], args.retry, "job")
        controls = {"reference_ids": [ref["id"] for ref in (job.get("controls") or {}).get("references", [])]}
        body["retry_job_id"] = args.retry
    else:
        controls = {**_default_controls(), **overrides}
        if args.takes is not None:
            controls["takes"] = args.takes
        if args.replace:
            for item_id in args.replace:
                _find(state["candidates"], item_id, "take")
            controls["seed"] = -1
            body["candidate_ids"] = list(args.replace)
        elif args.phrase:
            body["phrase_ids"] = list(args.phrase)
        else:
            if args.group is None:
                raise UsageError("--text and --text-file need --group.")
            texts = _texts(args.text, args.text_file)
            _warn_tags(texts)
            body.update(texts=texts, group=args.group)
        body["controls"] = controls
    return body, list(controls.get("reference_ids", []))


def _job_progress(state: dict[str, Any], job_id: str) -> str:
    job = next((j for j in state["jobs"] if j["id"] == job_id), None)
    if job is None:
        return f"Job {job_id} is not in the workspace."
    if job["status"] == "queued":
        running = next((j for j in state["jobs"] if j["status"] == "running"), None)
        if running is not None:
            return (f"Waiting: job {running['id']} ({running.get('origin', '?')}) is running; "
                    f"job {job_id} starts after it.")
        return f"Job {job_id} is queued."
    if job["status"] == "running":
        return f"Generating: {job['completed']} of {job['total']} takes saved."
    takes = [c for c in state["candidates"] if c["job_id"] == job_id]
    checked = sum(c["check_state"] in ("done", "error", "skipped") for c in takes)
    return f"Job {job['status']}; {checked} of {len(takes)} takes checked."


def _wait(session: _Session, job_id: str, checks: bool) -> dict[str, Any]:
    last = None
    while True:
        try:
            return _unwrap(session.core.wait(job_id, timeout=WAIT_POLL_SECONDS, checks=checks), "job")
        except TimeoutError:
            line = _job_progress(session.snapshot(), job_id)
            if line != last:
                _progress(line)
                last = line
        except (ValueError, OSError) as exc:
            if not _busy(exc):
                raise
            # The job is already queued (and may have spent quota): keep waiting.
            if last != BUSY_MESSAGE:
                _progress(f"{BUSY_MESSAGE}; still waiting for job {job_id}.")
                last = BUSY_MESSAGE


def _job_result(session: _Session, job_id: str) -> dict[str, Any]:
    state = session.snapshot()
    return {
        "job": _find(state["jobs"], job_id, "job"),
        "takes": [session.take(c) for c in state["candidates"] if c["job_id"] == job_id],
    }


def _generate(session: _Session) -> dict[str, Any]:
    args = session.args
    body, reference_ids = _generate_request(session)
    if reference_ids and not args.confirm_upload:
        raise UsageError(
            f"This run uploads {len(reference_ids)} reference voice(s) to the Hugging Face Space. "
            "Add --confirm-upload only after the user has confirmed the speaker agreed."
        )
    checks = not args.no_check
    if checks:
        _progress(f"Loading the take checker on {args.device} ...")
        session.load_checker()
    job = _unwrap(session.core.generate(body), "job")
    job_id = job["id"]
    _progress(f"Job {job_id}: {job.get('total', '?')} take(s), request id {job.get('request_id', body['request_id'])}.")
    try:
        _wait(session, job_id, checks)
    except KeyboardInterrupt:
        _progress(f"Ctrl-C: cancelling job {job_id} after the chunk in flight "
                  "(press Ctrl-C again to stop waiting).")
        session.core.cancel(job_id)
        try:
            _wait(session, job_id, checks=False)
        except KeyboardInterrupt:
            pass
        result = _job_result(session, job_id)
        raise Failure(f"Cancelled with Ctrl-C; {len(result['takes'])} take(s) were saved.", result)
    except CheckerUnavailable as exc:
        raise Failure(_checker_message(exc), _job_result(session, job_id)) from exc
    except (ValueError, OSError) as exc:
        raise Failure(f"Job {job_id} was queued, but waiting for it failed: {exc}. "
                      f"See it with: status --job {job_id}", {"job": {"id": job_id}}) from exc
    result = _job_result(session, job_id)
    status = result["job"]["status"]
    if status != "completed":
        detail = result["job"].get("error") or ""
        raise Failure(f"Job {job_id} ended {status}" + (f": {detail}" if detail else "."), result)
    return result


def _check(session: _Session) -> dict[str, Any]:
    args, core = session.args, session.core
    session.load_checker()
    state = session.snapshot()
    if args.take:
        ids = list(dict.fromkeys(args.take))
        stale = [c["id"] for c in session.takes(state, ids) if c["check_state"] in ("done", "error", "skipped")]
        if stale:
            core.recheck({"candidate_ids": stale})
    else:
        ids = [c["id"] for c in state["candidates"] if c["check_state"] == "queued"]
    try:
        checked = core.run_checks(ids if args.take else None)
    except CheckerUnavailable as exc:
        raise Failure(_checker_message(exc)) from exc
    return {"checked": checked, "takes": session.takes(session.snapshot(), ids)}


def _review(session: _Session) -> dict[str, Any]:
    ids = list(dict.fromkeys(session.args.take))
    session.takes(session.snapshot(), ids)
    session.core.review({"candidate_ids": ids, "status": session.args.status})
    return {"takes": session.takes(session.snapshot(), ids)}


def _rate(session: _Session) -> dict[str, Any]:
    args = session.args
    if args.rating is None and not args.clear and args.note is None:
        raise UsageError("Give --rating, --clear or --note.")
    _find(session.snapshot()["candidates"], args.take, "take")
    # Send only what was asked, so a rating or note set in Studio meanwhile is kept.
    body: dict[str, Any] = {"candidate_id": args.take}
    if args.clear or args.rating is not None:
        body["rating"] = None if args.clear else args.rating
    if args.note is not None:
        body["note"] = args.note
    session.core.rate(body)
    return {"take": session.takes(session.snapshot(), [args.take])[0]}


def _cancel(session: _Session) -> dict[str, Any]:
    _find(session.snapshot()["jobs"], session.args.job, "job")
    session.core.cancel(session.args.job)
    return {"job": _find(session.snapshot()["jobs"], session.args.job, "job")}


_COMMANDS: dict[str, Callable[[_Session], dict[str, Any]]] = {
    "status": _status, "lines": _lines, "references": _references, "generate": _generate,
    "check": _check, "review": _review, "rate": _rate, "cancel": _cancel,
}


# ------------------------------------------------------------------------ text view


def _check_summary(take: dict[str, Any]) -> str:
    state = take.get("check_state")
    if state != "done" or not take.get("check"):
        return f"check {state}" + (f": {take['check_error']}" if take.get("check_error") else "")
    check = take["check"]
    issues = [f"{i['kind']} ({i['severity']}): {i['detail']}" for i in check.get("issues", [])
              if i.get("severity") != "info"]
    return f"check {check['status']}" + (f" - {'; '.join(issues)}" if issues else "")


def _take_text(take: dict[str, Any]) -> list[str]:
    extra = [take["status"]]
    if take.get("rating") is not None:
        extra.append(f"rating {take['rating']}")
    if take.get("published"):
        extra.append("published")
    lines = [f"  take {take['id']}  {take['group']}  {', '.join(extra)}  {_check_summary(take)}",
             f"    {take['text']}"]
    if take.get("backend") == "drama" and (take.get("settings") or {}).get("caption"):
        lines.append(f"    caption: {take['settings']['caption']}")
    check = take.get("check") or {}
    if check.get("status") in ("warn", "fail"):
        lines.append(f"    heard: {check.get('heard_text', '')}")
    if take.get("note"):
        lines.append(f"    note: {take['note']}")
    lines.append(f"    audio: {take['audio_path']}")
    return lines


def _job_text(job: dict[str, Any]) -> str:
    controls = job.get("controls") or {}
    if job.get("backend") == "drama":
        refs = ",".join(ref["id"] for ref in controls.get("references", [])) or "none"
        caption = f"caption={controls.get('caption', '')!r}"
        if controls.get("captions"):
            distinct = list(dict.fromkeys(controls["captions"]))
            caption = f"captions (per line, {len(distinct)} distinct)={distinct!r}"
        summary = (f"refs={refs} {caption} temperature={controls.get('temperature')} "
                   f"top_p={controls.get('top_p')} top_k={controls.get('top_k')} "
                   f"max_frames={controls.get('max_frames')} seed={controls.get('seed')}")
    else:
        summary = job.get("backend", "")
    error = f"  error: {job['error']}" if job.get("error") else ""
    return (f"  job {job['id']}  {job['status']} {job['completed']}/{job['total']}  "
            f"{job.get('origin', '')}  {summary}{error}")


def _render(command: str, payload: dict[str, Any]) -> list[str]:
    out: list[str] = [f"Workspace: {payload['workspace']}"]
    if command == "status" and not payload.get("changed"):
        return out + [f"No changes since revision {payload['revision']}."]
    if "revision" in payload:
        out[0] += f" (revision {payload['revision']})"
    for reference in payload.get("references", []) + ([payload["reference"]] if "reference" in payload else []):
        archived = "  [archived]" if reference.get("archived") else ""
        out.append(f"  reference {reference['id']}  {reference.get('name', '')}  "
                   f"{reference.get('seconds', 0):.1f} s  {reference.get('transcript', '')!r}{archived}")
    for phrase in payload.get("phrases", []) + ([payload["phrase"]] if "phrase" in payload else []):
        archived = "  [archived]" if phrase.get("archived") else ""
        out.append(f"  line {phrase['id']}  {phrase['group']}  {phrase['text']}{archived}")
    if "controls" in payload:
        out.append(f"  Studio form controls (not used by this CLI): {json.dumps(payload['controls'], ensure_ascii=False)}")
    for job in payload.get("jobs", []) + ([payload["job"]] if "job" in payload else []):
        out.append(_job_text(job))
    for take in payload.get("takes", []) + ([payload["take"]] if "take" in payload else []):
        out.extend(_take_text(take))
    if "checked" in payload:
        out.append(f"Checked {payload['checked']} take(s).")
    return out


# ------------------------------------------------------------------------ entry


def run(args: argparse.Namespace) -> int:
    """Run one ``voice-io responses`` command; returns the exit code."""
    as_json = bool(getattr(args, "json", False))
    workspace: Path | None = getattr(args, "response_workspace", None)
    command = args.responses_command

    def emit(payload: dict[str, Any], error: str | None = None) -> None:
        document = {"workspace": str(workspace) if workspace else None, **payload}
        if error is not None:
            document["error"] = error
        if as_json:
            _write(sys.stdout, _dumps(document))
            return
        if error is not None:
            _write(sys.stderr, f"Error: {error}")
        if payload:
            _write(sys.stdout, "\n".join(_render(command, document)))

    core = None
    try:
        if workspace is None:
            raise UsageError("--response-workspace is required: pass the workspace folder Studio uses.")
        exists = (workspace / "workspace.json").is_file()
        if not exists and not args.create_workspace:
            raise UsageError(f"No response workspace at {workspace}. Check the path, open it in Studio "
                             "first, or pass --create-workspace to start a new one.")
        try:
            config = load_config(Path(args.config).resolve())
        except (OSError, ValueError) as exc:
            raise UsageError(f"Configuration error: {exc}") from exc
        checker = _Checker(getattr(args, "device", "cpu"), config.response_check.pitch_limit_hz)
        recordings = Path(getattr(args, "recordings", "recordings")).resolve()
        core = open_core(config, workspace, recordings.parent / "assets",
                         create=bool(args.create_workspace), checker_factory=checker)
        payload = _COMMANDS[command](_Session(args, workspace, core, checker))
        emit(payload)
        return 0
    except (UsageError, ValueError) as exc:
        emit({}, str(exc))
        return 1 if _busy(exc) else 2
    except Failure as exc:
        emit(exc.payload, str(exc))
        return 1
    except CheckerUnavailable as exc:
        emit({}, _checker_message(exc))
        return 1
    except KeyboardInterrupt:
        emit({}, "Interrupted.")
        return 1
    except Exception as exc:  # report, never a bare traceback on stdout
        traceback.print_exc(file=sys.stderr)
        emit({}, f"{type(exc).__name__}: {exc}")
        return 1
    finally:
        if core is not None:
            core.close()

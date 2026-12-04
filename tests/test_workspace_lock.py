"""The workspace lock, and several real processes (spawned) sharing one response workspace."""

import json
import multiprocessing
from pathlib import Path
import threading
import time
from uuid import uuid4

import pytest

from ha_voice.config import load_config
from ha_voice.response_studio import ResponseStudio
from ha_voice.workspace_lock import BUSY_MESSAGE, WorkspaceLock
from response_contract import assert_workspace
from test_response_studio import CONFIG, FakeChecker, FakeGenerator, controls, make_studio, request

CTX = multiprocessing.get_context("spawn")
TIMEOUT = 60


# ------------------------------------------------------------------- the lock


def test_lock_is_reentrant_within_a_thread_and_exclusive_between_threads(tmp_path):
    lock = WorkspaceLock(tmp_path / "workspace.lock", timeout=.2)
    with lock:
        with lock:
            assert lock.depth == 2
        assert lock.depth == 1
        failures = []

        def contend():
            try:
                lock.acquire()
            except ValueError as exc:
                failures.append(str(exc))
            else:
                lock.release()

        thread = threading.Thread(target=contend)
        thread.start()
        thread.join()
        assert failures == [BUSY_MESSAGE]
        assert lock.depth == 1
    assert lock.depth == 0
    with pytest.raises(RuntimeError):
        lock.release()
    other = WorkspaceLock(tmp_path / "workspace.lock", timeout=.2)
    with lock:
        with pytest.raises(ValueError, match=BUSY_MESSAGE):
            other.acquire()
    with other:
        pass
    lock.close()
    other.close()


def child_hold_lock(path, held, release):
    with WorkspaceLock(Path(path)):
        held.set()
        release.wait(TIMEOUT)


def test_lock_is_exclusive_between_processes(tmp_path):
    held, release = CTX.Event(), CTX.Event()
    child = CTX.Process(target=child_hold_lock, args=(str(tmp_path / "workspace.lock"), held, release))
    child.start()
    try:
        assert held.wait(TIMEOUT)
        lock = WorkspaceLock(tmp_path / "workspace.lock", timeout=.3)
        started = time.monotonic()
        with pytest.raises(ValueError, match=BUSY_MESSAGE):
            lock.acquire()
        assert time.monotonic() - started >= .3
        release.set()
        lock.timeout = TIMEOUT
        with lock:
            pass
        lock.close()
    finally:
        release.set()
        child.join(TIMEOUT)
    assert child.exitcode == 0


# -------------------------------------------------------- separate processes


def cli_studio(directory, generator=None, checker=None, **options):
    directory = Path(directory)
    generator = generator or FakeGenerator(directory.parent)
    checker = checker or FakeChecker()
    options = {"heartbeat_seconds": .2, "poll_seconds": .05, **options}
    return ResponseStudio(load_config(CONFIG), directory, directory.parent / "assets", kind="cli",
                          generator_factory=lambda: generator, checker_factory=checker.factory, **options)


def lines_request(texts, takes=1, group="bye", **control_overrides):
    return {"request_id": uuid4().hex, "texts": texts, "group": group,
            "controls": {"takes": takes, **control_overrides}}


def until(predicate, message, timeout=TIMEOUT):
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError(message)
        time.sleep(.05)


def job_of(studio, job_id):
    return next(j for j in studio.snapshot()["jobs"] if j["id"] == job_id)


def spawn(target, *args):
    process = CTX.Process(target=target, args=args)
    process.start()
    return process


def finish(process):
    process.join(TIMEOUT)
    assert process.exitcode == 0


def child_edits(directory, group, count, ready, go, results):
    studio = cli_studio(directory)
    ready.put(group)
    go.wait(TIMEOUT)
    revisions = []
    for index in range(count):
        studio.save_phrase({"group": group, "text": f"{group}の{index}番です。"})
        revisions.append(studio.snapshot()["revision"])
    studio.close()
    results.put(revisions)


def test_interleaved_edits_from_processes_lose_nothing(tmp_path):
    studio = make_studio(tmp_path)
    try:
        start = studio.snapshot()["revision"]
        ready, go, results = CTX.Queue(), CTX.Event(), CTX.Queue()
        children = [spawn(child_edits, str(studio.directory), group, 15, ready, go, results)
                    for group in ("bye", "morning")]
        for _ in children:
            ready.get(timeout=TIMEOUT)
        go.set()  # everyone edits at once
        own = []
        for index in range(15):
            studio.save_phrase({"group": "lights_on", "text": f"lights_onの{index}番です。"})
            own.append(studio.snapshot()["revision"])
        sequences = [results.get(timeout=TIMEOUT) for _ in children] + [own]
        for child in children:
            finish(child)
        for revisions in sequences:
            assert revisions == sorted(set(revisions))  # strictly increasing
        time.sleep(.6)  # heartbeats never move the revision
        state = studio.snapshot()
        assert len(state["phrases"]) == 45
        assert state["revision"] == start + 45
        assert_workspace(state, snapshot=True)
    finally:
        studio.close()


def child_queue_behind(directory, log, results):
    studio = cli_studio(directory, FakeGenerator(Path(directory).parent, log=log))
    job = studio.generate(lines_request(["エージェントの行です。"], takes=3))
    results.put(job["id"])
    final = studio.wait(job["id"], timeout=TIMEOUT, checks=False)
    studio.close()
    results.put(final["status"])


def test_one_job_runs_at_a_time_in_creation_order_across_processes(tmp_path):
    log = tmp_path / "calls.log"
    started, release = threading.Event(), threading.Event()
    studio = make_studio(tmp_path, FakeGenerator(tmp_path, started=started, block=release, log=log))
    try:
        first = studio.generate(request(studio))
        assert started.wait(TIMEOUT)
        results = CTX.Queue()
        child = spawn(child_queue_behind, str(studio.directory), str(log), results)
        agent = results.get(timeout=TIMEOUT)
        state = studio.snapshot()
        cli_job = next(j for j in state["jobs"] if j["id"] == agent)
        assert cli_job["status"] == "queued" and cli_job["origin"] == "cli"
        assert state["processes"][cli_job["owner"]]["kind"] == "cli"
        last = studio.generate(request(studio, controls=controls(takes=1)))
        assert job_of(studio, last["id"])["status"] == "queued"
        release.set()
        assert studio.wait(last["id"], timeout=TIMEOUT)["status"] == "completed"
        assert results.get(timeout=TIMEOUT) == "completed"
        finish(child)
        jobs = [job_of(studio, job_id) for job_id in (first["id"], agent, last["id"])]
        assert all(j["status"] == "completed" for j in jobs)
        for earlier, later in zip(jobs, jobs[1:]):
            assert earlier["finished_at"] <= later["started_at"]
        events = [line.split() for line in log.read_text(encoding="utf-8").splitlines()]
        assert [(event, int(count)) for event, _, count in events] == [
            ("start", 2), ("end", 2), ("start", 3), ("end", 3), ("start", 1), ("end", 1)]
        assert_workspace(studio.snapshot(), snapshot=True)
    finally:
        release.set()
        studio.close()


def child_generate_and_check(directory, check_log, texts, checks, results):
    checker = FakeChecker(log=check_log, during=lambda _: time.sleep(.2))
    studio = cli_studio(directory, checker=checker)
    job = studio.generate(lines_request(texts, takes=2))
    final = studio.wait(job["id"], timeout=TIMEOUT, checks=checks)
    studio.close()
    results.put((final["id"], final["status"]))


def test_agent_takes_appear_in_studio_and_no_take_is_checked_twice(tmp_path):
    check_log = tmp_path / "checks.log"
    checker = FakeChecker(log=check_log, during=lambda _: time.sleep(.2))
    studio = make_studio(tmp_path, checker=checker)
    try:
        results = CTX.Queue()
        child = spawn(child_generate_and_check, str(studio.directory), str(check_log),
                      ["一緒に確認します。", "もう一つの行です。"], True, results)
        checked_job, status = results.get(timeout=TIMEOUT)
        finish(child)
        assert status == "completed"
        takes = [c for c in studio.snapshot()["candidates"] if c["job_id"] == checked_job]
        assert len(takes) == 4 and {c["check_state"] for c in takes} == {"done"}

        child = spawn(child_generate_and_check, str(studio.directory), str(check_log),
                      ["確認しない行です。"], False, results)
        unchecked_job, _ = results.get(timeout=TIMEOUT)
        finish(child)
        state = studio.snapshot()
        assert next(j for j in state["jobs"] if j["id"] == unchecked_job)["origin"] == "cli"
        until(lambda: {c["check_state"] for c in studio.snapshot()["candidates"]} == {"done"},
              "Studio did not check the takes the agent left queued")
        left = {c["id"] for c in studio.snapshot()["candidates"] if c["job_id"] == unchecked_job}
        assert left <= {path.name.split(".")[0] for path, _, _ in checker.checked}
        checked = check_log.read_text(encoding="utf-8").split()
        assert len(checked) == len(set(checked)) == 6
        assert_workspace(studio.snapshot(), snapshot=True)
    finally:
        studio.close()


def child_cancellable(directory, started, release, results):
    generator = FakeGenerator(Path(directory).parent, started=started, block=release)
    studio = cli_studio(directory, generator)
    job = studio.generate(lines_request(["一行目です。", "二行目です。", "三行目です。"], takes=8))
    results.put(job["id"])
    final = studio.wait(job["id"], timeout=TIMEOUT, checks=False)
    studio.close()
    results.put((final["status"], final["completed"], [len(call["texts"]) for call in generator.calls]))


def test_cancel_from_another_process_stops_after_the_chunk(tmp_path):
    studio = make_studio(tmp_path)
    try:
        started, release, results = CTX.Event(), CTX.Event(), CTX.Queue()
        child = spawn(child_cancellable, str(studio.directory), started, release, results)
        job_id = results.get(timeout=TIMEOUT)
        assert started.wait(TIMEOUT)
        assert studio.cancel(job_id)["cancel_requested"]
        release.set()
        assert results.get(timeout=TIMEOUT) == ("cancelled", 16, [16])
        finish(child)
        job = job_of(studio, job_id)
        assert job["status"] == "cancelled" and job["owner"] is None
        assert_workspace(studio.snapshot(), snapshot=True)
    finally:
        studio.close()


def child_killed(directory, check_started, results):
    forever = threading.Event()
    generator = FakeGenerator(Path(directory).parent, during=lambda g: len(g.calls) >= 2 and forever.wait(TIMEOUT))
    checker = FakeChecker(started=check_started, block=forever)
    studio = cli_studio(directory, generator, checker)
    first = studio.generate(lines_request(["最初の行です。"]))
    second = studio.generate(lines_request(["止まる行です。"]))
    results.put((first["id"], second["id"]))
    studio.wait(first["id"], timeout=TIMEOUT)  # blocks inside the check until killed


def test_a_killed_process_loses_its_job_and_its_check_is_redone(tmp_path):
    checker = FakeChecker()
    studio = make_studio(tmp_path, checker=checker, dead_after_seconds=1.0)
    try:
        check_started, results = CTX.Event(), CTX.Queue()
        child = spawn(child_killed, str(studio.directory), check_started, results)
        first, second = results.get(timeout=TIMEOUT)
        assert check_started.wait(TIMEOUT)
        until(lambda: job_of(studio, second)["status"] == "running", "the second job never started")
        claimed = next(c for c in studio.snapshot()["candidates"] if c["job_id"] == first)
        owner = job_of(studio, second)["owner"]
        assert claimed["check_state"] == "running" and claimed["check_owner"] == owner
        child.kill()
        child.join(TIMEOUT)
        until(lambda: job_of(studio, second)["status"] == "interrupted", "the dead process kept its job")
        job = job_of(studio, second)
        assert job["owner"] is None and "stopped" in job["error"] and job["completed"] == 0
        until(lambda: next(c for c in studio.snapshot()["candidates"] if c["id"] == claimed["id"])["check_state"]
              == "done", "the abandoned check was not redone")
        assert claimed["id"] in {path.name.split(".")[0] for path, _, _ in checker.checked}
        state = studio.snapshot()
        assert owner not in state["processes"]
        assert not (studio.directory / "processes" / f"{owner}.json").exists()
        time.sleep(.5)
        assert job_of(studio, second)["status"] == "interrupted"  # never replayed
        assert_workspace(studio.snapshot(), snapshot=True)
    finally:
        studio.close()


def child_sleeper(directory, started, release, results):
    studio = cli_studio(directory, FakeGenerator(Path(directory).parent, started=started, block=release),
                        heartbeat_seconds=TIMEOUT * 2)
    job = studio.generate(lines_request(["眠っていた行です。"], takes=2))
    results.put((job["id"], studio.process_id))
    final = studio.wait(job["id"], timeout=TIMEOUT, checks=False)
    assert release.wait(TIMEOUT)
    time.sleep(1.0)  # the runner finishes its chunk and drops it
    candidates = Path(directory) / "candidates"
    leftovers = sorted(path.name for path in candidates.iterdir()) if candidates.exists() else []
    studio.close()
    results.put((final["status"], final["completed"], leftovers))


def test_a_process_declared_dead_writes_nothing_when_it_wakes(tmp_path):
    studio = make_studio(tmp_path, dead_after_seconds=1.0)
    try:
        started, release, results = CTX.Event(), CTX.Event(), CTX.Queue()
        child = spawn(child_sleeper, str(studio.directory), started, release, results)
        job_id, owner = results.get(timeout=TIMEOUT)
        assert started.wait(TIMEOUT)
        until(lambda: job_of(studio, job_id)["status"] == "interrupted", "the silent process was not declared dead")
        assert not (studio.directory / "processes" / f"{owner}.json").exists()
        revision = studio.snapshot()["revision"]
        file = studio.path.read_bytes()
        release.set()
        assert results.get(timeout=TIMEOUT) == ("interrupted", 0, [])
        finish(child)
        assert studio.path.read_bytes() == file
        state = studio.snapshot()
        assert state["revision"] == revision and state["candidates"] == []
        assert json.loads(file)["jobs"][0]["owner"] is None
    finally:
        studio.close()

"""Day 126: jobs that run on their own, safely. The runner, on a job log in memory."""

from cricketmind_v3.application.operations.jobs import (
    BUSY,
    DONE,
    FAILED,
    SKIPPED,
    MemoryJobLog,
    NothingToDo,
    Step,
    run_job,
)


class Clock:
    def __init__(self, now: float = 1000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


def quiet(line: str) -> None:
    pass


def counting_steps(added: list[str], fail_at: str = "") -> list[Step]:
    """Three steps; each adds its own name once, and adding twice changes nothing."""

    def step(name: str) -> Step:
        def work() -> str:
            if name == fail_at:
                raise RuntimeError("the network went down")
            if name not in added:
                added.append(name)
            return f"added {name}"

        return Step(name=name, run=work)

    return [step("first"), step("second"), step("third")]


def test_a_job_runs_every_step_once_and_is_written_down():
    log = MemoryJobLog()
    added = []
    outcome = run_job(
        log, "demo", "2026-11-30", counting_steps(added), "me", Clock(), quiet
    )
    assert outcome.status == DONE and outcome.attempt == 1
    assert added == ["first", "second", "third"]
    assert outcome.said == (
        "first: added first",
        "second: added second",
        "third: added third",
    )
    assert log.status("demo", "2026-11-30") == DONE


def test_a_finished_key_never_runs_again():
    log = MemoryJobLog()
    added = []
    run_job(log, "demo", "k", counting_steps(added), "me", Clock(), quiet)
    again = run_job(log, "demo", "k", counting_steps(added), "me", Clock(), quiet)
    assert again.status == SKIPPED and added == ["first", "second", "third"]
    other_day = run_job(log, "demo", "k2", counting_steps([]), "me", Clock(), quiet)
    assert other_day.status == DONE  # a new key is a new run


def test_a_failed_run_runs_again_from_the_step_that_failed():
    log = MemoryJobLog()
    added = []
    failed = run_job(
        log, "demo", "k", counting_steps(added, fail_at="second"), "me", Clock(), quiet
    )
    assert failed.status == FAILED and added == ["first"]
    assert "the network went down" in failed.said[-1]
    again = run_job(log, "demo", "k", counting_steps(added), "me", Clock(), quiet)
    assert again.status == DONE and again.attempt == 2
    assert again.said == ("second: added second", "third: added third")  # not first
    assert added == ["first", "second", "third"]


def test_nothing_to_do_finishes_the_job_early():
    log = MemoryJobLog()
    ran = []

    def same_data() -> str:
        raise NothingToDo("the data has not changed")

    def build() -> str:
        ran.append("build")
        return "built"

    steps = [Step(name="look", run=same_data), Step(name="build", run=build)]
    outcome = run_job(log, "refresh", "k", steps, "me", Clock(), quiet)
    assert outcome.status == DONE and ran == []
    assert outcome.said == ("look: the data has not changed",)


def test_two_copies_never_run_at_once_but_a_killed_run_is_taken_over():
    log = MemoryJobLog()
    assert log.claim("demo", "k", "first copy", 100.0, 120.0) == 1
    # the first copy is alive (it beat 50 seconds ago): the second must wait
    assert log.claim("demo", "k", "second copy", 150.0, 120.0) is None
    busy = run_job(
        log, "demo", "k", counting_steps([]), "second copy", Clock(150.0), quiet
    )
    assert busy.status == BUSY
    # no beat for 200 seconds: the first copy was killed, and its key is taken over
    assert log.claim("demo", "k", "second copy", 300.0, 120.0) == 2


def test_a_running_job_beats_so_no_one_takes_it_over():
    log = MemoryJobLog()
    clock = Clock(100.0)
    seen = []

    def slow() -> str:
        clock.now = 400.0  # a long step: 300 seconds pass
        log.beat("demo", "k", "me", clock.now)  # what the heartbeat thread does
        seen.append(log.claim("demo", "k", "someone else", 410.0, 120.0))
        return "done slowly"

    run_job(log, "demo", "k", [Step(name="slow", run=slow)], "me", clock, quiet)
    assert seen == [None]

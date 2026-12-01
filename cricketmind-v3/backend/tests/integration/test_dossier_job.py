"""Found by the Phase 6B review (2026-12-01): a dossier job stopped after its file was
saved, before the job log heard, ran again and saved a second copy, whose "what
changed" was empty. Now a dossier made on this snapshot already is not made again."""

import dataclasses

from cricketmind_v3.application.operations.jobs import MemoryJobLog
from cricketmind_v3.infrastructure.dossier_files import DossierFiles
from cricketmind_v3.pipeline.dossiers import JOB, make_dossier
from tests.unit.test_dossier_build import FIXTURE, made_up_world


class PowerCut(BaseException):
    """The power goes off: nothing catches it."""


class CutAfterSave(MemoryJobLog):
    def finish_step(self, job, key, step, said):
        raise PowerCut()  # the file is saved; the log never hears


def quiet(line: str) -> None:
    pass


def without_spin():
    """The next snapshot's world: the spin cut's balls are gone, so that fact goes."""
    world = made_up_world()
    for subject in list(world.deliveries.balls):
        if subject.bowler_type == "spin":
            del world.deliveries.balls[subject]
    return world


def test_a_dossier_stopped_after_its_save_is_not_saved_twice(tmp_path):
    files = DossierFiles(tmp_path / "dossiers")
    fixture = dataclasses.replace(FIXTURE, id="fx0123456789")
    files.save_fixture(fixture)
    log = MemoryJobLog()
    first = make_dossier(files, fixture.id, made_up_world(), "snap1", log, quiet, "a")
    assert first.status == "done" and files.versions(fixture.id) == 1
    cut = CutAfterSave()
    cut.runs = log.runs
    cut.steps = log.steps
    try:
        make_dossier(files, fixture.id, without_spin(), "snap2", cut, quiet, "a")
    except PowerCut:
        pass
    assert files.versions(fixture.id) == 2
    changed = files.latest(fixture.id)["changed"]
    assert changed  # the spin fact is no longer printed
    log.runs[(JOB, f"{fixture.id}:snap2")]["beat"] = 0.0  # long stopped: stale
    again = make_dossier(files, fixture.id, without_spin(), "snap2", log, quiet, "b")
    assert again.status == "done"
    assert files.versions(fixture.id) == 2  # not saved a second time
    assert files.latest(fixture.id)["changed"] == changed
    assert files.latest(fixture.id)["snapshot"] == "snap2"

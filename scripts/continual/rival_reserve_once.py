"""CL2006. A rejected post-bounce packet leaves the current movement intact."""
from contextlib import nullcontext
from pathlib import Path
import json
import sys
from unittest.mock import patch

from . import rival_reserve_fallback as study
from .rival_reserve_fallback import ROOT, arm, native, check

PLAN = ROOT/"REVISION.md"
LOCK = "3934a837488d475b5c4e8f7def491e81c75b85fc1cda136746d63699e507907b"


class Once:
    def __init__(self, drive):
        self.drive = drive

    def issue(self, k, q, ref, packet):
        drive = self.drive
        u = drive.issue(k, q, ref, packet)
        if drive.revise and drive.revision is None and arm.late.rear.renewed(drive.history) is not None:
            drive.revise = False
        return u


def run():
    if native.pins([PLAN])[str(PLAN)] != LOCK:
        raise ValueError("Revision plan changed")
    files = {Path(__file__), PLAN}
    prior = check.trial.checked(study.path(False), files)
    build, save = arm.drive, native.store
    def once(*args):
        return Once(build(*args))
    def record(path, sources, **data):
        if path == study.path(False):
            assert json.loads(json.dumps(data["rows"], allow_nan=False)) == prior["rows"] and data["checks"] == prior["checks"]
            files.update(sources)
            return
        assert path == study.path(True)
        save(path, files | sources, **data, earlier_checks=prior["checks"])
    with (native.court(files) as court,
          patch.object(arm, "drive", once), patch.object(native, "store", record),
          patch.object(native, "court", lambda _: nullcontext(court))):
        study.run(False)
        court.checks = 0
        study.run(True)


if __name__ == "__main__":
    sys.setrecursionlimit(7700)
    run()

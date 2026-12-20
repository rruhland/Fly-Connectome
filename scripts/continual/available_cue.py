"""CL651. Defer an initial cue when its optical projection is unavailable."""
from pathlib import Path
import sys
from unittest.mock import patch
from . import fresh_motion as job, credit_cue as cue, arrival_clock as cam

eligible = cue.eligible
note = job.ROOT/'INTERRUPTION.md'


def available(role,x,paid):
    if not eligible(role,x,paid) or x[1]<=cam.PLANE:
        return False
    try:
        cam.flight(x)
    except ValueError as exc:
        if exc.args!=('no arrival',):
            raise
        return False
    return True


def run(k):
    build = job.build
    def wrapped(role,train,files):
        files.update((Path(__file__),note,Path(cue.__file__),Path(cam.__file__)))
        return build(role,train,files)
    def check(role,x,paid):
        ok = available(role,x,paid)
        if not ok and eligible(role,x,paid) and x[1]>cam.PLANE:
            print('deferred',k,x,flush=True)
        return ok
    with patch.object(cue,'eligible',check),patch.object(job,'build',wrapped):
        job.run(k)


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    run(int(sys.argv[1]))

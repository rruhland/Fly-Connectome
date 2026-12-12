"""Isolate each physical point when resuming the TT843 controls."""
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch
from . import tt843_opening_exploration as E
from .tt4_transfer_trial import _read,_write,_hash


def run():
    f = E.ROOT/'resume.json'
    pins = [Path(__file__),E.PLAN,*[E.path(i) for i in (3,4,5)]]
    record = dict(pins={str(p.resolve().relative_to(Path.cwd())):_hash(p) for p in pins},
        reason='All three miss sweeps completed. The next launch failed '
        'the TT524 helper isolation check before branching. Use a new TT478 '
        'context for each remaining launch as in TT820. No changes to the '
        'proposals, assignments, native court, snapshot checks or credit.')
    if not f.exists():
        _write(f,record)
    assert record==_read(f)
    partner = E.S.C.NEAR.local.partner
    enabled,job = partner.enabled,E.job
    def isolated(*args):
        with enabled([]):
            return job(*args)
    with patch.object(partner,'enabled',lambda log:nullcontext()),patch.object(E,'job',isolated):
        E.run()


if __name__=='__main__':
    run()

"""CL878. Switch readout on the actual history without changing the write rule."""
from pathlib import Path
import sys
from unittest.mock import patch

from . import bound_labels as limited

ROOT = Path('artifacts/cl878_horizon_read')
ROLES = ('short', 'long')


def readout(role, prior, current):
    if role not in ROLES:
        raise ValueError(role)
    result = current.copy()
    fixed = slice(2, None) if role == 'short' else slice(0, 2)
    result[fixed] = prior[fixed]
    return result


def run(slot):
    from . import follow_games as live
    from .second_encounter import worker
    assert slot in (0, 1, 4, 5)
    role = ROLES[slot % 4]
    job = limited.job
    prior = job.prior('baseline', worker._read(job.ORIGINAL))[0]
    follow = limited.model.Follow
    original = follow.__call__
    write = live.base._write

    def select(actor, j, q, ref):
        with patch.object(actor, 'coef', readout(role, prior, actor.coef)):
            return original(actor, j, q, ref)

    def save(path, data):
        for f in (Path(__file__), Path(limited.__file__)):
            f = f.resolve().relative_to(Path.cwd())
            data['pins'][str(f)] = live.digest(f)
        write(path, data)

    with (patch.object(limited.model, 'Update', limited.Update),
          patch.object(limited.Update, 'mode', 'applied', create=True),
          patch.object(follow, '__call__', select),
          patch.multiple(job, ROOT=ROOT, ROLES=ROLES), patch.object(live.base, '_write', save)):
        job.run(slot)


if __name__ == '__main__':
    sys.setrecursionlimit(6000)
    run(int(sys.argv[1]))

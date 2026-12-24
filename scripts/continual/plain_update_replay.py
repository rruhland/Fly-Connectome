"""CL875. Native replay plus accounting for action reconstruction at short horizons."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import plain_update as job


class Account:
    def __init__(self, initial):
        self.initial = initial
        self.identities = [dict(n=0, exact=0, error=0.) for _ in range(2)]
        self.decisions = {}

    def record(self, actor, j, ref, u):
        # Reconstruct the training label using the actual reference and final command.
        for h, row in enumerate(self.identities, 1):
            if j >= h:
                estimate = (ref-actor.r[j-h])/actor.stride
                if h == 2:
                    estimate -= actor.start[j, 2]
                error = np.abs(estimate-actor.labels[j-h])
                row['n'] += len(error)
                row['exact'] += int(np.count_nonzero(error < 1.e-9))
                row['error'] += float(error.sum())
        left = actor.t-j
        if left <= -2:
            assert not np.any(u)
            return
        h = min(len(self.initial), max(1, left))
        gap = ((actor.target-ref)/actor.stride+(h-left)*actor.code[3])/h
        x = np.vstack((gap, actor.code[1:], actor.start[j]))
        now = np.clip(actor.coef[h-1]@x, -.8, .8)
        np.testing.assert_array_equal(u, now)
        difference = np.abs(u-np.clip(self.initial[h-1]@x, -.8, .8))
        row = self.decisions.setdefault(str(h), dict(n=0, changed=0, absolute=0.))
        row['n'] += len(u)
        row['changed'] += int(np.count_nonzero(difference > 1.e-6))
        row['absolute'] += float(difference.sum())


def replay(slot):
    from . import follow_games as live
    from .second_encounter import worker
    assert slot in range(4, 8)
    account = Account(job.prior('baseline', worker._read(job.ORIGINAL))[0])
    update = live.approach.Update
    original = update.__call__
    write = live.replay._write

    def record(actor, j, q, ref):
        result = original(actor, j, q, ref)
        account.record(actor, j, ref, result)
        return result

    def save(path, data):
        f = Path(__file__).resolve().relative_to(Path.cwd())
        data['pins'][str(f)] = live.digest(f)
        data['diagnosis'] = dict(identities=account.identities, decisions=account.decisions)
        write(path, data)

    with patch.object(update, '__call__', record), patch.object(live.replay, '_write', save):
        job.run(slot)


if __name__ == '__main__':
    sys.setrecursionlimit(6000)
    replay(int(sys.argv[1]))

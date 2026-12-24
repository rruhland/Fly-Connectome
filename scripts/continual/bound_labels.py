"""CL876. Observe the realized action before updating the inverse."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import plain_update as job, follow_motion as model

ROOT = Path('artifacts/cl876_bound_labels')
ROLES = ('applied', 'omit', 'shift')
TOL = 1.e-9


def credit(role, proposal, executed):
    limited = np.abs(executed-proposal) > TOL
    if role == 'applied':
        return np.where(limited, executed, proposal), np.ones_like(limited)
    if role == 'shift':
        limited = np.roll(limited, 2)
    elif role != 'omit':
        raise ValueError(role)
    return proposal, ~limited


class Update(model.Update):
    """The public read-back at j reveals which label at j-1 was clipped."""
    def __call__(self, j, q, ref):
        dq = np.zeros(5) if j == 0 else (q-self.previous)/self.stride
        state = np.stack(((q-ref)/self.stride, dq, self.last, self.older))
        if j == 0:
            self.keep = np.ones_like(self.labels, dtype=bool)
        else:
            executed = (ref-self.r[j-1])/self.stride
            self.labels[j-1], self.keep[j-1] = credit(self.mode, self.labels[j-1], executed)
            h = np.arange(1, j+1)
            delta = (ref-self.r[:j][::-1])/(h[:, None]*self.stride)
            end = np.broadcast_to(state[:3], (j, 3, 5))
            x = np.concatenate((delta[:, None], end, self.start[:j][::-1]), axis=1)
            x *= self.keep[:j][::-1, None, :]
            self.gram[:j] += x@x.transpose(0, 2, 1)
            self.rhs[:j] += (x@self.labels[:j][::-1, :, None])[..., 0]
            left = self.next_tick.get(j, self.t)-j
            i = max(1, left)-1
            if i < j:
                self.coef[i] = np.linalg.solve(self.gram[i], self.rhs[i])
        u = model.Follow.__call__(self, j, q, ref)
        self.r[j], self.start[j], self.labels[j] = ref, state, u
        return u


def run(slot):
    from . import follow_games as live
    assert slot in (0, 1, 2, 4, 5, 6)
    role = ROLES[slot % 4]
    write = live.base._write

    def save(path, data):
        f = Path(__file__).resolve().relative_to(Path.cwd())
        data['pins'][str(f)] = live.digest(f)
        write(path, data)

    with (patch.object(model, 'Update', Update), patch.object(Update, 'mode', role, create=True),
          patch.multiple(job, ROOT=ROOT, ROLES=ROLES), patch.object(live.base, '_write', save)):
        job.run(slot)


if __name__ == '__main__':
    sys.setrecursionlimit(6000)
    run(int(sys.argv[1]))

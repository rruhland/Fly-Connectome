"""CL1666. Characterize frozen joint search solutions and early lift projections."""
import gzip
import json
from pathlib import Path

import numpy as np

from . import shared_departure_joint as joint, desk_energy
from .shared_departure_joint import ROOT, trial, audit, fork, pins, cpu_time

FILE = ROOT/'joint.json.gz'


def lift(p, u, start):
    q = audit.paired_lift.archive.measured(np.asarray(p), u)
    actual = (q[start:start+7, 1:4]-q[start, 1:4]) @ desk_energy.LEVER
    command = (u[start:start+6, 1:4]-u[start-1, 1:4]) @ desk_energy.LEVER*fork.sim.STEP
    return dict(first=command[0], issued=command[[2, 5]].tolist(), measured=actual[[3, 6]].tolist())


def inspect(read, r, a):
    tape = trial.unpack(r, a['pitch'])
    shifted = audit.delay(r, tape[None])[0]
    grid, ids = audit.bands(r)
    h = joint.simulate(read, r, tape[None], grid)
    assert joint.outcome(h[ids[a['tag']+'Grid']], r)['full'][0] == a['grid']['full'][-1]
    n = np.stack(trial.contacts(h, r['deadline']), axis=-1).min((1, 2, 3))[:, 0]
    v = np.diff(shifted[:, 1:4], axis=0)
    expected = np.diff(tape[:, 1:4], axis=0)
    return dict(seed=r['seed'], tag=a['tag'], e=a['e'],
                span={k: audit.radius(n, ids[k]).tolist() for k in ('zero', 'local')},
                clipped=int(np.any(v[1:r['stop']-1] != expected[:r['stop']-2], axis=1).sum()),
                lift=[lift(r['params'], u, r['start']) for u in (r['tape'], tape, shifted)])


def main():
    files = [FILE, ROOT/'SPAN.md', Path(__file__), Path(desk_energy.__file__), Path(audit.__file__),
             Path(joint.__file__), Path(trial.__file__), Path(audit.paired_lift.archive.__file__)]
    r = trial.read_cases()
    frozen = json.loads(gzip.decompress(FILE.read_bytes()))
    with fork.runtime() as read:
        rows = [inspect(read, r[a['seed']], a) for a in frozen['rows']]
    with (ROOT/'span.json.gz').open('xb') as f:
        result = dict(rows=rows, pins=pins(files), cpu=cpu_time())
        f.write(gzip.compress(json.dumps(result, allow_nan=False).encode(), mtime=0))


if __name__ == '__main__':
    main()

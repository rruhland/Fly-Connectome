"""CL1951. Native path measurements isolated from the direct controller."""
from contextlib import contextmanager
import gzip
import json
import os
from pathlib import Path
import resource
import sys
from time import process_time

import numpy as np
from .rally_reuse_screen import pins, read, digest

ROOT = Path("artifacts/cl1951_high_window")
PLAN = ROOT / "PROTOCOL.md"
LOCK = "92e468dc7d783831cef3bdaf52d2e91ba6c177bc17e3a35910047ff3295be3f9"
TRAJECTORIES = ROOT / "paths.json.gz"
SHIFT = Path("artifacts/cl159_signed_gap/observations.npz")
DZ = (0., -1., 1.)


def cpu():
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    return process_time()+children.ru_utime+children.ru_stime


def save(path, files, **record):
    record.update(pins=pins(files), cpu=cpu())
    body = json.dumps(record, separators=(',', ':'), allow_nan=False).encode()
    with path.open('xb') as stream:
        stream.write(gzip.compress(body, compresslevel=4, mtime=0))


def cases(panel, files):
    from . import stroke_phase_native as phase
    files.add(Path(phase.__file__))
    for i, (s, p, t, j, r, h) in phase.cases(panel, files):
        assert not s['received'] and not s['latch']
        f = np.asarray(r['choice']['f'])
        credit = next(k for k in range(t, -1, -1) if p['obs'][k][0])
        first = next(k for k in range(credit, t+1) if p['obs'][k][1] and p['obs'][k][1][4] < -.85)
        yield s, p, dict(panel=panel, i=int(i), j=j, uid=p['card']['id'], t=t,
                         credit=credit, first=first, f=f.tolist(), revision=r['revision'],
                         won=p['placements']['delivered'][j]['near_landed'])


@contextmanager
def court(files):
    from scripts.experimental import tt2310_rapid_practice as t, tt1432_long_cut as long
    from scripts.experimental import tt1065_rotary_transfer as body, tt29_partner_fast as native
    from . import body_start, braking_credit as job, late_meeting_drive as replay
    assert os.sched_getaffinity(0) == {3} and digest(PLAN) == LOCK
    files.update((PLAN, Path(__file__), Path(native.__file__).with_suffix('.cpp'),
                  SHIFT, body.MODEL, long.C.L.F.CPP))
    files.update(Path(m.__file__) for m in (t, t.A, long, long.P.cache, native, body, body_start,
                 job, job.engine, job.engine.access, job.engine.access.stand, replay, job.fork))
    a, hand, sim, stock, guard = job.engine.access.setup(t, 3, np.zeros(3))
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]), t.L.P.T.course(a):
            yield a, hand, sim, guard, long, t, body_start, native.NativeBallFlight(a)
    finally:
        a.close()
        stock.close()


def collect():
    assert not TRAJECTORIES.exists()
    files = {Path(__file__).with_name('rally_reuse_screen.py')}
    rows = []
    with court(files) as (a, hand, sim, guard, long, t, body_start, flight):
        for panel in (909, 914):
            for s, p, m in cases(panel, files):
                if m['f'][1] <= 1.2:
                    continue
                cut = body_start.restore(s, a, hand, long)
                tracks = []
                for mm in DZ:
                    test = t.A.shifted(a, cut, mm/1000.) if mm else cut
                    test.restore(a)
                    path = flight.path(a.ball, a.velocity, a.spin, 1, bounced=False, horizon=1.1)
                    path = path[(path[:, 2] >= -1.86) & (path[:, 2] <= -.92), :7]
                    if not mm and (near := p['placements']['delivered'][m['j']]['near_contact']):
                        assert abs(path[:, 0] - near['time'] + m['t']/60.).min() < .01
                    tracks.append(path.tolist())
                rows.append(dict(**m, ref=s['ref'][:5].tolist(), tracks=tracks))
            print(panel, len(rows), cpu(), flush=True)
        save(TRAJECTORIES, files, rows=rows, limits=hand.limits[:, :5].tolist())


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    collect()

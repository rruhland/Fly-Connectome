"""CL938. A relaxed reach bound for the acquired rotary body, for diagnosis."""
import os
from pathlib import Path
import sys
from time import process_time

import numpy as np

from . import contact_location as contacts, stroke_states as states
from .contact_location import engine, load, digest, worker

ROOT = Path('artifacts/cl938_reach_margin')


def lower_bound(arm, shift, points):
    # Relax the learned shoulder origin into a horizontal circle. The first
    # two rotating links can be aligned with any chosen direction in space.
    c = arm.coef[:, 0]
    delta = points-c[:3]-shift
    horizontal = np.linalg.norm(delta[:, :2], axis=1)-np.linalg.norm(c[3:5])
    distance = np.hypot(horizontal, delta[:, 2])
    length = np.linalg.norm(c[5:7])+np.linalg.norm(c[7:9])
    rest = np.maximum(distance-length, 0.)
    # The terminal longitudinal axis is always tangent to the face. Relax
    # both vertical and rolling offsets to contribute on either axis.
    slack = abs(c[10])+np.linalg.norm(c[11:13])
    tangent = np.sqrt(np.maximum(0., rest**2-(.026+slack)**2))
    return np.maximum(0., tangent-abs(c[9])-slack)


def measure(arm, shift, track, marks, lead):
    track = track[track[:, 2] >= -1.82]
    margin = lower_bound(arm, shift, track[:, 1:4])
    i = int(margin.argmin())
    j = int(abs(track[:, 2]+1.53).argmin())
    assert abs(track[j, 2]+1.53) < .01
    checks = []
    for m in marks:
        # CL937 starts earlier than the CL917 cue by the recorded prefix.
        when = m['approach'][0]-lead/60.-1/480
        k = int(abs(track[:, 0]-when).argmin())
        diff = float(np.linalg.norm(track[k, 1:4]-m['before'][:3]))
        checks.append([diff, float(margin[k]-m['radius'])])
    return dict(minimum=float(margin[i]), plane=float(margin[j]), best=track[i, :4].tolist(),
                checks=checks, last=i == len(track)-1)


def grade(rows):
    def summary(data):
        return dict(n=len(data), minimum=float(np.median([r['minimum'] for r in data])),
                    plane=float(np.median([r['plane'] for r in data])),
                    last=sum(r['last'] for r in data),
                    above=[sum(r['minimum'] > d for r in data) for d in (.055, .060, .076, .081)])
    high = summary([r for r in rows if r['case']])
    wins = summary([r for r in rows if r['won']])
    faults = summary([r for r in rows if not r['won']])
    err, over = np.array([p for r in rows for p in r['checks']]).T
    return dict(high=high, wins=wins, faults=faults, comparisons=len(err), max_error=float(err.max()),
                max_excess=float(over.max()), violations=int((over > 0.).sum()),
                edge=high['above'][0] >= 4 and wins['above'][0] < .25*wins['n'])


def main():
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt1065_rotary_transfer as body, tt29_partner_fast as native
    from scripts.experimental import tt2310_rapid_practice as t, tt1432_long_cut as long
    start = process_time()
    files = {Path(__file__), ROOT/'PROTOCOL.md', Path(native.__file__).with_suffix('.cpp'),
             body.MODEL, engine.forecast.optics.gap.DATA}
    files.update(Path(m.__file__) for m in (states, states.capture, body, engine, engine.access,
                                            engine.access.stand, t, long, native))
    arm, shift = body.Arm(), engine.load_shift()
    index = {(r['id'], r['leg']): r['touches'] for i in range(4)
             for r in load(contacts.ROOT/f'case-{i}.json.gz', files)['rows'] if r['height'] >= 1.1}
    leads = {(r['id'], r['leg']): r['lead'] for i in range(4)
             for r in load(contacts.job.ROOT/f'case-{i}.json.gz', files)['rows']}
    a, hand, sim, stock, guard = engine.access.setup(t, min(os.sched_getaffinity(0)), np.zeros(3))
    rows = []
    try:
        flight = native.NativeBallFlight(a)
        assert abs(480*flight.dt-1.) < 1.e-10
        for slot in range(4):
            for s, p, tick, j, r, h in states.cases(slot, files):
                if r['choice']['f'][1] < 1.1:
                    continue
                uid = p['card']['id']
                engine.access.relocate(a, s, hand, long, np.zeros(3))
                assert not s['received'] and not s['latch']
                track = flight.path(a.ball, a.velocity, a.spin, 1, bounced=False, horizon=1.15)
                case = (uid, j) in index
                measures = measure(arm, shift, track, index.pop((uid, j), []), leads.get((uid, j), 0))
                rows.append(dict(id=uid, leg=j, case=case, won=j < p['offers']-1, **measures))
    finally:
        a.close()
        stock.close()
    assert not index and len(rows) == len({(r['id'], r['leg']) for r in rows})
    result = grade(rows)
    print(result)
    worker._write(ROOT/'results.json', dict(**result, rows=rows, cpu=process_time()-start,
        pins={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in files}))


if __name__ == '__main__':
    main()

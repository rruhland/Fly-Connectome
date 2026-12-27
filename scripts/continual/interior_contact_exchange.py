"""CL1905. Full reactive simulation through one award, plus an alternate request."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import interior_contact_deadline as clock
from .interior_contact_deadline import native, ROOT, read, study, cpu, digest, pins

PLAN = ROOT/'COUNTERFACTUAL.md'
LOCK = 'edd77b3600d90511700ee4448465cba84a4c7abfa46b42879e0e7dafe8973863'
OUT = ROOT/'exchange.json.gz'


def branch(arena, res, env, roi, far, ready, p, row, alternate):
    camera, rig, stride, lo, hi = res
    j = row['j']
    prior = p['placements']['delivered'][j-1]['near_contact']['step']
    start = row['times']['start']
    arena.launch(p['shot'], card=p['card'])
    arena.partner.reset(seed=p['card']['seed'])
    sensor = roi.observer(rig, arena.control_dt, False, camera)
    draw = far.Q.S.draw
    requests = []

    def changed(card, leg, *args, **kwargs):
        value = draw(card, leg, *args, **kwargs)
        if leg == j:
            value = list(value)
            requests.append(list(value))
            if alternate:
                value[0] = float(-np.sign(value[0])*.25)
        return value

    ref = np.array(ready)
    receipt = False
    seen = []
    with patch.object(far.Q.S, 'draw', changed):
        for k in range(start+len(row['latest_tape'])+100):
            q = arena.joints.copy()
            _, x, *_ = sensor.step(k, camera, q)
            seen.append([receipt, None if x is None else x.tolist(), q[:5].tolist(), ref[:5].tolist()])
            if k < start:
                u = np.asarray(p['actions'][k])
            elif k < start+len(row['latest_tape']):
                u = np.r_[row['latest_tape'][k-start], 0.]
            else:
                u = np.zeros(6)
            assert abs(u).max() <= .8
            ref = np.clip(ref+stride*u, lo, hi)
            before = len(arena.events)
            _, _, done, cap, _ = arena.exchange(u, env.S.MP.FAR_COMMAND)
            assert not cap
            receipt = any(e['kind'] == 'legal_return' and e['side'] == 1 for e in arena.events[before:])
            if done or (receipt and k >= row['times']['cue']):
                break
    diff = next((k for k, (a, b) in enumerate(zip(seen, p['obs'])) if a != b), None)
    return dict(alternate=alternate, events=[e for e in arena.events if e['step'] >= prior],
                requests=requests, award=receipt, mismatch=diff, seen=seen[start:], last=k)


def run():
    from scripts.experimental import tt1188_switch_witness as w, tt2260_low_after_high as far
    from scripts.experimental import tt549_signed_onset as env, tt546_install as roi
    from . import intercept_games as motor
    assert not OUT.exists() and digest(PLAN) == LOCK
    files = {PLAN, Path(__file__), clock.OUT, *[Path(m.__file__) for m in (far, far.Q, far.Q.S, env, roi)]}
    prior = read(clock.OUT)
    assert all(digest(k) == v for k, v in prior['pins'].items())
    ready = read(native.source.smooth.GAME)['ready']
    stock = motor.game.game.cap.opening
    rows = []
    with motor.context(), stock.live.base.stand.arena_context():
        env.S.C.worker([2])
        a, res = env.S.M.WORLD[0]
        stock.geometry(a.model, 'stock')
        a.max_steps = 1000000
        with patch.object(w.N, 'S', far), w.N.course(a), env.S.C.NEAR.local.partner.enabled([]):
            for row in prior['rows']:
                if 'latest' not in row:
                    continue
                i = row['i']
                path = Path(f'artifacts/cl1790_fresh_effort/fixed-{i}.json.gz')
                files.add(path)
                p = read(path)['game']['points'][-1]
                for alt in (False, True):
                    rec = branch(a, res, env, roi, far, ready, p, row, alt)
                    rows.append(dict(i=i, j=row['j'], **rec))
                    print(i, alt, rec['award'], rec['mismatch'], rec['requests'], rec['last'], cpu(), flush=True)
                    if cpu() > 135.:
                        break
                if cpu() > 135.:
                    break
    study.save(OUT, dict(rows=rows, pins=pins(files), cpu=cpu()))


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    run()

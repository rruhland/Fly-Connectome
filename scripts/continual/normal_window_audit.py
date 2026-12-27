"""CL1672. Reissue fixed angular contrasts across time shifts and arm stresses."""
import gzip
import json
from pathlib import Path

import numpy as np

from . import normal_window as window, shared_departure as stress, paired_lift
from .normal_window import ROOT, timing, common, fork, pins, cpu_time

CHOICES = ROOT/'choices.json.gz'
TIMING = timing.ROOT/'results.json.gz'
ARMS = [(0., 0.), (.2, 0.), (0., 3.), (0., -3.), (.2, 3.), (.2, -3.)]


def tapes(r, a):
    u = np.repeat(r['tape'][None], 3, axis=0)
    u[:, a['cut']:a['last']+1, 1:4] = np.array(a['pitch'])[[0, 3, 4]]
    assert np.array_equal(u[0], r['tape'])
    for x in u:
        common.check(r, a['cut'], x)
        assert np.array_equal(x[a['last']-1:], u[0, a['last']-1:])
    return u


def save(x, present):
    """Round only after grading. Keep validity separate in the signed crossing times."""
    return np.where(present, x, 0.).round(5).tolist()


def effects(h, m, end, i):
    """Arrays indexed by stress, time offset, motion, impact, field."""
    current = h[..., i, :]
    nxt = h[..., i+1, :]
    active = (current[..., 3] > 0) & (current[..., 3] < end)
    t = nxt[..., 3]
    # Negative time is a recorded outside crossing. Zero denotes no crossing.
    crossed = (t != 0) & (abs(t) < end)
    launch = m[..., i, :]
    ang = np.linalg.norm(launch[..., :3]-launch[:, 18:19, :, :3], axis=-1)
    delta = 2*np.arcsin(np.clip(.5*ang, 0, 1))/window.RAD
    distance = 2*launch[..., 7:9]*launch[..., 9:10]/9.81
    drift = np.linalg.norm(distance-distance[:, 18:19], axis=-1)
    same = np.ones(t.shape[:2], bool)
    if i:
        same = np.all(m[..., :i, :] == m[:, :, :1, :i, :], axis=(2, 3, 4))
        same &= (h[:, :, 0, i-1, 3] > 0)
    assert same[0, 18]
    v = window.clean(h).reshape(-1, 16, 5)
    trials = common.score(v, end)[0].reshape(t.shape)
    paired = active & active[:, 18:19]
    return dict(hits=trials.tolist(), same=same.tolist(), crossed=crossed.tolist(),
                clearance=save(1000*(.076-nxt[..., 2]), crossed),
                active=active.tolist(), angle=save(delta, paired), drift=save(1000*drift, paired),
                rate=save(launch[..., 3], active), time=save(current[..., 3], active),
                lift=save(1000*current[..., 0], active), rise=save(1000*current[..., 1], active))


def evaluate(observe, verify, r, a, original):
    u = tapes(r, a)
    h, m = [], []
    for blend, recoil in ARMS:
        p = stress.plant(r['params'], blend, recoil)
        for k in timing.TICKS:
            q = timing.desynchronize(p, k)
            v, _, data = observe(q, u, a['center'])
            if k in (-18, 0, 18):
                np.testing.assert_array_equal(verify(q, u), window.clean(v))
            h.append(v)
            m.append(data)
    h = np.stack(h).reshape(len(ARMS), 37, 3, 16, 5)
    m = np.stack(m).reshape(len(ARMS), 37, 3, 16, 10)
    out = effects(h, m, r['deadline'], a['i'])
    np.testing.assert_array_equal(np.asarray(out['hits'])[0, :, 0], original['n'])
    np.testing.assert_array_equal(h[0, 18, :, a['i']], np.array(a['target'])[[0, 3, 4]])
    out.update(mode=r['player'], seed=a['seed'], i=a['i'], group=r['group'], level=r['params'][109],
               contrast=a['speed'][4]-a['speed'][3], score=r['score'],
               motion=[paired_lift.motion(np.array(r['params']), x, r['start'], r['stop']) for x in u])
    return out


def main():
    files = [ROOT/'SCORING.md', CHOICES, TIMING, Path(__file__), Path(window.__file__),
             Path(stress.__file__), Path(timing.__file__), Path(paired_lift.__file__),
             Path(paired_lift.archive.__file__), Path(paired_lift.archive.motion.__file__)]
    choices = json.loads(gzip.decompress(CHOICES.read_bytes()))
    assert pins(map(Path, choices['pins'])) == choices['pins']
    earlier = {(r['mode'], r['seed']): r for r in json.loads(gzip.decompress(TIMING.read_bytes()))['rows']}
    history = {(r['player'], r['seed']): r for r in window.cases()}
    rows = []
    with window.runtime() as observe, fork.runtime() as verify:
        for a in choices['rows']:
            key = (a['mode'], a['seed'])
            rows.append(evaluate(observe, verify, history[key], a, earlier[key]))
            if len(rows)%15 == 0:
                print(len(rows), round(cpu_time(), 2), flush=True)
    result = dict(rows=rows, arms=ARMS, pins=pins(files), cpu=cpu_time())
    with (ROOT/'audit.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(result, allow_nan=False, separators=(',', ':')).encode(), mtime=0))


if __name__ == '__main__':
    main()

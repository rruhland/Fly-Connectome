"""CL1724. Fixed-film mechanical consequences of transferring a resting grip estimate."""
import argparse
import gzip
from hashlib import sha256
import json
from math import cos, floor, radians, sin
from pathlib import Path
from statistics import mean, median
import sys

import numpy as np

from . import resting_grip, resting_pitch_score as score
from .repeat_cause import counts

ROOT = score.ROOT
OUT = ROOT/'reissue.json.gz'
STEP = 360./4096
BRANCHES = ('original', 'grip', 'reverse', 'frozen', 'perfect')


def reference(estimate):
    return min(11, max(-11, floor(-estimate/3/STEP+.5)))


def basis(q, coeff):
    """Same pose as fast_impact.cpp in radians."""
    z = np.array([0., 0., 1.])
    x = np.array([cos(q[0]), -sin(q[0]), 0.])
    y = np.array([-x[1], x[0], 0.])
    vectors = [*np.eye(3), x, y]
    for t in -np.cumsum(q[1:4]):
        vectors += [cos(t)*y+sin(t)*z, -sin(t)*y+cos(t)*z]
    vectors += [x*cos(q[4])+vectors[10]*sin(q[4]), -x*sin(q[4])+vectors[10]*cos(q[4])]
    return coeff.reshape(13, 2).T @ np.array(vectors)


def face(p):
    g = np.r_[1., p[39:58:9], 1.]
    q = p[:5]+g*p[110:115]*radians(STEP)
    center, n = basis(q, p[5:31])
    zero = basis(p[:5], p[5:31])[0]
    sn, c = sin(p[108]), cos(p[108])
    x, y, b = n
    h = np.hypot(x, b)
    return center-zero, np.array([c*x-sn*y*x/h, c*y+sn*h, c*b-sn*y*b/h])


def translated(u, old, new):
    """Replay existing relative commands. Retain the original rate and absolute bounds."""
    v = u.copy()
    desired = v[:, 1:4]+new-old
    v[:, 1:4] = desired.clip(-34, 34)
    assert abs(v[:, 1:4]-new).max() <= 34 and abs(v).max() <= 34
    assert abs(np.diff(v, axis=0)).max() <= 8
    return v, int((v[:, 1:4] != desired).sum())


def change(params, u, degrees, variant):
    p = params.copy()
    base, n = face(p)
    np.testing.assert_allclose(p[121:124], n, atol=1.e-10, rtol=0)
    assert abs(base[2]-p[127]) < 1.e-10
    flex = p[124:127]-base
    old = p[111]
    assert np.all(p[111:114] == old)
    if variant == 'angle':
        p[108] -= radians(degrees)
        v, saturated = u, 0
    else:
        p[111:114] = reference(degrees)
        v, saturated = translated(u, old, p[111])
    new_base, new_n = face(p)
    if variant == 'angle':
        np.testing.assert_array_equal(base, new_base)
    p[121:124] = new_n
    p[124:127] = new_base+flex
    p[127] = new_base[2]
    return p, v, saturated


def replay(sim, shift, film, observed, frozen, variant, key):
    p, u = np.array(film['params']), np.array(film['tape'])
    prior = observed['public']['prior']
    pitch = observed['public']['pitch']
    grip = observed['estimates']['grip']-pitch
    assert p[111] == reference(prior)
    values = dict(grip=grip, reverse=2*prior-grip, frozen=frozen, perfect=observed['mount'])
    saturated = 0
    if key != 'original' and observed['n']:
        degrees = values[key]
        if variant == 'angle':
            degrees = observed['actual'] if key == 'perfect' else degrees+pitch
        p, v, saturated = change(p, u, degrees, variant)
    else:
        v = u
    h = np.stack([sim(shift(p, k), v[None])[0] for k in (0, -6, 6)])
    deadline = (p[107]+film['stop'])/30
    if key == 'original':
        expected = np.array(film['expected']).reshape(-1, 5)
        np.testing.assert_allclose(h[0, h[0, :, 3]>0], expected, rtol=0., atol=1.e-7)
    score = counts(h, deadline)
    # Compare increased rate changes sample by sample. No new trajectory is executed.
    def turns(commands):
        return abs(np.diff(commands[:, 1:4], n=2, axis=0))
    increased = (turns(v) > turns(u)) & (turns(v) > 4)
    return dict(hits=int(score[0]), high=int(counts(h, deadline, 50)[0]), low=int(score.min()),
                origin=int(p[111]), clipped=saturated, changes=int(increased.sum()),
                changed=bool(np.any(u != v)), residual=float(np.degrees(np.arcsin(p[122]))),
                recorded=h[0, h[0, :, 3]>0].tolist())


def summary(rows, variant, key):
    group = [r[variant][key] for r in rows]
    hits = np.array([g['hits'] for g in group])
    delta = hits-np.array([r[variant]['original']['hits'] for r in rows])
    return dict(n=len(rows), hits=int(hits.sum()), median=median(hits.tolist()),
                total50=sum(s['high'] for s in group), minimum=sum(s['low'] for s in group),
                gained=int(delta.clip(min=0).sum()), lost=int(-delta.clip(max=0).sum()),
                groups=[int(sum(d for d, r in zip(delta, rows, strict=True) if r['group']==g))
                        for g in range(4)],
                reached=[int((hits>=i).sum()) for i in range(1, 5)],
                clipped=sum(s['clipped'] > 0 for s in group), changes=sum(s['changes'] for s in group),
                changed=sum(s['changed'] for s in group),
                residual=mean(abs(s['residual']) for s in group))


def run():
    sys.setrecursionlimit(6000)
    from . import drop_timing as timing, sliding_impact as fork, repeat_cause as cause
    files = [ROOT/'REISSUE.md', score.SOURCE, score.OUT, Path(__file__), fork.CONTACT, fork.sim.CPP,
             Path(resting_grip.__file__), Path(fork.__file__), Path(timing.__file__), Path(cause.__file__),
             Path(__file__).with_name('learned_ready.cjs')]
    estimates = json.loads(gzip.decompress(score.OUT.read_bytes()))
    assert all(sha256(Path(k).read_bytes()).hexdigest() == v for k, v in estimates['pins'].items())
    films = json.loads(gzip.decompress(score.SOURCE.read_bytes()))['rows']
    selected = {r['seed']:r for r in estimates['rows']}
    frozen = {}
    for g in range(4):
        setup = resting_grip.Grip()
        path = ROOT.parent / f"{score.TEST['1693']}-{g}.json.gz"
        for row in json.loads(gzip.decompress(path.read_bytes())):
            prediction = selected[row['seed']]
            assert prediction['n'] == len(setup.measurements)
            prior = row['cue']['estimate']
            angle = setup.before_ready(prior)
            frozen[row['seed']] = setup.measurements[0] if setup.measurements else prior
            enc = row['prefix']['prep'][-1]['encoder'][1:4]
            assert abs(angle+sum(enc) - prediction['estimates']['grip']) < 1.e-9
            setup.finish(row['detections'], row['leveling'], enc)
    rows = []
    with fork.runtime() as sim:
        for film in films:
            seed = film['seed']
            seen = selected[seed]
            r = dict(seed=seed, group=film['group'], first=seen['index']==0)
            assert r['first'] == (seen['n']==0)
            for variant in ('angle', 'origin'):
                r[variant] = {key:replay(sim, timing.desynchronize, film, seen, frozen[seed],
                                         variant, key) for key in BRANCHES}
            rows.append(r)
    assert len(rows)==24
    stats = {v:{k:summary([r for r in rows if not r['first']],v,k) for k in BRANCHES}
             for v in ('angle', 'origin')}
    return dict(rows=rows, stats=stats, pins=cause.pins(files))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--record', action='store_true')
    results = run()
    blob = json.dumps(results, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    if parser.parse_args().record:
        with OUT.open('xb') as f:
            f.write(gzip.compress(blob, mtime=0))
    elif gzip.decompress(OUT.read_bytes()) != blob:
        raise ValueError("Archive differs")
    for v, branches in results['stats'].items():
        for k, record in branches.items():
            print(v, k, record)


if __name__ == '__main__':
    main()

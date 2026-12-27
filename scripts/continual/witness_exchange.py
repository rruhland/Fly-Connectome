"""CL1662. Exchange CL1656 witness rates under fixed clocks. Diagnostic only."""
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from . import delayed_reach as prior
from .delayed_reach import cpu_time, pins, fork, src

ROOT = Path('artifacts/cl1662_witness_exchange')
LOCK = '9c0312f8e25117c9e3f12023130ff3a2a2008fec749105f876311f58818872e8'
TIMES = ('active', 'seven', 'ten')
MODES = ('witness', 'original', 'difference')


def line(points):
    t, y, z = np.asarray(points).T
    dt = t - t.mean()
    slope = dt @ np.stack((y, z), axis=1)/(dt @ dt)
    return t.mean(), y.mean(), slope[0], slope[1]


def public(trace, cut):
    """No recipient information beyond the specified read."""
    now = trace[cut]['obs']['now']
    points = []
    for t in trace[:cut+1]:
        for m in t['obs']['samples']:
            if m:
                stamp = m['t']-.5
                assert stamp <= t['obs']['now']+1.e-9 <= now+1.e-9
                points.append((stamp, m['y'], m['z']))
    early = [p for p in points if .025 <= p[0] <= .18]
    late = [p for p in points if p[0] >= .23]
    assert len(early) >= 2
    t, y, vy, _ = line(early)
    o = trace[cut]['opening']
    camera = [(y+vy*(.20-t))/.015, vy/.08, (o['ratio']-.62)/.12,
              (o['rise']/o['ratio']-2)/.22]
    if len(late) >= 2:
        _, _, dy, dz = line(late)
        camera.extend([dy/.15, (dz-.6)/.4, 1.])
    else:
        camera.extend([0., 0., 0.])
    body = np.r_[np.array(trace[cut]['choice']['body'])/.25,
                 np.asarray(trace[0]['issued'][1:4])/(prior.fork.sim.STEP*18)]
    return dict(arm=body.tolist(), optical=camera, public=np.r_[body, camera].tolist())


def rates(tape):
    pitch = tape[:, 1:4]
    return np.diff(pitch, axis=0, prepend=pitch[:1])


def prepare(r, raw):
    trace = raw['trace'][16:]
    assert raw['seed'] == r['seed']
    r['group'] = (r['seed']-src.FIRST)//9
    r['tape'] = np.asarray(r['tape'])
    r['baseline'] = rates(r['tape'])
    r['key'] = dict(active=r['start'], seven=6, ten=9)
    r['library'] = r['branches'][-1]['n'] >= 2
    if r['library']:
        arm = r['branches'][-1]
        assert arm['cut'] == r['start']
        tape = r['tape'].copy()
        tape[r['start']:r['stop'], 1:4] = arm['pitch']
        tape[r['stop']:] = tape[r['stop']-1]
        r['solution'] = rates(tape)
    first = r['actual']['contacts'][0]
    r['features'] = {}
    for tag, cut in r['key'].items():
        assert r['start'] <= cut < r['stop']
        assert trace[cut]['i'] == cut+1
        features = public(trace, cut)
        features['privileged'] = [(r['e']-.62)/.04, first['outgoing'][1]/.12,
                                  first['outgoing'][2]/.2, first['time']/.02]
        r['features'][tag] = features
    return r


def branches(test, target, library, tag):
    """One candidate per donor and transform. The target's other axes remain fixed."""
    cut = target['key'][tag]
    witness = np.stack([d['solution'] for d in library])
    original = np.stack([d['baseline'] for d in library])
    differences = target['baseline']+witness-original
    demands = np.concatenate((witness, original, differences, target['baseline'][None]))
    tapes = prior.project(target, cut, demands)
    assert np.array_equal(tapes[-1], target['tape'])
    for u in tapes:
        prior.check(target, cut, u)
    h = test(target['params'], tapes)
    n, _ = prior.score(h, target['deadline'])
    assert n[-1] == target['actual']['n']
    runs = n[:-1].reshape(len(MODES), len(library))
    if target['library']:
        i = next(i for i, d in enumerate(library) if d['seed'] == target['seed'])
        assert np.array_equal(tapes[len(library)+i], target['tape'])
        if tag == 'active':
            assert runs[0, i] == runs[2, i] == target['branches'][-1]['n']
            assert np.array_equal(tapes[i], tapes[2*len(library)+i])
            assert np.array_equal(rates(tapes[i]), target['solution'])
    return {name: values.tolist() for name, values in zip(MODES, runs, strict=True)}


def pools(t, lib):
    same = [i for i, d in enumerate(lib) if t['seed'] != d['seed'] and t['group'] == d['group']]
    other = [i for i, d in enumerate(lib) if t['group'] != d['group']]
    earlier = [i for i in same if lib[i]['seed'] < t['seed']]
    return dict(external=other, same=same, earlier=earlier)


def choices(t, lib, tag):
    def distance(i, kind):
        return np.linalg.norm(np.array(t['features'][tag][kind])-lib[i]['features'][tag][kind])
    pick = pools(t, lib)
    outside = pick['external']
    for k in ['arm', 'optical', 'public', 'privileged']:
        pick[k] = [min(outside, key=lambda i: distance(i, k))]
    pick['far'] = [max(outside, key=lambda i: distance(i, 'public'))]
    pick['matched'] = [i for i in outside if lib[i]['e'] == t['e']]
    pick['opposite'] = [i for i in outside if lib[i]['e'] != t['e']]
    assert pick['matched'] and pick['opposite']
    return pick


def metrics(old, runs):
    x = np.asarray(runs)
    return np.mean(np.stack([x, x >= 1, x >= 2, x >= 3, (x >= 1) & (old == 0), (x == 0) & (old >= 1),
                             (x >= 2) & (old < 2), (x < 2) & (old >= 2)]), axis=1)


def summarize(rows, tag, mode):
    totals = {}
    for t in rows:
        runs = np.asarray(t['runs'][tag][mode])
        before = t['old']
        for name, ids in t['pick'][tag].items():
            if not ids:
                continue
            subset = runs[ids]
            scores = {name: subset}
            if name in ('external', 'same', 'earlier', 'matched', 'opposite'):
                scores[name+'Best'] = [max(subset)]
            for key, values in scores.items():
                a = totals.setdefault(key, np.zeros(10))
                a += np.r_[1, before, metrics(before, values)]
    keys = ('cases', 'before', 'total', 'first', 'pairs', 'triples', 'gainFirst', 'loseFirst',
            'gainPair', 'losePair')
    return {key: dict(zip(keys, v.round(6).tolist(), strict=True)) for key, v in totals.items()}


def main():
    protocol = ROOT/'PROTOCOL.md'
    assert sha256(protocol.read_bytes()).hexdigest() == LOCK
    source = prior.ROOT/'results.json.gz'
    files = [protocol, source, Path(__file__), Path(prior.__file__), Path(fork.__file__),
             fork.sim.CPP, fork.CONTACT, *(src.path(g, 'carry') for g in range(4))]
    records = json.loads(gzip.decompress(source.read_bytes()))
    raw = {x['seed']: x for g in range(4) for x in
           json.loads(gzip.decompress(src.path(g, 'carry').read_bytes()))[:-1]}
    cases = [prepare(r, raw[r['seed']]) for r in records['rows'] if r['start'] is not None]
    donors = [r for r in cases if r['library']]
    assert len(donors) == 14 and len(cases) == 22
    rows = []
    with fork.runtime() as test:
        for t in cases:
            runs = {tag: branches(test, t, donors, tag) for tag in TIMES}
            pick = {tag: choices(t, donors, tag) for tag in TIMES}
            rows.append(dict(seed=t['seed'], group=t['group'], e=t['e'], old=t['actual']['n'],
                             features=t['features'], runs=runs, pick=pick))
    summary = {tag: {mode: summarize(rows, tag, mode) for mode in MODES} for tag in TIMES}
    result = dict(rows=rows, donors=[d['seed'] for d in donors], summary=summary, pins=pins(files), cpu=cpu_time())
    with (ROOT/'results.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(result, allow_nan=False).encode(), mtime=0))


if __name__ == '__main__':
    main()

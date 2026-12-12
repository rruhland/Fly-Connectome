"""Measure gap bridging on both TT1374 motions and the earlier TT1372 histories."""
from pathlib import Path
from time import process_time_ns

import numpy as np

from . import tt1415_tail_history as source, tt1416_occluded_arc as candidate
from . import tt1176_camera_review as audit
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt1417_tail_review')
review = source.pairs.pilot.review
NAMES = ('planes', 'bridge')


def cases():
    data = _read(source.PUBLIC)
    assert data['code'] == _hash(Path(source.__file__)) and len(data['games']) == 8
    for game in data['games']:
        role, i = game['role'], game['index']
        path = source.pairs.path(role, i)
        assert game['source'] == _hash(path)
        point, = _read(path)['points']
        assert game['rgb'] == point['rgb']
        yield role, i, game['packets'], game['fallback'], point['trace']
    for role, i, packets, labels in review.cases():
        yield 'old_'+role, i, packets, [r['estimates'][role] for r in labels], labels


def replay(packets, stock, timings):
    readers = [candidate.planes.Readout(), candidate.Readout()]
    last = None
    for t, fallback in enumerate(stock):
        camera, sight = (None, None) if t%2 else source.panel.history.capture.unpack(packets[t//2])
        if sight is not None and sight.area >= 5:
            last = t
        fallback = None if fallback is None else np.asarray(fallback)
        output = {}
        for name, reader in zip(NAMES, readers, strict=True):
            start = process_time_ns()
            x = reader.step(t, camera, sight, fallback)
            timings[name].append(process_time_ns()-start)
            output[name] = None if x is None else x.tolist()
        yield dict(t=t, estimates=output, stale=last is None or t-last >= 6,
                   seen=[None if r.turn is None else round(60*r.turn[2]) for r in readers],
                   rays=[len(r.rays) for r in readers])


def metrics(rows):
    common = [r for r in rows if all(v is not None for v in r['estimates'].values())]
    changed = sum(r['estimates']['planes'] != r['estimates']['bridge'] for r in rows)
    worse = sum(np.linalg.norm(np.subtract(r['estimates']['planes'][:3], r['evaluation'][:3]))
                < np.linalg.norm(np.subtract(r['estimates']['bridge'][:3], r['evaluation'][:3]))
                for r in common)
    return dict(ticks=len(rows), changed=changed, worse=int(worse),
        available={k:audit.optical(k, rows) for k in NAMES},
        common={k:audit.optical(k, common) for k in NAMES})


def run(save=True):
    groups, logs = {}, []
    timings = {k:[] for k in NAMES}
    for role, i, packets, stock, labels in cases():
        rows = list(replay(packets, stock, timings))
        for r, label in zip(rows, labels, strict=True):
            if role == 'planes':
                assert r['estimates']['planes'] == label['estimates']['planes']
            elif role == 'look':
                assert stock[r['t']] == label['estimates']['look']
            r['evaluation'] = label['evaluation']
        incoming = list(audit.inputs(dict(trace=rows, events=[])).values())
        groups.setdefault(role, []).extend(incoming)
        logs.append(dict(role=role, index=i, incoming=incoming))
    results = {}
    for k, rows in groups.items():
        results[k] = dict(all=metrics(rows), stale=metrics([r for r in rows if r['stale']]))
        print(k, results[k], flush=True)
    if save:
        ROOT.mkdir(exist_ok=True)
        _write(ROOT/'incoming.json.gz', logs)
        files = [Path(__file__), Path(candidate.__file__), Path(candidate.planes.__file__),
                 source.PUBLIC, review.ROOT/'summary.json', ROOT/'incoming.json.gz']
        _write(ROOT/'summary.json', dict(results=results,
            timing={k:dict(n=len(q), mean_us=np.mean(q)/1000, p95_us=np.percentile(q,95)/1000)
                    for k,q in timings.items()},
            pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files}))
    return results


if __name__ == '__main__':
    run()

"""CL1599 follow-up. Separate the two sources of information at the later read."""
from dataclasses import replace
import gzip
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import cross_axis, hold_forecast as logs, turn_lead as method
from .turn_lead import History, grade, predict

ROOT = Path('artifacts/cl1599_turn_lead')
EARLY = ROOT/'results.json.gz'


def hold(frame):
    """Set the latest command increment to zero, retaining every earlier one."""
    x = frame.x.copy()
    x[:, 3] -= x[:, 4]
    x[:, 4] = 0.
    return replace(frame, x=x, scale=np.linalg.norm(x, axis=1))


def score(tapes, archived):
    rows = []
    at = {(r['id'], r['i'], r['axis']): r for r in archived}
    model, delay = History(center=True), History(center=True)
    for key, tape in tapes:
        model.start()
        delay.start()
        prior = np.zeros(3)
        for i, (stamp, u, q) in enumerate(tape):
            frame = model.tick(stamp, u, q)
            delayed = delay.tick(stamp, prior, q)
            prior = u
            if (key, i, 0) not in at:
                continue
            masked = hold(frame)
            for axis in range(3):
                old = at[key, i, axis]
                y = np.array(old['observed'])
                assert frame.known[axis] == y[0]
                donors = old['donors']
                draws = np.array([d['candidate'] for d in donors])
                w = np.array([d['weight'] for d in donors])
                earlier = grade(draws, w, y)
                assert earlier == old['scores']['carry']
                draws[:, 0] = frame.known[axis]
                scores = dict(early=earlier, measured=grade(draws, w, y))
                for k, learner, query in [('masked', model, masked), ('delayed', delay, delayed),
                                          ('direct', model, frame)]:
                    values, weight, _ = predict(query, learner.completed, axis)
                    scores[k] = grade(values, weight, y)
                assert scores['direct'] == old['scores']['direct']
                if old['held']:
                    assert scores['direct'] == scores['masked']
                rows.append(dict(id=key, i=i, axis=axis, observed=old['observed'], held=old['held'],
                                 event=old['event'], scores=scores))
    assert len(rows) == len(at) == len(archived)
    return rows


def summary(rows):
    estimates = {}
    event = np.array([r['event'] for r in rows])
    prev = None
    for name in ('early', 'measured', 'masked', 'direct', 'delayed'):
        p = np.array([r['scores'][name]['risk'] for r in rows])
        err = [abs(r['scores'][name]['estimate'][1]-r['observed'][1]) for r in rows]
        calls = p >= .5
        value = dict(brier=float(((p-event)**2).mean()), mae_after=float(np.mean(err)),
                     correct=int((calls & event).sum()), false=int((calls & ~event).sum()))
        if prev is not None:
            value.update(gained=int((calls & ~prev & event).sum()), lost=int((~calls & prev & event).sum()),
                         false_added=int((calls & ~prev & ~event).sum()),
                         false_removed=int((~calls & prev & ~event).sum()))
        estimates[name] = value
        prev = calls
    return dict(n=len(rows), events=int(event.sum()), estimates=estimates)


def main():
    start = process_time()
    raw = logs.recorded()
    digest = sha256(raw.encode()).hexdigest()
    ref = json.loads(gzip.decompress(EARLY.read_bytes()))
    assert digest == ref['pins'][logs.SOURCE]
    paths = [ROOT/'TIMING.md', EARLY, Path(__file__), Path(method.__file__),
             Path(cross_axis.__file__), Path(logs.__file__)]
    pins = {str(p.resolve().relative_to(Path.cwd())): sha256(p.read_bytes()).hexdigest() for p in paths}
    pins[logs.SOURCE] = digest
    rows = score(list(logs.read(StringIO(raw))), ref['rows'])
    stats = dict(all=summary(rows), held=summary([r for r in rows if r['held']]),
                 changed=summary([r for r in rows if not r['held']]))
    out = dict(pins=pins, stats=stats, rows=rows, cpu=process_time()-start)
    data = gzip.compress(json.dumps(out, allow_nan=False).encode(), mtime=0)
    with (ROOT/'timing.json.gz').open('xb') as f:
        f.write(data)
    print(stats, out['cpu'])


if __name__ == '__main__':
    main()

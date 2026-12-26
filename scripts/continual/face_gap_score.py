"""CL1284. Hold out continuous blocks of side camera centers."""
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import face_gap as gap, paddle_future_score as source

ROOT = Path('artifacts/cl1284_face_gap')


def save(root, files, start, **kwargs):
    pins = {str(p.resolve().relative_to(Path.cwd())): sha256(p.read_bytes()).hexdigest() for p in files}
    d = dict(**kwargs, pins=pins, cpu=process_time()-start)
    (root/'results.json').write_text(json.dumps(d, allow_nan=False)+'\n')
    print(round(d['cpu'], 2))


def measure(records):
    events = [r for d in records for r in d['events'] if r['hidden']]
    return dict(drops=len(records), used=sum(any(r['hidden'] and r['estimate'] and r['target'] is not None
                                               for r in d['events']) for d in records), **gap.grade(events))


def evaluate(history, session, group):
    out = []
    for j, (seed, data) in enumerate(history):
        d = session.drop(data, gap.gap(j))
        out.append(dict(seed=seed, j=j, group=group, **d))
    return out


def panel(rows):
    first = measure([r for r in rows if not r['j']])
    later = [r for r in rows if r['j']]
    omitted = []
    for g in range(4):
        m = measure([r for r in later if r['group'] != g])['mean']
        omitted.append({k:m[k]-m['online'] for k in ('frozen', 'reset', 'cold')})
    return dict(first=first, later=measure(later), omitted=omitted,
                gaps=[measure([r for r in later if r['j']%2 == i]) for i in (0,1)])


def main():
    start = process_time()
    files = {Path(__file__), Path(gap.__file__), ROOT/'PROTOCOL.md', Path(source.__file__),
             *map(Path, json.loads((source.ROOT/'results.json').read_text())['pins'])}
    learner = gap.Session(np.zeros((gap.DIM,2)))
    for history in source.panel(source.DONOR, files):
        for _, x in history:
            learner.drop(x)
    prior = learner.cold.weights()
    gap.PRIOR.write_text(json.dumps(prior.tolist(), allow_nan=False)+'\n')
    files.add(gap.PRIOR)
    reports = {}
    for name, role in source.PANELS:
        rows = []
        for g, history in enumerate(source.panel((name,role), files)):
            rows += evaluate(history, gap.Session(prior), g)
        stats = panel(rows)
        reports[name] = dict(stats=stats, rows=rows)
        print(name, {k:round(v,3) for k,v in stats['later']['mean'].items()})
    save(ROOT, files, start, panels=reports)


if __name__=='__main__':
    main()

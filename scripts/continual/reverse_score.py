"""CL923. Separate attainable alternatives from the teacher's own readout."""
from pathlib import Path
from time import process_time
import numpy as np
from . import reverse_trials as job
from .reverse_trials import ROOT, worker, digest, load


def evaluate(rows, name):
    old = np.array([r['original']['wins'] for r in rows])[:, :, -1]
    valid = np.array([r[name] is not None for r in rows])
    z = [r[name] for r in rows]
    legal = np.array([np.array(x['wins'])[:, :4] if x else np.zeros((3, 4), bool) for x in z])
    hit = np.array([x['hits'][0][:4] if x else [False]*4 for x in z])
    best = np.array([x['choice'] if x else 0 for x in z])
    assert not (legal[:, 0] & ~hit).any()
    ids = np.arange(len(rows))
    outcome, stable = legal[:, 0], legal.all(1)
    def compare(y, previous):
        picked = y[ids, best]
        return dict(total=int(picked.sum()), saved=int((picked & ~previous).sum()),
                    lost=int((~picked & previous).sum()), available=int((y.any(1) & ~previous).sum()),
                    each=y.sum(0).tolist())
    a, b = compare(outcome, old[:, 0]), compare(stable, old.all(1))
    faults = ~old[:, 0]
    rescues = int((stable[ids, best] & faults).sum())
    return dict(n=len(rows), invalid=int((~valid).sum()), original=int(old[:, 0].sum()),
                earlier_stable=int(old.all(1).sum()), contact=int(hit[ids, best].sum()),
                nominal=a, stable=b, stable_rescue=rescues,
                union_rescue=int((stable.any(1) & faults).sum()),
                opening_loss=int(sum(not outcome[i, best[i]] and r['leg']==0 for i, r in enumerate(rows))),
                advance=a['saved'] >= 6 and rescues >= 4 and a['saved'] > a['lost'] and b['saved'] > b['lost'])


def main():
    files = {Path(__file__), Path(job.__file__), Path(job.teach.__file__)}
    start = process_time()
    data = [load(ROOT/f'case-{i}.json.gz', files) for i in range(4)]
    rows = [r for d in data for r in d['rows']]
    assert len(rows) == len({(r['id'], r['leg']) for r in rows}) == 66
    assert all(d['cap'] == data[0]['cap'] for d in data)
    panels = {'all': rows, '909': [r for r in rows if r['game'] < 24],
              '914': [r for r in rows if r['game'] >= 24],
              'high': [r for r in rows if r['f'][1] > 1.25],
              'low': [r for r in rows if r['f'][1] < 1. and r['f'][5] < -.7]}
    report = {k: {v: evaluate(p, v) for v in ('original', 'mixed')} for k, p in panels.items()}
    for k, pair in report.items():
        for role, r in pair.items():
            print(k, role, r['n'], r['original'], r['contact'], r['nominal'], r['stable']['total'],
                  r['stable_rescue'], r['union_rescue'])
    worker._write(ROOT/'results.json', dict(report=report, cap=data[0]['cap'],
        cpu=sum(d['cpu'] for d in data)+process_time()-start,
        pins={str(p.resolve().relative_to(Path.cwd())): digest(p) for p in files}))


if __name__ == '__main__':
    main()

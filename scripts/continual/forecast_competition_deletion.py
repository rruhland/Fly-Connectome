"""CL1744. Decompose the two decisions where retaining uncertainty changed play."""
import json
from pathlib import Path

import numpy as np

from . import intercept_memory as direct, forecast_competition_native as run
from .forecast_competition_native import ROOT, motor

LIMITS = Path('artifacts/cl1665_inertial_release/trials.json.gz')
BANK = Path('artifacts/cl908_intercept_memory')


def test_groups(memory, row):
    comparison = row['revision']['compare']
    delta = np.subtract(comparison['rolling'],comparison['raw'])
    assert len(memory)==comparison['n']

    def score(accept, rotate=False):
        errors = np.array([e for e in memory if accept(e)],dtype=object)
        v = np.array([e['error'] for e in errors]).reshape(-1,5)
        if rotate:
            v = np.roll(v,2,axis=1)
        s = (.8*np.eye(5)+v.T@v)/(5+len(v))
        return dict(lessons=len(v),score=float(delta@np.linalg.solve(s,delta)))

    all_rows = lambda _:True
    checks = dict(all=score(all_rows),only_short=score(lambda e:e['short']),
                  only_long=score(lambda e:not e['short']),only_opening=score(lambda e:e['opening']),
                  follow_up=score(lambda e:not e['opening']),legal=score(lambda e:e['legal']),
                  fault=score(lambda e:not e['legal']),rotate=score(all_rows,True))
    assert abs(checks['all']['score']-comparison['score'])<1.e-8
    omit = {k:score(lambda e:e['game']!=k) for k in sorted({e['game'] for e in memory})}
    return dict(checks=checks,omit=omit)


def main():
    inputs = [ROOT/'branches.json.gz', ROOT/'results.json', ROOT/'AUDIT.md', LIMITS]
    branches = run.read(inputs[0])
    panel = json.loads(inputs[1].read_text())['panels']['1102']
    limits = np.asarray(run.read(LIMITS)['limits'])
    data = run.archive()
    parts = []
    for j in range(4):
        f = BANK/f'train-{j}.npz'
        inputs.append(f)
        with np.load(f) as d:
            parts.append((d['keys'],d['coordinates']))
    keys,codes = map(np.vstack,zip(*parts))
    bank = keys,codes,None
    prior = []
    report = {}
    for line in panel['rows'][:14]:
        i = line['i']
        name = line['checks']['carry']['source']
        group = run.pool(data,1102,i)
        g = group[name] if name in group else branches['branches'][name]
        obs = [o for p in g['points'] for o in p['obs']]
        for j,r in enumerate(g['requests']):
            t = r['tick']
            rev = r['revision']
            if i in (12,13) and j==2:
                report[line['id']] = test_groups(prior,r)
            ref = np.array(obs[t][3])
            initial = direct.read(bank,np.array(r['choice']['f']),ref,limits)

            def travel(f):
                u = motor.cal.reconcile(initial,direct.read(bank,np.asarray(f),ref,limits))
                return motor.travel(u,ref,limits)

            raw = motor.cal.replacement(obs[t+4][1])[0]
            actual = travel(raw)-travel(rev['later'])
            assert rev['learned_at']>4
            prior.append(dict(error=actual,opening=j==0,short=rev['length']<=4,
                              game=line['id'],legal=j<g['returns']))
    out = dict(decisions=report,pins={str(p):run.digest(p) for p in inputs})
    with (ROOT/'deletions.json').open('x') as f:
        json.dump(out,f,indent=2,allow_nan=False)
        f.write('\n')
    for k,m in report.items():
        print(k,m['checks'],sorted((v['score'],j) for j,v in m['omit'].items()))
    print(run.cpu())


if __name__=='__main__':
    main()

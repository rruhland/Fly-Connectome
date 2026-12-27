"""CL1832 retrospective. Trace changes in the estimator to the actuator."""
import json
from .return_speed_play import path, ROOT, ROLES, base


def contrast(m):
    differences = {key:0 for key in ('effect','choice','issued','measured','driveChange')}
    deltas = []
    trials = changed = reads = 0
    for g in range(8):
        for r in base.pair.read(ROOT/f'check-{g}.json.gz')['rows']:
            if not r['recovery']:
                continue
            a,b = [r['recovery'][k] for k in ('carry',m)]
            assert [v['t'] for v in a]==[v['t'] for v in b]
            errors = [abs(x['velocity']-y['velocity']) for x,y in zip(a,b,strict=True)]
            deltas.extend(errors)
            trials += 1
            changed += int(any(errors))
            q,h = [base.pair.read(path(k,r['i']))[0] for k in ('carry',m)]
            for s,t in zip(q['trace'],h['trace'],strict=True):
                assert s['i']==t['i']
                reads += 1
                for key in differences:
                    differences[key] += int(s.get(key)!=t.get(key))
    return dict(trials=trials,changed=changed,events=len(deltas),different=sum(e>0 for e in deltas),
                maximum=max(deltas),reads=reads,steps=differences)


if __name__=='__main__':
    report = {m:contrast(m) for m in ROLES if m!='carry'}
    with (ROOT/'influence.json').open('x') as f:
        json.dump(report,f,indent=2,allow_nan=False)
        f.write('\n')

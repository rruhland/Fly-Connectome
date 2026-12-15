"""CL291. Account for late and ordinary shots in each recovery comparison."""
from pathlib import Path
from . import expiry_trials as trial
from .expiry_trials import ROOT,ROLES,digest,_read,_write


def summary(rows,k):
    saved = lost = low = stable = late = invalid = missed = 0
    for r in rows:
        x = r['actions'][k]
        before = r['original']['award'][0]
        after = x['award'][0]
        saved += int(after and not before)
        lost += int(before and not after)
        low += int(x['low'] and after and not before)
        stable += int(all(x['award']))
        late += int(r['expired'] and after)
        invalid += int('invalid' in x)
        ref = r['actions']['control']
        missed += int(ref['low'] and ref['award'][0] and not before and not after)
    return dict(won=saved-lost+sum(r['original']['award'][0] for r in rows),
                saved=saved,lost=lost,low=low,stable=stable,late=late,invalid=invalid,missed=missed)


def report():
    files = {ROOT/'PROTOCOL.md',Path(__file__),Path(trial.__file__)}
    cpu = 0.
    panels = []
    for p,n in ((1,30),(2,29)):
        f = ROOT/f'panel-{p}.json'
        files.add(f)
        d = _read(f)
        assert all(digest(k)==v for k,v in d['pins'].items())
        cpu += d['cpu']
        if p==1:
            t,c = d['deadline'],d['center']
        assert t==d['deadline'] and c==d['center'] and len(d['rows'])==n
        panels.append(d['rows'])
    rows = sum(panels,[])
    scores = {k:[summary(x,k) for x in (*panels,rows)] for k in ROLES}
    passed = all(x['won']>y['won'] and x['saved']>=x['lost'] and not x['missed']
                 for x,y in zip(scores['timed'][:2],scores['control'][:2],strict=True))
    return dict(passed=passed,cpu=cpu,scores=scores,deadline=t,center=c,branches=sum(r['branches'] for r in rows),
                late=sum(r['expired'] for r in rows),pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    for k,v in d['scores'].items():
        print(k,v[0]['won'],v[1]['won'],v[2])
    print({k:v for k,v in d.items() if k not in ('pins','scores')})

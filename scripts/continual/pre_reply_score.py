"""CL274. Count distinct launches with a solution for each preparation."""
from collections import Counter
from pathlib import Path
import numpy as np
from . import pre_reply as job
from .pre_reply import ROLES,ROOT,digest,_read,_write


def summary(rows,i):
    hit,won,stable = set(),set(),set()
    rejected = Counter()
    gap = []
    for r in rows:
        v = r['trials'][i]
        if 'invalid' in v:
            rejected[v['invalid']['kind']] += 1
            continue
        h = v['approach']
        if h is None:
            assert not any(v['award'])
            continue
        gap.append(float(np.linalg.norm(np.subtract(h[1:4],h[4:7]))))
        if h[18]:
            hit.add(r['launch'])
        if v['award'][0]:
            assert h[18]
            won.add(r['launch'])
            if all(v['award']):
                stable.add(r['launch'])
    return dict(valid=len(rows)-sum(rejected.values()),rejected=dict(rejected),measured=len(gap),
                gap_mm=1000*float(np.median(gap)) if gap else None,
                hit=sorted(hit),won=sorted(won),stable=sorted(stable))


def report():
    files = {Path(__file__),Path(job.__file__)}
    cpu,rows,checks = 0.,[],[]
    for stem,n in [('cuts',4),('panel',2)]:
        for i in range(n):
            path = ROOT/f'{stem}-{i}.json'
            files.add(path)
            d = _read(path)
            assert all(digest(k)==v for k,v in d['pins'].items())
            cpu += d['cpu']
            if stem=='panel':
                assert tuple(d['roles'])==ROLES
                rows += d['rows']
                checks += d['checks']
    assert len(rows)==len({(r['launch'],r['slot']) for r in rows})==57
    assert len({r['launch'] for r in rows})==11
    assert len(checks)==len({tuple(v['index']) for v in checks})==85
    error = max(max(v['errors']) for v in checks)
    assert error<=1.e-8
    results = {name:summary(rows,i) for i,name in enumerate(ROLES)}
    assert not results['original']['hit']
    return dict(results=results,cpu=cpu,max_error=error,common=len(results['common']['stable'])>=3,
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['cpu'],r['max_error'])
    for k,v in r['results'].items():
        print(k,v)

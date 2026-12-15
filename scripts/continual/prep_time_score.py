"""CL272. Score complete starts at each diagnostic head start separately."""
from collections import Counter
from pathlib import Path
import numpy as np
from . import prep_time as job
from .prep_time import ROOT,TIMES,digest,_read,_write


def med(seq):
    return float(np.median(seq)) if seq else None


def summary(rows,j):
    valid,close,hit,won,stable = [],[],set(),set(),set()
    faults = Counter()
    for r in rows:
        v = r['trials'][j]
        if 'invalid' in v:
            faults[v['invalid']['kind']] += 1
            continue
        valid.append(v)
        h = v['approach']
        if h is None:
            assert not any(v['award'])
            continue
        launch = r['launch']
        close.append(h)
        if h[18]:
            hit.add(launch)
        if v['award'][0]:
            assert h[18]
            won.add(launch)
            if all(v['award']):
                stable.add(launch)
    return dict(ticks=TIMES[j],valid=len(valid),rejected=dict(faults),approaches=len(close),
            windup=med([v['windup_error'] for v in valid]),reference=med([v['windup_ref_error'] for v in valid]),
            offset_mm=med([1000*np.linalg.norm(np.subtract(h[1:4],h[4:7])) for h in close]),
            vertical_mm=med([1000*(h[6]-h[3]) for h in close]),
            hit=sorted(hit),won=sorted(won),stable=sorted(stable))


def report():
    files = {Path(__file__),Path(job.__file__)}
    cpu = 0.
    rows = []
    for p in range(2):
        path = ROOT/f'panel-{p}.json'
        files.add(path)
        data = _read(path)
        assert tuple(data['times'])==TIMES
        assert all(digest(k)==v for k,v in data['pins'].items())
        cpu += data['cpu']
        rows += data['rows']
    assert len(set(r['launch'] for r in rows))==11
    assert len(set((r['launch'],r['slot']) for r in rows))==len(rows)
    trials = [summary(rows,j) for j in range(len(TIMES))]
    assert not trials[0]['hit']
    return dict(options=len(rows),times=trials,cpu=cpu,early=len(trials[1]['stable'])>=3,
                limited=len(trials[-1]['hit'])<6,
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    for t in r['times']:
        print(t)

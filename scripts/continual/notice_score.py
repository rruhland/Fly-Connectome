"""CL273. Grade earlier movement with the actual time and prior arm state."""
from pathlib import Path
import numpy as np
from . import notice_trials as job
from .notice_trials import ROOT,digest,_read,_write

ROLES = ('normal','first','third','fifth')


def summary(rows,j):
    dist = []
    hit,won,stable = [],[],[]
    for r in rows:
        a = np.asarray(r['approach'][j])
        y = np.asarray(r['awards'][j])
        contacts = a[:,18].astype(bool)
        assert np.all(contacts|~y[:,0])
        dist.extend(np.linalg.norm(a[:,1:4]-a[:,4:7],axis=1))
        if contacts.any():
            hit.append(r['launch'])
        if y[:,0].any():
            won.append(r['launch'])
        if y.all(1).any():
            stable.append(r['launch'])
    return dict(hit=hit,won=won,stable=stable,distance=float(np.median(dist))*1000)


def report():
    files = {Path(__file__),Path(job.__file__)}
    rows = []
    cpu = 0.
    for panel in (0,1):
        path = ROOT/f'panel-{panel}.json'
        files.add(path)
        d = _read(path)
        assert all(digest(f)==v for f,v in d['pins'].items())
        cpu += d['cpu']
        rows.extend(d['rows'])
    assert len(rows)==len({r['launch'] for r in rows})==11
    assert sum(len(r['slots']) for r in rows)==57
    outcomes = {k:summary(rows,j) for j,k in enumerate(ROLES)}
    assert not outcomes['normal']['hit']
    return dict(scores=outcomes,cpu=cpu,unique=sum(r['unique'] for r in rows),
            advance=any(len(v['stable'])>=3 for v in outcomes.values()),
            pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    scores = report()
    _write(ROOT/'results.json',scores)
    print(scores)

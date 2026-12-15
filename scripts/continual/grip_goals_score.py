"""CL131. Does changing the grip change the useful choice?"""
from pathlib import Path
import numpy as np
from . import grip_goals as job
from .grip_goals import ROOT,TWIST,ACTIONS,_read,_write,digest

PANELS = dict(later=np.arange(55),earned=np.arange(55,96))


def load():
    files = {Path(__file__)}
    cpu = 0.
    rows = []
    for j,k in enumerate(TWIST):
        f = ROOT/f'trial-{j}.json'
        files.add(f)
        meta = _read(f)
        assert meta['step']==k and all(digest(z)==v for z,v in meta['pins'].items())
        cpu += meta['cpu']
        with np.load(f.with_suffix('.npz')) as r:
            rows.append(dict(r))
    for row in rows:
        for key in ('index','launch','onset'):
            np.testing.assert_array_equal(row[key],rows[0][key])
        assert not (row['sides'][~row['tested']]).any()
        assert (row['tested'][:,0]==row['valid'][:,None]).all()
        assert (row['tested'][:,1:]==(row['sides'][:,:1]!=0)).all()
    d = {k:np.stack([r[k] for r in rows]) for k in ('sides','valid','tested')}
    d.update({k:rows[0][k] for k in ('index','launch','onset')})
    assert set(d['launch'][:55]).isdisjoint(d['launch'][55:])
    return d,cpu,files


def conflict(hit):
    best = hit.any(-1).sum(0)
    joint = hit.sum(0).max(-1)
    return dict(separate=int(best.sum()),shared=int(joint.sum()),cases=np.flatnonzero(best>joint).tolist())


def agreement(sides,ids):
    neutral = sides[-1,ids,0]
    out = []
    for slot,step in enumerate(TWIST[:-1]):
        # Fixed intersection of the two action ranges. Score all outcomes and
        # separately nominal reference wins to expose trivial agreement on failures.
        subset = np.flatnonzero(abs(ACTIONS+step)<=3)
        target = neutral[:,subset]
        scores = {}
        for key,use in [('original',subset),('shifted',subset+step)]:
            candidate = sides[slot,ids,0][:,use]
            scores[key] = dict(equal=int((candidate==target).sum()),
               preserved=int(((candidate==target)&(target!=0)).sum()))
        out.append(dict(step=int(step),n=int(target.size),legal=int(np.count_nonzero(target)),**scores))
    return out


def score(sides,ids):
    groups = {}
    for step in (1,3):
        rows = sides[abs(TWIST)==step][:,ids]
        group = dict(legal=conflict(rows[:,:,0]!=0))
        for name,goal in [('left',-1),('right',1)]:
            group[name] = conflict(rows[:,:,0]==goal)
            group[name+'_paired'] = conflict((rows==goal).all(2))
        group['advance'] = len(group['left']['cases'])+len(group['right']['cases'])>=8
        groups[str(step)] = group
    return dict(groups=groups,agreement=agreement(sides,ids))


def report():
    d,cpu,files = load()
    results = {name:score(d['sides'],ids) for name,ids in PANELS.items()}
    advance = [int(step) for step in ('1','3') if all(r['groups'][step]['advance'] for r in results.values())]
    return dict(panels=results,advance=advance,cpu=cpu,invalid=int((~d['valid']).sum()),calls=int(d['tested'].sum()),
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    out = report()
    _write(ROOT/'results.json',out)
    print(out['advance'],out['cpu'],out['calls'],out['invalid'])
    for panel,r in out['panels'].items():
        for k,v in r['groups'].items():
            print(panel,k,[(a,b['separate'],b['shared']) for a,b in v.items() if isinstance(b,dict)])
        for x in r['agreement']:
            print(x['step'],x['n'],x['legal'],x['original'],x['shifted'])

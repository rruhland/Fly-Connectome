"""CL220. Check the paired design and quantify projection and native outcomes."""
from pathlib import Path
from time import process_time
import numpy as np
from . import low_aim as trial, exit_signal as diagnostic
from .low_aim import ROOT,previous,impact,digest,_read,_write


def alternatives(e,face):
    v = e[2:5]
    xy = np.array([0.,.55])-e[5:7]
    centered = np.r_[xy*np.linalg.norm(v[:2])/np.linalg.norm(xy),v[2]]
    return dict(original=[v],azimuth=[centered],drive=v+1.935*np.arange(1,21)[:,None]*.05*face)


def diagnostic_grade(r):
    d = impact.measurements(r)
    select = np.flatnonzero(d['hit']&(d['radius']<.076))
    tests = dict(original=[],azimuth=[],drive=[])
    for j in select:
        e = r['exit'][j]
        def legal(v):
            return v[1]>0. and diagnostic.kind(diagnostic.project([*e[5:8],*v]))=='in'
        for k,values in alternatives(e,d['face'][j]).items():
            if any(legal(v) for v in values):
                tests[k].append(int(j))
    return dict(hit=int(d['hit'].sum()),inside=len(select),
                native=np.flatnonzero(r['outcome'][:,0]).tolist(),**tests)


def summarize(z):
    hit = z['approach'][:,18]==1
    forward = hit&(z['exit'][:,1]==1)&(z['exit'][:,3]>0.)
    y = z['outcome']
    result = dict(count=len(hit),hit=int(hit.sum()),forward=int(forward.sum()),
                  nominal=np.flatnonzero(y[:,0]).tolist(),stable=np.flatnonzero(y.all(1)).tolist())
    if 'target' in z and len(hit) and np.isfinite(z['target']).all():
        result['lateral'] = float(np.median(abs(z['target'][:,22])))
        q = z['approach'][:,10:15]
        result['angle'] = float(np.nanmedian(abs(q-z['target'][:,7:12]).max(1)))
    return result


def report():
    start = process_time()
    files = {Path(__file__),Path(diagnostic.__file__),Path(trial.__file__),ROOT/'PROTOCOL.md'}
    roster = previous.roster(files)
    rows = {}
    cpu = 0.
    for k in range(4):
        for root in (previous.ROOT,ROOT):
            path = root/f'trial-{k}.npz'
            files.update([path,path.with_suffix('.json')])
            data = _read(path.with_suffix('.json'))
            assert all(digest(f)==h for f,h in data['pins'].items())
            with np.load(path) as f:
                a = dict(f)
            if root==previous.ROOT:
                old = a
                continue
            cpu += data['cpu']
        for j,i in enumerate(old['index']):
            assert i not in rows
            take = a['index']==i
            count = a['count'][take][0]
            assert take.sum()==11+2*count[-1]
            v = {name:x[take] for name,x in a.items()}
            np.testing.assert_array_equal(trial.bins(v['target'][11::2]),trial.bins(v['target'][12::2]))
            def part(s):
                return {name:x[s] for name,x in v.items()}
            rows[int(i)] = dict(count=count.tolist(),control=summarize(part(slice(11))),
                depth=summarize(part(slice(11,None,2))),aim=summarize(part(slice(12,None,2))),
                explore=diagnostic_grade({key:old[key][j] for key in ('approach','pre','exit','outcome')}),
                reference=diagnostic_grade(part(slice(11))))
    assert sorted(rows)==sorted(roster)
    totals = {}
    branches = 0
    for key in ('control','depth','aim'):
        values = [v[key] for v in rows.values()]
        def count(role):
            return [i for i,v in rows.items() if v[key][role]]
        legal = sum(len(v['nominal']) for v in values)
        totals[key] = dict(**{field:sum(v[field] for v in values) for field in ('count','hit','forward')},
                    legal=legal,nominal=count('nominal'),stable=count('stable'))
        branches += totals[key]['count']+2*(totals[key]['count'] if key=='control' else legal)
    for key in ('explore','reference'):
        totals[key] = {k:[sum(len(v[key][k]) for v in rows.values()),[i for i,v in rows.items() if v[key][k]]]
                       for k in ('native','original','drive','azimuth')}
        totals[key].update({k:sum(v[key][k] for v in rows.values()) for k in ('hit','inside')})
    gains = set(totals['aim']['stable'])-set(totals['control']['nominal'])
    passed = len(gains)>=2 and len(totals['aim']['stable'])>len(totals['depth']['stable'])
    return dict(cpu=cpu+process_time()-start,rows={str(k):v for k,v in rows.items()},branches=branches,
                totals=totals,passed=passed,pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    record = report()
    _write(ROOT/'results.json',record)
    print(record['totals'],record['branches'],record['cpu'])

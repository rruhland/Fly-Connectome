"""CL167. Rebuild the one-write decision from table cameras and score the first flight."""
from pathlib import Path
import sys
import numpy as np
from . import single_drop as run
from .single_drop import ROOT,SEED,TOOLS,ROLES,CAP,PROFILES,drop,old,_read,_write,digest


def metrics(d):
    t = d['trial']
    rise = drop.j.s.feedback.first_flight(d)
    travel = 200.
    if rise is not None:
        start,apex = t['events'][1:3]
        assert start['kind']=='contact' and apex['kind']=='bounce' and start['index']==apex['index']==1
        travel = float(1000*np.linalg.norm(np.subtract(apex['ball'][:2],start['ball'][:2])))
    verified = [k for k,_ in d['proof']['verified']]
    return dict(rise=rise,drift=travel,angle=d['amount'],flights=drop.j.s.base.consecutive(verified),
                alive=t['reason'] is None)


def summary(rows):
    out = {}
    for role in ROLES:
        g = [r['trials'][role] for r in rows]
        x = np.array([v['drift'] for v in g])
        y = np.array([r['trials']['write']['drift'] for r in rows])
        rise = [v['rise'] for v in g if v['rise'] is not None]
        out[role] = dict(median=float(np.median(x)),mean=float(np.mean(x)),
                         rise=float(np.median(rise)) if rise else None,awards=len(rise),
                         flights=sum(v['flights'] for v in g),active=sum(v['alive'] for v in g),
                         improved=int((y<x).sum()),worse=int((y>x).sum()))
    passed = out['write']['awards']>=6 and all(out[r]['median']-out['write']['median']>=15
                    and out[r]['improved']>=5 for r in ('zero','sign'))
    errors = []
    for k in range(3):
        e = [abs(r['angles'][k]-r['truth']) for r in rows if r['angles'][k] is not None]
        errors.append(dict(seen=len(e),median=float(np.median(e)) if e else None))
    return dict(n=len(rows),stats=out,errors=errors,passed=passed)


def report(reissue=True):
    sys.setrecursionlimit(5000)
    if reissue:
        from scripts.experimental import tt2380_wrist_timing as study
    files = {Path(__file__),Path(run.__file__)}
    rows = []
    model = run.prior.train(files)[0]['carry']
    cpu = 0.
    for slot,truth in enumerate(TOOLS):
        meta = ROOT/f'run-{slot}.json'
        files.add(meta)
        m = _read(meta)
        assert all(digest(f)==h for f,h in m['pins'].items())
        part,cost = run.check(slot,files)
        assert cost==m['table_cpu']
        cpu += cost+m['cpu']
        for i,row in enumerate(part):
            j = slot*4+i
            profile = PROFILES[j%2]
            path = ROOT/f'first-{j}.npz'
            assert m['pins'][str(path)]==digest(path)
            with np.load(path) as f:
                moves = run.corrections(row['angles'][1],f['rgb'],model)
            trials = {}
            for role in ROLES:
                path = ROOT/f'{j}-{role}.json.gz'
                assert digest(path)==m['pins'][str(path)]
                d = _read(path)
                t = d['trial']
                assert d['amount']==moves[role] and d['method']==role and d['role']=='frozen' and d['act']==0
                assert t['seed']==SEED+j and t['view']=='wrist'
                assert all(t['physics'][k]==v for k,v in profile.items())
                assert all(v==profile.get(k,1.) for k,v in t['physics'].items())
                assert t['ticks']==len(d['history'])==len(t['actions'])<=CAP
                assert t['ticks']==CAP or t['reason']
                assert np.max(np.abs(t['actions']))<=.35 and not np.any(np.array(t['actions'])[:,5])
                assert d['final']==dict(e=.8,g=9.81,bias=[0.,0.],trials=0,drift=0.,slide=d['final']['slide'])
                if role=='write':
                    first = d['history'][0],t['events'][0]
                assert first==(d['history'][0],t['events'][0])
                if reissue:
                    with old.controller(d['amount']):
                        drop.j.reissue(study,d)
                trials[role] = metrics(d)
            rows.append(dict(**row,truth=truth,panel=i//2,physics=j%2,trials=trials))
    assert len(set(r['launch'] for r in rows))==len(rows)==16
    panels = [summary([r for r in rows if r['panel']==k]) for k in range(2)]
    groups = {k:summary([r for r in rows if r['legal']==v]) for k,v in [('legal',True),('fault',False)]
              if any(r['legal']==v for r in rows)}
    fault = groups.get('fault',{}).get('stats',{}).get('zero',{})
    return dict(all=summary(rows),panels=panels,groups=groups,rows=rows,cpu=cpu,
                advance=all(p['passed'] for p in panels),
                faults_help=fault.get('improved',0)>=max(3,fault.get('worse',0)+1),
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['advance'],r['faults_help'],r['cpu'])
    for p in [r['all'],*r['panels'],*r['groups'].values()]:
        print(p['n'],p['errors'])
        print({k:[round(v['median'],1),v['improved'],v['worse'],v['active']] for k,v in p['stats'].items()})

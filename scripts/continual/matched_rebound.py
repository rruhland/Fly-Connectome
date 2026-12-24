"""CL835. Fixed-command replay at matched second strikes and expiries."""
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import subprocess
import numpy as np
from . import crossed_desk as study, motion_quality as motion

ROOT=Path('artifacts/cl835_matched_rebound')
FIELDS=('speed','jerk_per_speed','rate','reversals','path_deg')


def score(q):
    d=motion.score(np.arange(len(q))/30.,q,motion.AXES)
    a=d['arm']
    a['turns']=[d[k]['reversals'] for k in motion.AXES]
    a['rate']=a['reversals']/a['active_s'] if a['active_s'] else None
    return a


def rows(engine):
    parent=json.loads((study.ROOT/'results.json').read_text())
    offers={(r['seed'],k):r for k,rr in parent['groups'].items() for r in rr}
    for g in range(6):
        p=study.path(g)
        assert sha256(p.read_bytes()).hexdigest()==parent['hashes'][str(p)]
        for r in study.sim.play.read(p):
            prep=r['prefix']['prep']
            trace=r['trace']
            u=[v['issued'] for v in prep+trace]
            engine.stdin.write(json.dumps(dict(commands=u,sign=r['sign']))+'\n')
            engine.stdin.flush()
            actual,quiet=json.loads(engine.stdout.readline())
            assert actual==[v['measured'] for v in prep+trace]
            if r['level'] is None:
                assert not any(t['started'] for t in trace)
                continue
            row=offers[r['seed'],r['role']]
            frames=dict(assigned=np.array(actual[len(prep):]),quiet=np.array(quiet[len(prep):]),
                        target=np.array(u[len(prep):]))
            times=np.array([t['i']/30 for t in trace])
            stop=next((j for j,t in enumerate(trace) if t['stopped']),None)
            center=None
            windows={}
            if row['gate'] is not None and len(row['contacts'])>=2:
                hit=row['contacts'][1][3]
                center=int(abs(times-hit).argmin())
                assert abs(times[center]-hit)<=1/60+1.e-10
                if center>=6 and center+6<len(times):
                    windows.update(before=(center-6,center),after=(center,center+6),strike=(center-6,center+6))
            if row['gate'] is not None and stop is not None and stop+6<len(times):
                assert (frames['target'][stop:]==frames['target'][stop]).all()
                windows['hold']=(stop,stop+6)
            data={name:{k:score(q[i:j+1]) for k,q in frames.items()} for name,(i,j) in windows.items()}
            yield dict(seed=r['seed'],role=r['role'],sign=r['sign'],center=center,stop=stop,windows=data)


def describe(group):
    def stats(key):
        vals=[(v[key],s) for s,v in group.items() if v[key] is not None]
        return dict(n=len(vals),med=median(x for x,s in vals) if vals else None,
                    worst=list(max(vals)) if vals else None)
    return dict(n=len(group),turns=[sum(r['turns'][j] for r in group.values()) for j in range(5)],
                **{key:stats(key) for key in FIELDS})


def difference(a,b):
    assert a.keys()==b.keys()
    def stats(key):
        d=[x[key]-b[s][key] for s,x in a.items() if x[key] is not None and b[s][key] is not None]
        return dict(n=len(d),higher=sum(t>1.e-8 for t in d),lower=sum(t< -1.e-8 for t in d),
                    median=median(d) if d else None)
    return {key:stats(key) for key in FIELDS}


def summary(data):
    result={}
    for phase in ('strike','before','after','hold'):
        keys={k:{r['seed'] for r in data if r['role']==k and phase in r['windows']} for k in study.ROLES}
        common=set.intersection(*keys.values())
        out=dict(eligible={k:len(v) for k,v in keys.items()},included=sorted(common),
                 excluded=sorted({r['seed'] for r in data}-common))
        for source in ('assigned','quiet','target'):
            by_role={k:{r['seed']:r['windows'][phase][source] for r in data if r['role']==k and
                        r['seed'] in common} for k in study.ROLES}
            out[source]=dict(arms={k:describe(v) for k,v in by_role.items()},
                             comparisons={k:difference(by_role['body'],by_role[k]) for k in ('learn','frozen')})
        result[phase]=out
    flags={}
    for source in ('assigned','quiet'):
        arms=result['strike'][source]['arms']
        flags[source]={k:arms['body'][k]['med']>1.1*arms['learn'][k]['med'] for k in ('rate','jerk_per_speed')}
    return dict(scores=result,excess=flags)


if __name__=='__main__':
    from time import process_time
    import resource
    start=process_time()
    with subprocess.Popen(['node','scripts/continual/matched_rebound.cjs'],text=True,
                          stdin=subprocess.PIPE,stdout=subprocess.PIPE) as engine:
        data=list(rows(engine))
    assert engine.returncode==0
    d=dict(summary(data),rows=data)
    (ROOT/'results.json').write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
    child=resource.getrusage(resource.RUSAGE_CHILDREN)
    print(d['excess'],'CPU',process_time()-start+child.ru_utime+child.ru_stime)

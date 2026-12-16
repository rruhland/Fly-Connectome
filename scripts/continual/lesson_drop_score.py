"""Audit wrist-only first releases conditioned on single table strokes."""
from pathlib import Path
import numpy as np
from . import lesson_drop as job,visible_returns_score as check
from .lesson_drop import ROOT,ROLES,optical,response,digest,_read,_write


def first(v):
    return v['drift'][0] if v['drift'] else .20


def compare(rows,role,control):
    def gains(group):
        return sum(r['trials'][role]['score']-r['trials'][control]['score'] for r in group)
    better = sum(first(r['trials'][role])<first(r['trials'][control]) for r in rows)
    profiles = [gains([r for r in rows if r['profile']==i]) for i in range(2)]
    donors = [gains([r for r in rows if r['won']==i]) for i in (False,True)]
    return dict(better=better,profiles=profiles,donors=donors,passed=better>=6 and min(profiles+donors)>0)


def report():
    from scripts.experimental import tt1065_rotary_transfer as body
    arm = body.Arm()
    files = {Path(__file__),Path(job.__file__),Path(check.__file__),optical.DATA}
    with np.load(optical.DATA) as z:
        factor,n = response.learn(z)
    rows,times = [],[]
    cpu = 0.
    for slot in range(4):
        path = ROOT/f'case-{slot}.json.gz'
        files.add(path)
        d = _read(path)
        assert all(digest(k)==v for k,v in d['pins'].items())
        assert (slot,d['factor'],d['n'],d['settings'])==(d['slot'],factor,n,job.PROFILES[slot%2])
        cpu += d['cpu']
        for r,donor in zip(d['rows'],job.donors(arm,slot,files),strict=True):
            assert r['donor']==donor
            trials = {}
            for role,x in zip(ROLES,r['trials'],strict=True):
                assert x['control']==role
                v,t = check.reissue(arm,x,factor,donor['offsets'][role])
                assert v['seed']==donor['seed'] and v['view']=='wrist' and v['ticks']<=120
                assert x['history'][0][:3]==r['trials'][0]['history'][0][:3]
                trials[role] = v
                times.extend(t)
            rows.append(dict(id=donor['id'],won=donor['won'],read=donor['note']['error'] is not None,
                             mount=slot//2+1,profile=slot%2,offsets=donor['offsets'],trials=trials))
    assert len({r['trials']['zero']['seed'] for r in rows})==8
    stats = {}
    for role in ROLES:
        group = [r['trials'][role] for r in rows]
        stats[role] = dict(flights=sum(r['score'] for r in group),ticks=sum(r['ticks'] for r in group),
                     median=float(np.median([first(r) for r in group])),missing=sum(not r['drift'] for r in group),
                     full=sum(r['ticks']==120 for r in group))
    tests = {role:compare(rows,'wrist',role) for role in ROLES if role!='wrist'}
    cost = np.array(times)/1.e6
    return dict(rows=rows,cpu=cpu,stats=stats,tests=tests,latency=dict(n=len(cost),
             p99=np.percentile(cost,99,axis=0).tolist(),late=(cost>1000/60).sum(axis=0).tolist()),
             pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print(d['stats'],d['tests'],d['latency'],d['cpu'])
    for r in d['rows']:
        print(r['mount'],r['profile'],r['id'],r['won'],r['read'],
              *[(v['score'],round(first(v)*1000,2)) for v in r['trials'].values()])

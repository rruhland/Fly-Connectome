"""Check public command generation, first divergence and independent flight counts."""
from pathlib import Path
from statistics import mean
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2380_wrist_timing as T
from .tt4_transfer_trial import _hash,_read,_write

A,F,L = T.A,T.F,T.L
ROOT = Path('artifacts/tt2381_timing_audit')


def verify(d,actor,seed,k,p):
    t,h,proof = d['trial'],d['history'],d['proof']
    assert t['view']=='wrist' and t['seed']==seed and t['physics']==p['physics'][k]
    assert proof['gap']>0 and proof['trace']==t['motor']['goals_and_force_sha256']
    assert [e['index'] for e in t['events'] if e['kind']=='bounce']==[j for j,v in proof['verified']]
    assert t['ticks']==len(h)<=p['cap'] and (t['reason'] or t['ticks']==p['cap'])
    assert d['hardware']==_read(T.E.H.pilot.ROOT/'summary.json')['hardware']
    assert actor.bounce.state()==d['before']
    actor.begin('bounce')
    for row,u in zip(h,t['actions'],strict=True):
        assert A.command(actor,row)==u and actor.history[-1]==row
    assert actor.bounce.state()==d['final'] and actor.bounce.delay==d['delay']
    grade = A.A.grade(t,d['rise'])
    assert grade['count']==F.B.count(t)
    return dict(**grade,key=k,role=d['role'],delay=d['delay'],awards=t['score'],
                collider=t['events'][-1].get('collider'),gap=proof['gap'])


def report():
    p = _read(T.PLAN)
    A.check(p)
    nominal,_ = A.cameras()
    files = [Path(__file__),T.PLAN]
    rows = []
    for seed,k in T.JOBS:
        b = _read(T.path(k,'table'))
        assert b['before']==dict(e=.8,g=9.81,bias=[0.,0.],trials=0)
        for role in T.ROLES:
            f = T.path(k,role)
            files.append(f)
            d = _read(f)
            assert d['protocol']==_hash(T.PLAN) and d['role']==role
            assert d['limits']==b['limits'] and d['before']==b['before']
            a = T.actor(nominal,np.array(d['limits']),role)
            r = verify(d,a,seed,k,p)
            t = d['trial']
            hit = next(e['step'] for e in t['events'] if e['kind']=='contact')
            first = next((i for i,(x,y) in enumerate(zip(b['trial']['actions'],t['actions'])) if x!=y),None)
            assert t['events'][0]==b['trial']['events'][0]
            if role=='table':
                assert first is None and r['delay']>0.
            else:
                assert first is not None and d['history'][:first+1]==b['history'][:first+1]
                if role=='frozen':
                    assert first>=hit and r['delay']==b['delay'] and d['final']==d['before']
                    assert not a.bounce.updates and b['rise']==d['rise']
                else:
                    assert r['delay']==dict(three=.05,zero=0.)[role] and first<hit
            rows.append(dict(**r,first=first,hit=hit))
    stats = {}
    for role in T.ROLES:
        sub = [r for r in rows if r['role']==role]
        stats[role] = dict(thirty=sum(r['count']>=30 for r in sub),
            cap=sum(r['reason'] is None for r in sub),mae=mean(abs(r['rise']-120.) for r in sub))
    x,y,z,q = stats.values()
    return dict(pins=L.W.pins(files),rows=rows,stats=stats,target=x['thirty']>=3,
        learned=x['thirty']>y['thirty'] and x['cap']>=y['cap'] and x['mae']<y['mae'],
        lead=x['thirty']>=z['thirty']+2,adapt=x['thirty']>=q['thirty']+2)


if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    s = report()
    _write(ROOT/'summary.json',s)
    print(s['stats'],s['learned'],s['lead'],s['adapt'])

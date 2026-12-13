"""Verify timing and learning interventions at the stronger assumed response."""
from pathlib import Path
from statistics import mean
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2348_transfer_controls as C
from .tt4_transfer_trial import _hash,_read,_write

A,F,V,L = C.A,C.F,C.V,C.L
ROOT = Path('artifacts/tt2349_transfer_audit')


def report():
    p = _read(C.PLAN)
    A.check(p)
    source = _read(C.H.ROOT/'summary.json')
    A.check(source)
    reference = [r for r in source['rows'] if r['role']=='assumed']
    assert len(reference)==source['stats']['assumed']['thirty']==4
    nominal,_ = A.cameras()
    files = [Path(__file__),C.PLAN,C.H.ROOT/'summary.json']
    rows = []
    for seed,k in F.JOBS:
        b = _read(V.path(k,'assumed'))
        for role in C.ROLES:
            path = C.ROOT/f'{k}-{role}.json.gz'
            files.append(path)
            d = _read(path)
            t,h,proof = d['trial'],d['history'],d['proof']
            assert d['protocol']==_hash(C.PLAN) and d['role']==role and d['limits']==b['limits']
            assert t['view']=='wrist' and t['seed']==seed and t['physics']==p['physics'][k]
            assert proof['gap']>0 and proof['trace']==t['motor']['goals_and_force_sha256']
            assert [e['index'] for e in t['events'] if e['kind']=='bounce']==[j for j,v in proof['verified']]
            assert t['ticks']==len(h)<=L.CAP and (t['reason'] or t['ticks']==L.CAP)
            a = C.actor(nominal,np.array(d['limits']),role)
            assert a.bounce.state()==b['before']['bounce']
            a.begin('bounce')
            for row,u in zip(h,t['actions'],strict=True):
                assert A.command(a,row)==u and a.history[-1]==row
            assert a.bounce.state()==d['final'] and a.bounce.delay==d['delay']
            first = next(i for i,(x,y) in enumerate(zip(b['trial']['actions'],t['actions'])) if x!=y)
            assert h[:first+1]==b['history'][:first+1]
            hit = next(e['step'] for e in t['events'] if e['kind']=='contact')
            if role=='zero':
                assert d['delay']==0. and first<hit
            else:
                assert d['delay']>0. and first>=hit and b['before']['bounce']==d['final']
                assert not a.bounce.updates
            grade = A.A.grade(t,d['rise'])
            rows.append(dict(**grade,key=k,role=role,first=first,hit=hit,delay=d['delay'],
                awards=t['score'],collider=t['events'][-1].get('collider'),gap=proof['gap']))
    stats = {}
    for role in C.ROLES:
        sub = [r for r in rows if r['role']==role]
        n = sum(r['count']>=30 for r in sub)
        stats[role] = dict(thirty=n,cap=sum(r['reason'] is None for r in sub),
                           mae=mean(abs(r['rise']-120.) for r in sub),loss_of_two=n<=2)
    return dict(pins=L.W.pins(files),rows=rows,stats=stats)


if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    s = report()
    _write(ROOT/'summary.json',s)
    print(s['stats'])

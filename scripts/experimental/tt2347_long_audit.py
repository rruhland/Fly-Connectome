"""Rebuild every public action across the previous time boundary."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2346_long_slide as L
from .tt4_transfer_trial import _hash,_read,_write

A,F,V = L.A,L.F,L.V
ROOT = Path('artifacts/tt2347_long_audit')


def report():
    p = _read(L.PLAN)
    A.check(p)
    nominal,_ = A.cameras()
    files = [Path(__file__),L.PLAN]
    rows = []
    for seed,k in F.JOBS:
        for role in L.ROLES:
            f = L.ROOT/f'{k}-{role}.json.gz'
            files.append(f)
            d,b = _read(f),_read(V.path(k,role))
            assert d['protocol']==_hash(L.PLAN) and d['role']==b['role']==role
            t,u,proof = d['trial'],b['trial'],d['proof']
            assert t['seed']==seed and t['physics']==p['physics'][k] and t['view']=='wrist'
            assert t['actions'][:270]==u['actions'] and t['events'][:len(u['events'])]==u['events']
            assert proof['gap']>0 and proof['trace']==t['motor']['goals_and_force_sha256']
            assert [e['index'] for e in t['events'] if e['kind']=='bounce']==[j for j,v in proof['verified']]
            assert proof['verified'][:u['score']]==b['proof']['verified']
            assert 270<t['ticks']<=L.CAP and (t['reason'] or t['ticks']==L.CAP)
            history = b['history']+d['history']
            assert t['ticks']==len(history)
            a = F.actor(nominal,np.array(b['limits']),role)
            assert a.bounce.state()==b['before']['bounce']
            a.begin('bounce')
            for j,(row,cmd) in enumerate(zip(history,t['actions'],strict=True)):
                if j==270:
                    assert a.bounce.state()==b['changed']['bounce']
                assert A.command(a,row)==cmd and a.history[-1]==row
            assert a.bounce.state()==d['final']
            n = F.B.count(t)
            assert n>=F.B.count(u)
            contacts = [e for e in t['events'] if e['kind']=='contact']
            rows.append(dict(key=k,role=role,prior=F.B.count(u),count=n,
                awards=t['score'],contacts=len(contacts),ticks=t['ticks'],reason=t['reason'],
                collider=t['events'][-1].get('collider'),gap=proof['gap'],final=d['final'],
                triggers=a.bounce.triggers))
    stats = {}
    for role in L.ROLES:
        sub = [r for r in rows if r['role']==role]
        stats[role] = dict(thirty=sum(r['count']>=30 for r in sub),
            cap=sum(r['reason'] is None for r in sub))
    def better(a,b):
        return a['thirty']>b['thirty'] and a['cap']>=b['cap']
    x,y = stats.values()
    winner = 'slide' if better(x,y) else 'assumed' if better(y,x) else None
    return dict(pins=L.W.pins(files),rows=rows,stats=stats,winner=winner)


if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    s = report()
    _write(ROOT/'summary.json',s)
    print(s['stats'],s['winner'])

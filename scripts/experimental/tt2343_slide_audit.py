"""Check public trigger timing, unchanged prefixes and independent flight awards."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2342_depth_slide as S
from .tt4_transfer_trial import _hash,_read,_write

A,W,D = S.A,S.W,S.D
ROOT = Path('artifacts/tt2343_slide_audit')


def count(t):
    ids = [e['index'] for e in t['events'] if e['kind']=='bounce']
    assert len(ids)==t['score']
    return next((i for i,j in enumerate(ids) if j!=i+1),len(ids))


def report():
    p = _read(S.PLAN)
    A.check(p)
    audit = _read(A.ROOT/'summary.json')
    A.check(audit)
    files = [Path(__file__),S.PLAN,A.ROOT/'summary.json']
    nominal,lenses = A.cameras()
    rows = []
    for seed,k in D.JOBS:
        path = S.ROOT/f'{k}-slide.json.gz'
        files.append(path)
        d,b = _read(path),_read(A.source(k,'cross'))
        assert d['protocol']==_hash(S.PLAN) and d['role']=='slide'
        assert d['before']==b['before'] and d['limits']==b['limits']
        t,u = d['trial'],b['trial']
        assert t['seed']==u['seed']==seed and t['physics']==u['physics']==p['physics'][k]
        actor = S.player(nominal,np.array(d['limits']),lenses['cross'],'motor')
        forecast = A.verify(d,actor)
        triggers = actor.bounce.triggers
        for j,delta,goal in triggers:
            assert forecast[j]==delta<-.030 and forecast[j-1]<-.030
            assert -.024<=goal<0.
        first = next((i for i,(a,c) in enumerate(zip(t['actions'],u['actions'])) if a!=c),None)
        if not triggers:
            assert first is None and t==u and d['rgb']==b['rgb']
        else:
            assert triggers[0][0]==first and d['history'][:first+1]==b['history'][:first+1]
        rows.append(dict(key=k,triggers=triggers,first=first,base=count(u),slide=count(t),
            base_cap=u['reason'] is None,cap=t['reason'] is None,reason=t['reason'],
            collider=t['events'][-1].get('collider'),ticks=t['ticks'],awards=t['score']))
    gains = [r['key'] for r in rows if r['slide']>=10>r['base']]
    losses = [r['key'] for r in rows if r['base']>=10>r['slide']]
    cap = sum(r['cap'] for r in rows)
    return dict(pins=W.pins(files),rows=rows,gains=gains,losses=losses,cap=cap,
        passed=bool(gains and not losses and cap>=sum(r['base_cap'] for r in rows)))


if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    s = report()
    _write(ROOT/'summary.json',s)
    for row in s['rows']:
        print(row)

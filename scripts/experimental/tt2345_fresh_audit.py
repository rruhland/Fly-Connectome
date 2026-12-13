"""Audit the fresh first-drop controls and revisit digests."""
from pathlib import Path
from statistics import mean
import sys
from unittest.mock import patch
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2344_fresh_slide as F
from .tt4_transfer_trial import _hash,_read,_write

A,E,W = F.A,F.E,F.W
ROOT = Path('artifacts/tt2345_fresh_audit')
RISES = ROOT/'rises.json'


def path(k,role):
    return F.ROOT/f'{k}-{role}.json.gz'


def run(slot):
    ROOT.mkdir(exist_ok=True)
    files = [Path(__file__),Path(F.__file__),F.PLAN,Path(A.__file__)]
    results = {}
    with (E.J.G.longer_neck(),patch.object(E.B.board,'drawing',E.H.B.drawing),
          E.B.env(int(slot)) as (venue,hw),E.B.board.builder(E.B.SPEC),
          patch.object(E.D,'PROFILES',F.PROFILES)):
        for seed,k in F.JOBS:
            w = E.D.make_world(k,view='wrist')
            results[k] = {}
            try:
                E.A.X.U.configure(w,venue)
                for role in F.ROLES:
                    f = path(k,role)
                    files.append(f)
                    t = _read(f)['trial']
                    assert t['seed']==seed
                    _,results[k][role] = A.replay(w,t)
            finally:
                w.close()
    _write(RISES,dict(pins=W.pins(files),results=results))


def report():
    p,rises = _read(F.PLAN),_read(RISES)
    A.check(p)
    A.check(rises)
    assert p['jobs']==[list(job) for job in F.JOBS] and p['roles']==F.ROLES
    nominal,_ = A.cameras()
    rows = []
    games = []
    for i,(seed,k) in enumerate(F.JOBS):
        slide = _read(path(k,'slide'))
        for role in F.ROLES:
            d = _read(path(k,role))
            b,c,z = d['before'],d['changed'],d['after']
            assert d['protocol']==_hash(F.PLAN) and d['role']==role
            assert b['table']==c['table']==F.initial(i)['table']
            assert z['bounce']==c['bounce'] and b['bounce']['trials']==0
            assert d['limits']==slide['limits']
            assert d['history'][0]==slide['history'][0]
            t,g = d['trial'],d['game']
            assert t['physics']==p['physics'][k] and t['seed']==seed
            if role=='slide':
                ref = _read(E.R.pair(i))
                assert g==ref['game'] and E.digest_json(g)==ref['control']
                assert g['table']==z['table']
                games.append(dict(key=k,returns=g['returns'],digest=ref['control']))
            else:
                assert g is None and c==z
            a = F.actor(nominal,np.array(d['limits']),role)
            A.verify(dict(d,game=None,after=c),a)
            triggers = getattr(a.bounce,'triggers',[])
            if role=='fixed':
                assert b==c and not a.bounce.updates
            u = slide['trial']
            first = next((j for j,(x,y) in enumerate(zip(u['actions'],t['actions'])) if x!=y),None)
            if first is None:
                assert u==t and d['rgb']==slide['rgb']
            else:
                assert d['history'][:first+1]==slide['history'][:first+1]
                if role=='fixed':
                    assert first>=next(e['step'] for e in t['events'] if e['kind']=='contact')
            grade = rises['results'][k][role]
            assert grade['count']==F.B.count(t) and grade['reason']==t['reason']
            rows.append(dict(key=k,role=role,**grade,awards=t['score'],initial=b['bounce'],
                final=c['bounce'],first_change=first,triggers=triggers,
                collider=t['events'][-1].get('collider'),gap=d['proof']['gap']))
    stats = {}
    for role in F.ROLES:
        sub = [r for r in rows if r['role']==role]
        stats[role] = dict(ten=[r['key'] for r in sub if r['count']>=10],
            cap=sum(r['reason'] is None for r in sub),
            mae=mean(abs(120-r['rise']) for r in sub))
    s = stats['slide']
    def beats(other):
        o = stats[other]
        return set(s['ten'])>set(o['ten']) and s['cap']>=o['cap']
    benefit = dict(slide=beats('plain'),adapt=beats('fixed'),
        response=all(beats(k) and s['mae']<stats[k]['mae'] for k in ('assumed','cold')))
    return dict(pins=W.pins([RISES,F.PLAN]),rows=rows,games=games,stats=stats,benefit=benefit,
                passed=len(games)==4 and len(s['ten'])>=3)


if __name__=='__main__':
    if len(sys.argv)>1:
        run(sys.argv[1])
    s = report()
    _write(ROOT/'summary.json',s)
    print(s['stats'],s['benefit'],s['passed'])

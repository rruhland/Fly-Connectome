"""Measure how much of the rapid loss budget is attributable to each contact class."""
from pathlib import Path
from collections import Counter
import sys
if __name__=='__main__':
    sys.setrecursionlimit(4000)
import numpy as np
from . import tt1781_depth_cue as Q, tt1544_bounce_pressure as G
from . import tt1375_rim_audit as J, tt1730_approach_history as V
from .tt4_transfer_trial import _read, _write, _hash

ROOT = Path('artifacts/tt1820_rapid_failures')


def describe(arm,p,k):
    w = p['windows'][k]
    h = p['placements']['delivered'][k]['near_contact']
    if h is None:
        return dict(contact='miss',kind='miss')
    s = next(e for e in p['events'] if e['time']>=h['time'] and e.get('collider')=='learner_racket')
    j = h['step']-w['t']-1
    u = h['time']*60-.125-(h['step']-1)
    assert -.0001<=u<1.
    q = np.array(w['ticks'][j]['q'])
    short = j+1==len(w['ticks'])
    r = 2*q-w['ticks'][j-1]['q'] if short else np.array(w['ticks'][j+1]['q'])
    center,n = J.frame(arm,q+u*(r-q))
    d = J.incoming(h,h['time']-1/480)-center[0]
    radial = float(np.linalg.norm(np.cross(d,n[0])))
    v = s['velocity']
    contact = 'rim' if radial>.076 else 'inside'
    vx,vy,vz = v
    x,y,z = s['ball']
    dt = (vz+np.sqrt(max(0,vz*vz+19.62*(z-.78))))/9.81
    if p['credit'][k]['legal']:
        kind = 'win'
    elif contact=='rim':
        kind = 'rim'
    elif vy<=0:
        kind = 'back'
    elif y+vy*dt<0 or any(e['kind']=='net' and e['time']>=s['time'] for e in p['events']):
        kind = 'short'
    elif abs(x+vx*dt)>.7625:
        kind = 'wide'
    else:
        kind = 'other'
    return dict(kind=kind,extrapolated=short,contact=contact,radial=radial,dt=j+u,exit=v,normal=n[0].tolist(),
                xz=[x,z],incoming=h['incoming'],terminal=p['events'][-1].get('reason') if kind!='win' else None)


def rows():
    arm = J.rotary.Arm()
    seen = set()
    for panel,i,f in _read(Q.PLAN)['sources']:
        for p in _read(Path(f))['points']:
            rr = list(Q.B.point_rows(p,i,str(panel)))[1:]
            line = list(G.M.offers(p))[1:]
            for r,b,l in zip(rr,G.offers(p),line,strict=True):
                if r['prefix'] in seen:
                    continue
                seen.add(r['prefix'])
                k = r['leg']
                x = V.flight(r['onset'])
                assert b['paid']==r['paid']
                yield dict(panel=panel,launch=r['launch'],leg=k,prefix=r['prefix'],
                    paired=b['multiple'] and b['previous_multiple'],multiple=b['multiple'],
                    switches=[key for key,val in G.SCALES.items() if b['change'][key]>=val],
                    cross=l.get('cross'),v=b['v'],flight=x.tolist(),wing=r['family'],
                    paid=r['paid'],**describe(arm,p,k))


def grade(rows):
    return dict(n=len(rows),won=sum(r['paid'] for r in rows),faults=dict(Counter(
        r['kind'] for r in rows if not r['paid'])))


def groups(rows):
    result = {}
    for r in rows:
        x,z,t,vx,vy,vz = r['flight']
        side = 'left' if x<-.2 else 'right' if x>.2 else 'middle'
        speed = 'fast' if vy<-4.25 else 'slower'
        for key in ['all',side,speed,side+' '+speed,r['contact'],r['wing']+' by TT1405',
                    'height '+('low' if z<1. else 'middle' if z<1.2 else 'high'),
                    'lateral '+('out' if vx*x>0 else 'in'),
                    'width '+str(min(4,int(abs(x)*10))),*r['switches']]:
            result.setdefault(key,[]).append(r)
        for k in ['paired','multiple','cross']:
            if r[k]:
                result.setdefault(k,[]).append(r)
    return {k:grade(v) for k,v in result.items()}


def run():
    assert all(_hash(Path(f))==h for f,h in _read(Q.PLAN)['pins'].items())
    files = [Path(m.__file__) for m in (Q,Q.B,G,G.M,J,V)]+[Path(__file__),Q.PLAN,J.rotary.MODEL]
    data = list(rows())
    assert [r['prefix'] for r in data]==[r['prefix'] for r in _read(Q.ROOT/'summary.json')['reports']['0']['rows']]
    s = groups(data)
    ROOT.mkdir(exist_ok=True)
    _write(ROOT/'summary.json',dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
           stats=s,rows=data))
    for k,v in s.items():
        print(k,v)


if __name__=='__main__':
    run()

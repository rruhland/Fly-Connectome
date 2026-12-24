"""CL813. Physical motion during the next 100 ms after a candidate Ready."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import process_time
from unittest.mock import patch
import numpy as np
from . import scene_ready as study, return_motion as prior

ROOT=Path('artifacts/cl813_return_ready')
MODES=('direct','coordinated','taper')
RULES=('near','quiet','deadline')
sim=study.sim


def declare(out,origin):
    # Encoder received at i precedes command i. A fixed delay is diagnostic.
    q=np.array([x['encoder'] for x in out])-origin
    u=np.array([x['issued'] for x in out])-origin
    def quiet(i):
        last=q[i-4:i+1]
        return (i>=5 and not u[i-5:i].any() and abs(last).max()<=prior.TICK
                and abs(np.diff(last,axis=0)).max()<=prior.TICK)
    return dict(near=next((i for i in range(4,31) if abs(q[i-4:i+1]).max()<.35),None),
                quiet=next((i for i in range(5,31) if quiet(i)),None),deadline=30)


def check(i,clock,face):
    if i is None:
        return None
    sel=(clock>=i/30-1e-10)&(clock<=(i+3)/30+1e-10)
    t,p=clock[sel],face[sel]
    assert abs(t[0]-i/30)<1e-9 and abs(t[-1]-t[0]-.1)<1e-9
    path=np.linalg.norm(np.diff(p,axis=0),axis=1)
    speed=float(max(path/np.diff(t)))
    peak=float(max(np.linalg.norm(p-p[0],axis=1))*1000)
    return dict(at=i,path=float(path.sum()*1000),mm=peak,speed=speed,flag=peak>1. or speed>.05)


def evaluate(r,mode,engine):
    worlds=[]
    class Observed(sim.play.desk.World):
        def __init__(self,*args):
            super().__init__(*args)
            worlds.append(self)
    with patch.object(sim.play.desk,'World',Observed):
        out=prior.replay(r,mode,engine)
    w,=worlds
    m=prior.measure(r,mode,out)
    start=w.times.index(2.)
    times=np.array(w.times[start:])-2.
    face=np.array([w.rig.face(w.sample(t)) for t in w.times[start:]])
    assert np.allclose(face[::22],np.array([t['face'] for t in out]),rtol=0,atol=1e-12)
    segments=np.linalg.norm(np.diff(face,axis=0),axis=1)
    movement=float(segments[22*m['last']:].sum()*1000)
    v=np.diff([t['measured'] for t in out],axis=0)*30.
    rms=float(np.sqrt(np.mean(np.sum(v**2,axis=1))))
    calls=declare(out,r['prefix']['origin'])
    return dict(m,swap=r['swap'],dense_after_mm=movement,rms_speed=rms,
                normalized=m['jerk']/rms if rms>1e-8 else None,
                calls={k:check(i,times,face) for k,i in calls.items()})


def summarize(rows):
    def rule(k):
        calls=[r['calls'][k] for r in rows if r['calls'][k] is not None]
        flags=sum(v['flag'] for v in calls)
        return dict(n=len(calls),flags=flags,accepted=len(calls)>=.9*len(rows) and not flags,
                    at=median(v['at'] for v in calls),max_mm=max(v['mm'] for v in calls),
                    max_speed=max(v['speed'] for v in calls),path=median(v['path'] for v in calls))
    return dict(prior.summary(rows),normalized=median(r['normalized'] for r in rows if r['normalized'] is not None),
                rms_speed=median(r['rms_speed'] for r in rows),dense_after_mm=median(r['dense_after_mm'] for r in rows),
                calls={k:rule(k) for k in RULES})


def grade(rows):
    groups={mode:[r for r in rows if r['mode']==mode] for mode in MODES}
    scores={k:summarize(g) for k,g in groups.items()}
    a,b,c=[scores[k] for k in MODES]
    passed=(b['local']['sustained']>=max(.9*b['n'],a['local']['sustained']) and b['peak']<=.9*a['peak']
            and b['jerk']<a['jerk'] and b['reversals']<=a['reversals'])
    independent=(passed and b['normalized']<a['normalized'])
    coordinated=(b['local']['sustained']>=c['local']['sustained'] and b['normalized']<c['normalized']
                 and b['dense_after_mm']<c['dense_after_mm'])
    def compare(key):
        def diff(field):
            pairs=[]
            for r,t in zip(groups['coordinated'],groups[key],strict=True):
                assert r['seed']==t['seed']
                if r[field] is not None and t[field] is not None:
                    pairs.append(r[field]-t[field])
            return dict(lower=sum(v<-1e-8 for v in pairs),higher=sum(v>1e-8 for v in pairs),n=len(pairs))
        return {f:diff(f) for f in ('normalized','peak','jerk','dense_after_mm','reversals')}
    return dict(scores=scores,passed=passed,independent=independent,coordinated=coordinated,
                effects={k:compare(k) for k in ('direct','taper')})


def report():
    import cv2
    cv2.setNumThreads(1)
    rows,counts,hashes=[],Counter(),{}
    baseline=json.loads((study.ROOT/'results.json').read_text())['hashes']
    with sim.play.engine('return_ready') as engine:
        for g in range(4):
            p=study.path('bank',g)
            hashes[str(p)]=sha256(p.read_bytes()).hexdigest()
            assert hashes[str(p)]==baseline[str(p)]
            for r,(key,_,_,_,camera,room) in zip(sim.play.read(p),study.study.cases(g),strict=True):
                assert r['seed']==key['seed']
                counts[prior.status(r)]+=1
                if prior.status(r)=='eligible':
                    with study.study.view(camera,room):
                        for mode in MODES:
                            rows.append(evaluate(r,mode,engine))
    return dict(grade(rows),rows=rows,hashes=hashes,counts=counts)


if __name__=='__main__':
    start=process_time()
    d=report()
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False,indent=2)+'\n')
    print(d['counts'],d['passed'],d['independent'],d['coordinated'],process_time()-start)

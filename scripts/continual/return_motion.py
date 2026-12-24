"""CL808. Mechanical continuation after a separate, assisted Ready event."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import process_time
from unittest.mock import patch
import numpy as np
from . import ready_replication as study, motion_quality as quality

ROOT=Path('artifacts/cl808_return_motion')
MODES=('hold','direct','absolute','coordinated')
ready=study.prior
sim=ready.sim
TICK=360/4096


def status(r):
    if r['offer'] is None:
        return 'held'
    if not r['end']:
        return 'open'
    if not any(t['started'] for t in r['trace']):
        return 'miss'
    if not r['trace'][-1]['stopped']:
        return 'permitted'
    return 'eligible'


def replay(r,mode,engine):
    assert status(r)=='eligible'
    origin=r['prefix']['origin']
    header=dict(sign=r['sign'],swap=r['swap'],mode=mode,origin=origin)
    for t in r['prefix']['prep']:
        u=engine(header,dict(receipt=t['issued']))
        assert all(v==u[k] for k,v in t.items())
        header=None
    with ready.prepared(r['angle'],r['level'],r['prefix']):
        rig=sim.motor.prior.rig_for(r['mode'],r['flex'])[0]
        w=sim.play.desk.World(rig,r['seed'],'drop')
        w.flex.omega*=1.27 if r['swap'] else 1.
        for t in r['trace']:
            u=engine(None,dict(receipt=t['issued']))
            assert all(u[k]==t[k] for k in ('measured','issued','onset','events'))
            w.advance(t['i'],u['steps'])
        assert w.end==r['end'] and w.hits==r['contacts'] and t['i']==59
        out=[]
        for i in range(46):
            state=engine(None,dict(ready=i==0))
            steps=state.pop('steps')
            frame=w.sample(w.times[-1])
            out.append(dict(state,face=rig.face(frame).tolist()))
            if i<45:
                w.advance(60+i,steps)
    return out


def stability(q,enc,goal):
    measured=np.max(np.abs(q-goal),axis=1)
    observed=np.max(np.abs(enc-goal),axis=1)
    first=next((i for i in range(4,len(q)) if max(observed[i-4:i+1])<.35),None)
    stable=next((i for i in range(4,len(q)) if max(measured[i-4:])<.35),None)
    return dict(first=first,stable=stable,at30=bool(max(measured[26:31])<.35),
                sustained=stable is not None and stable<=30,
                false_ready=first is not None and (stable is None or first<stable),
                final=float(measured[-1]))


def measure(r,mode,out):
    def get(k):
        return np.array([t[k] for t in out])
    origin=np.array(r['prefix']['origin'])
    q,enc,u=get('measured'),get('encoder'),get('issued')
    assert len(q)==46 and abs(q-enc).max()<=.5*TICK+1e-10
    du=np.diff(u,axis=0,prepend=[r['trace'][-1]['issued']])
    assert abs(du).max()<=2*TICK and abs(u).max()<=3 and not du[-1].any()
    changes=np.flatnonzero(np.any(du,axis=1))
    assert mode!='hold' or not len(changes)
    if mode!='hold':
        assert (u[-1]==(0. if mode=='absolute' else origin)).all()
    last=int(changes[-1]) if len(changes) else 0
    v=np.diff(q,axis=0)
    path=np.linalg.norm(v,axis=1)
    face=np.linalg.norm(np.diff(get('face'),axis=0),axis=1)*1000
    return dict(seed=r['seed'],role=r['role'],mode=mode,sign=r['sign'],flex=r['flex'],
                local=stability(q,enc,origin),absolute=stability(q,enc,np.zeros(5)),
                path=float(path.sum()),peak=float(path.max()*30),last=last,
                after=float(path[last:].sum()),face_after_mm=float(face[last:].sum()),
                after100=float(path[last+3:].sum()),writes=len(changes),
                jerk=float(30**3*np.sqrt(np.mean(np.sum(np.diff(q,n=3,axis=0)**2,axis=1)))),
                reversals=sum(quality.reversals(30*x) for x in v.T),
                events=out[-1]['events']-r['trace'][-1]['events'])


def summary(rows):
    def target(k):
        values=[r[k]['stable'] for r in rows if r[k]['stable'] is not None]
        return dict(stable=median(values) if values else None,
                    final=median(r[k]['final'] for r in rows),
                    **{f:sum(r[k][f] for r in rows) for f in ('at30','sustained','false_ready')})
    return dict(n=len(rows),local=target('local'),absolute=target('absolute'),
                reversals=sum(r['reversals'] for r in rows),events=sum(r['events'] for r in rows),
                **{k:median(r[k] for r in rows) for k in
                   ('path','peak','last','after','face_after_mm','after100','writes','jerk')})


def grade(rows):
    groups={role:{m:summary([r for r in rows if r['mode']==m and r['role']==role])
                  for m in MODES} for role in ('online','reset')}
    a,b=groups['online']['direct'],groups['online']['coordinated']
    passed=lambda s:s['local']['sustained']>=.9*s['n']
    prefer=(passed(b) and b['local']['sustained']>=a['local']['sustained'] and
            b['peak']<=.9*a['peak'] and b['jerk']<a['jerk'] and b['reversals']<=a['reversals'])
    return dict(groups=groups,direct=passed(a),coordinated=prefer)


def report():
    import cv2
    cv2.setNumThreads(1)
    old=json.loads((study.ROOT/'results.json').read_text())
    rows,hashes,counts=[],{},dict(online=Counter(),reset=Counter())
    with study.panel(),sim.play.engine('return_motion') as engine:
        for g in range(4):
            with ready.study.optics(g):
                for role in counts:
                    path=ready.path(role,g)
                    hashes[str(path)]=sha256(path.read_bytes()).hexdigest()
                    assert hashes[str(path)]==old['hashes'][str(path)]
                    for r in sim.play.read(path):
                        counts[role][status(r)]+=1
                        if status(r)=='eligible':
                            for mode in MODES:
                                rows.append(measure(r,mode,replay(r,mode,engine)))
    return dict(grade(rows),hashes=hashes,counts=counts,rows=rows)


if __name__=='__main__':
    t=process_time()
    d=report()
    (ROOT/'results.json').write_text(json.dumps(d,allow_nan=False,indent=2)+'\n')
    print(d['counts'],d['groups']['online'],d['direct'],d['coordinated'],process_time()-t)

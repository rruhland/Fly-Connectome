"""Diagnose short wide partner misses under the original physical constraints."""
from pathlib import Path
from unittest.mock import patch
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt1810_net_cord as N, tt2054_live_policy as F
from .tt4_transfer_trial import _hash,_read,_write

ROOT = Path('artifacts/tt2056_wide_reply')
SRC = F.ROOT/'online/fixed-02.json.gz'
P,S = N.plant,N.S


def solve(p,note):
    a = p.arena
    now = float(a.data.time)
    q = a.data.qpos[p.qpos:p.qpos+7]
    v = a.data.qvel[p.qvel:p.qvel+6]
    path = N.forecast(p)
    options = path[(path[:,3]>.85)&(path[:,2]>.15)&(path[:,2]<1.7)]
    if not len(options):
        return
    target = np.array(p.requests[-1]['target'])
    windows = options[np.linspace(0,len(options)-1,16).round().astype(int)]
    rows = np.repeat(windows,len(S.defense.Q),axis=0)
    x,y,z,yaw,pitch,_,_ = np.tile(S.defense.Q,(len(windows),1)).T
    direction = np.sign(target[0]-rows[:,1])
    yaw,pitch = direction*(.12+.8*yaw),-.18+.77*pitch
    normal = np.c_[np.sin(yaw)*np.cos(pitch),-np.cos(yaw)*np.cos(pitch),np.sin(pitch)]
    drive = np.c_[direction*(.1+2.0*x),-.35-2.3*y,-.9+2.3*z]
    pos,vel,spin,c,quat = p.impact.solve(rows,normal,drive)
    ids = np.flatnonzero((c[:,1]+.083*drive[:,1]>=.10)&(c[:,2]>=.845)&
                         (np.linalg.norm(drive,axis=1)<P.LINEAR_SPEED)&(vel[:,1]<-1.9))
    note.update(target=target.tolist(),sampled=len(rows),possible=len(ids),verified=0,qualified=0,bounces=0)
    if not len(ids):
        return
    guide = target.copy()
    guide[0] = np.clip(guide[0],-.16,.16)
    guide[1:] = [-1.45,1.10,3.6]
    rank = N.spin.B.search.rank(pos[ids],vel[ids],spin[ids],guide)
    best = None
    for i in ids[np.argsort(rank,kind='stable')[:1200]]:
        args = now,rows[i,0],q[:3],v[:3],c[i],drive[i],quat[i],target
        stroke = P._trajectory(*args)
        if stroke is None and rows[i,2]<1.10:
            stroke = P._short_trajectory(*args)
        if stroke is None or not P._clears_table(stroke,a.table_half_length,a.table_half_width):
            continue
        if note['verified']>=96:
            break
        note['verified'] += 1
        start = np.searchsorted(path[:,0],stroke.eta-.035)
        raw = p.impact.verify_approach(path[start],stroke)
        if raw is None:
            continue
        hit = S.bounce(p.flight,raw,half_width=a.table_half_width,half_length=a.table_half_length)
        if hit is None:
            continue
        note['bounces'] += 1
        proof = S.certificate(p,p.flight._window(*raw,-1,False,.98,min_y=-1.86))
        if proof is None:
            continue
        note['qualified'] += 1
        cost = abs(proof['state'][1]-target[0])
        if best is None or cost<best[0]:
            best = cost,stroke,dict(hit=hit.tolist(),proof=proof,eta=stroke.eta,drive=stroke.velocity.tolist(),
                                     center=stroke.center.tolist(),departure=[r.tolist() for r in raw])
    if best:
        _,p.stroke,record = best
        note.update(record)
        p.target = target
        p.reports.append(dict(stage='wide',time_s=now,**record))
        P._drive(a.data.xfrc_applied[p.body],q,v,now,p.impact.dt,p.stroke,p.home,p.home_quat)


def run():
    C = N.R.H.G.S.C
    ready = _read(C.NEAR.source.PLAN)['ready']
    result = []
    with (C.speed.fast_court(),N.W.W.court(ready) as (a,_),N.R.H.T.course(a),
          N.spin.enabled(a),C.NEAR.local.partner.enabled([]),patch.object(N,'solve',solve)):
        a.max_steps = 1000000
        for pt in _read(SRC)['points'][:2]:
            assert pt['reason']=='opponent_miss'
            original = N.W.replay(a,pt,pt['opening_count'])
            result.append(dict(baseline=original,**N.probe(a,pt)))
    files = [Path(m.__file__) for m in (N,N.W,N.spin,P,S,S.defense)]+[Path(__file__),SRC]
    ROOT.mkdir(exist_ok=True)
    _write(ROOT/'summary.json',dict(pins=F.W.T.G.B.A.pins(files),rows=result))


if __name__=='__main__':
    run()

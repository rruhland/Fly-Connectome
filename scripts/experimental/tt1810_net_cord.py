"""Probe TT1366 reactivity to a ball that crawls across the net cord."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(4000)
from time import process_time
from unittest.mock import patch

import mujoco
import numpy as np

from . import tt1397_block_witness as R, tt1365_reactive_spin as spin
from .tt4_transfer_trial import _read, _write, _hash

W, S, plant = R.W, spin.S, spin.plant
ROOT = Path('artifacts/tt1810_net_cord')
SOURCE = Path('artifacts/tt1745_live_impulses/prior/prior-03.json.gz')


def forecast(p):
    """Allow slow motion across the net in the isolated native approach."""
    a, f = p.arena, p.flight
    d, m = f.data, f.model
    mujoco.mj_resetData(m, d)
    d.qpos[:3], d.qvel[:3], d.qvel[3:] = a.ball, a.velocity, a.spin
    mujoco.mj_forward(m, d)
    touched = bounced = False
    rows = []
    for _ in range(round(1.8/f.dt)):
        w = plant._world_spin(d.qvel[3:], d.qpos[3:])
        plant._air(d.xfrc_applied[1], d.qvel[:3], w)
        mujoco.mj_step(m, d)
        contact = any(c.efc_address >= 0 and abs(c.frame[2]) > .55 and
                      any(i in f.surface for i in c.geom) for c in d.contact)
        if contact and not touched:
            if bounced or d.qpos[1] <= 0:
                break
            bounced = True
        touched = contact
        if d.qpos[2] < .72 or d.qvel[1] <= 0:
            break
        if bounced and not contact and d.qpos[2] > .788:
            rows.append(np.r_[d.time,d.qpos[:3],d.qvel[:3],plant._world_spin(d.qvel[3:], d.qpos[3:])])
    return np.array(rows).reshape(-1,10)


def solve(p, note):
    a = p.arena
    now = float(a.data.time)
    q = a.data.qpos[p.qpos:p.qpos+7]
    v = a.data.qvel[p.qvel:p.qvel+6]
    path = forecast(p)
    options = path[(path[:,3]>.85)&(path[:,2]>.10)&(path[:,2]<.40)]
    note.update(knots=len(path),eligible=len(options))
    if not len(options):
        return
    note.update(first=options[0].tolist(),last=options[-1].tolist())
    target = np.array(p.requests[-1]['target'])
    windows = options[np.linspace(0,len(options)-1,14).round().astype(int)]
    rows = np.repeat(windows,512,axis=0)
    x,y,z,yaw,pitch,_,_ = np.tile(S.defense.Q,(len(windows),1)).T
    direction = np.sign(target[0]-rows[:,1])
    yaw, pitch = direction*(.70-.46*yaw), .17+.45*pitch
    normal = np.c_[np.sin(yaw)*np.cos(pitch),-np.cos(yaw)*np.cos(pitch),np.sin(pitch)]
    drive = np.c_[direction*(.4+1.85*x),-np.minimum(1.85,(rows[:,2]+.029*np.cos(pitch)*np.cos(yaw)-.10)/.083)*(.8+.20*y),-.18+.32*z]
    pos,vel,w,c,quat = p.impact.solve(rows,normal,drive)
    ids = np.flatnonzero((c[:,1]+.083*drive[:,1]>=.10)&(c[:,2]>=.845)&
                         (c[:,2]+.083*drive[:,2]>=.845)&(np.linalg.norm(drive,axis=1)<plant.LINEAR_SPEED)&
                         (vel[:,1]<-1.9))
    note.update(sampled=len(rows),possible=len(ids),verified=0,bounces=0,qualified=0)
    if not len(ids):
        return
    # Screen in the interior, then select by the actual, unmodified target.
    guide = target.copy()
    guide[0] = np.clip(guide[0],-.15,.15)
    score = spin.B.search.rank(pos[ids],vel[ids],w[ids],guide)
    best = None
    for i in ids[np.argsort(score,kind='stable')[:1200]]:
        s = plant._trajectory(now,rows[i,0],q[:3],v[:3],c[i],drive[i],quat[i],target)
        if s is None or not plant._clears_table(s,a.table_half_length,a.table_half_width):
            continue
        if note['verified']>=80:
            break
        note['verified']+=1
        start = np.searchsorted(path[:,0],s.eta-.035)
        raw = p.impact.verify_approach(path[start],s)
        if raw is None:
            continue
        hit = S.bounce(p.flight,raw,half_width=a.table_half_width,half_length=a.table_half_length)
        if hit is None:
            continue
        note['bounces']+=1
        flight = p.flight._window(*raw,-1,False,.98,min_y=-1.86)
        proof = S.certificate(p,flight)
        if proof is None:
            continue
        note['qualified']+=1
        cost = abs(proof['state'][1]-target[0])
        if best is None or cost<best[0]:
            best = cost,s,dict(strike_xyz=rows[i,1:4].tolist(),hit=hit.tolist(),proof=proof,eta=s.eta,drive=s.velocity.tolist(),center=s.center.tolist())
    if best:
        _,p.stroke,record = best
        note.update(record)
        p.target = target
        p.reports.append(dict(stage="net_cord",time_s=now,**record))
        plant._drive(a.data.xfrc_applied[p.body],q,v,now,p.impact.dt,p.stroke,p.home,p.home_quat)


def probe(a,pt):
    a.launch(pt['shot'],card=pt['card'])
    p=a.partner
    p.reset(seed=pt['card']['seed'])
    original=p.advance
    attempts = []
    def advance():
        original()
        if (len(p.requests)>1 and p.stroke is None and p.plan_stage==1 and
            p.requests[-1]['selected_index'] is None and a._last_hitter==1 and
            p.reception==a.contacts and (not attempts or attempts[-1]['leg']!=p.reception)):
            t=process_time()
            note=dict(leg=p.reception,time=a.data.time,ball=a.ball.tolist(),velocity=a.velocity.tolist())
            solve(p,note)
            note.update(cpu=process_time()-t)
            attempts.append(note)
            print(note,flush=True)
    with patch.object(p,'advance',advance):
        for i,u in enumerate(list(pt['actions'])+[[0.]*6]*60):
            _,_,end,cap,_ = a.exchange(np.array(u),W.W.motor.MP.FAR_COMMAND)
            assert not cap
            if end or len([e for e in a.events if e['kind']=='legal_return' and e['side']==-1])>len(pt['placements']['delivered']):
                break
    j = next(i for i,e in enumerate(pt['events']) if e['kind']=='point')-1
    assert W.digest_json(a.events[:j])==W.digest_json(pt['events'][:j])
    actual = None
    if a.events[-1]['kind']=='legal_return':
        sep = next(e for e in reversed(a.events) if e.get('collider')=='rival_racket')
        raw = [np.array(sep[k]) for k in ('ball','velocity','spin')]
        actual = S.certificate(p,p.flight._window(*raw,-1,False,.98,min_y=-1.86))
    print('actual',actual,'last',a.events[-1],flush=True)
    return dict(launch=pt['card']['id'],attempts=attempts,matched_events=j,
                steps=i+1,zero_extension=max(0,i+1-len(pt['actions'])),events=a.events[j:],
                actual_certificate=actual)


def run():
    C = R.H.G.S.C
    ready = _read(C.NEAR.source.PLAN)['ready']
    results=[]
    with (C.speed.fast_court(),W.W.court(ready) as (a,_),R.H.T.course(a),
          spin.enabled(a),C.NEAR.local.partner.enabled([])):
        a.max_steps = 1000000
        for f in (SOURCE, Path('artifacts/tt1543_late_response/fixed-07.json.gz')):
            pt=next(pt for pt in _read(f)['points'] if pt['reason']=='opponent_miss')
            baseline=W.replay(a,pt,pt['opening_count'])
            results.append(dict(source=str(f),sha256=_hash(f),baseline=baseline,**probe(a,pt)))
    ROOT.mkdir(exist_ok=True)
    _write(ROOT/'summary.json',dict(script=_hash(Path(__file__)),rows=results))


if __name__=='__main__':
    run()

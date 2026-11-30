"""Physically adjudicate the sealed early TT228 tapes with the actual far striker."""

import argparse
from pathlib import Path
from time import process_time
from unittest.mock import patch

import mujoco
import numpy as np

from . import tt228_stock_depth_teacher as t
from .tt186_boundary import Drive
from .tt4_transfer_trial import _hash, _read, _write
from .tt37_opponent_audit import CourtClearance

P,O=(t.ROOT/k for k in ('early-protocol.json','early-native.json.gz'))


def seal():
    d=_read(t.OUT); prev=_read(t.PLAN); picks=[]
    if not d['complete'] or d['protocol']!=_hash(t.PLAN) or not all(r['result']['passed'] for r in d['rows'][:2]):
        raise ValueError('Need completed original sealed trial before correcting early evaluator')
    for r in d['rows'][2:]:
        options=[m for m in r['result']['nominal_attempts'] if m['fork']==r['case']['forks'][1] and m['offset']==0]
        present=[]
        for face in (1,-1):
            a=[m for m in options if t.signs(m['root']['face'])==face]
            if not a:continue
            k=min(a,key=lambda z:z['fit']['refined']['weighted_terminal_error'])
            present.append(k)
        picks.append(dict(case=r['case'],retained=present))
    d=dict(files={str(f):_hash(f) for f in (t.PLAN,t.OUT,t.SOURCE,Path(__file__).resolve().relative_to(Path.cwd()))},
           selected=picks,ready=prev['ready'],max_native_each_face=3,
           cause='tt29_rally_rollout.cpp holds the other arm near home. It correctly evaluates a currently incoming ball, but a pre-far-hit start sees the opposite direction of the original initial feeding ball without producing the future far strike. Initial label no-contact cannot exclude an early candidate. Original actually replayed later candidates remain factual. The measured early loaded body trajectories themselves were legitimate but lacked a usable headless ball rank.',
           rule='No new geometry, learning, targets or rate tuning. For every assigned case keep the lowest already archived loaded-body residual separately by actual signed face among the already computed early tapes, independent of the invalid ball label. Reproduce the same original fitted physical commands plus their fixed original ±1 clock variants. Directly issue all of these with the actual far player and original draw, at most six per case. Track true blade pose and actual ball phase across the registered terminal window for offline diagnosis. Repeat any clean native success from a fresh original full launch and exact issued sequence before use as practice lesson. Never count as a full new game.')
    if P.exists() and _read(P)!=d:raise ValueError('Changed sealed early adjudication')
    _write(P,d)


def monitor(a,test,entry,action):
    end=entry['time']; at=[]; seen=[]
    original=a._contacts; native=a._racket_ids[1]
    def note(v):
        now=float(a.data.time)
        if abs(now-end)<=.023 or abs(now-end+0.030)<=.002:
            pos=a.data.geom_xpos[native].copy(); n=a.data.geom_xmat[native].reshape(3,3)[:,2].copy()
            vv=np.empty(6);mujoco.mj_objectVelocity(a.model,a.data,mujoco.mjtObj.mjOBJ_GEOM,native,vv,0)
            p=a.ball.copy();ix=np.r_[pos,n,vv]; rel=np.array(entry['native_ball']); inc=np.array(entry['native_incoming'])
            _,target=t.endpoint(ix,rel,inc,np.array(entry['normal']),np.array(entry['outgoing']),t.signs(entry['face']))
            normal=t.signs(entry['face'])*n
            g=float((p-pos)@normal); radial=float(np.linalg.norm(p-pos-g*normal))
            at.append(dict(time=now,center=pos.tolist(),normal=normal.tolist(),ball=p.tolist(),actual_v=a.velocity.tolist(),
                           actual_net_side_bounce=bool(a._received_bounce),actual_radial_m=radial,actual_gap_m=g,
                           target_geometry=target))
        for c in a.data.contact:
            if c.efc_address>=0 and set(c.geom)=={native,a._geom_ids['ball']} and len(seen)<6:
                seen.append(dict(time=now,xyz=c.pos.tolist(), normal=c.frame[:3].tolist()))
        return original(v)
    with patch.object(a,'_contacts',note):
        outcome=action()
    return dict(root=entry,phase=test,dense_geometry=at,actual_ball_blade_constraints=seen,actual=outcome)


def run():
    t.timing.station.nice_required(); p=_read(P)
    if any(_hash(Path(f))!=h for f,h in p['files'].items()):raise ValueError('Altered early physical docket')
    source=_read(t.SOURCE); results=[]; begin=process_time()
    with t.timing.station.enabled(cameras=False),t.MP.centered(p['ready']):
        a=t.MP.arena(width=64,height=48); cd=t.MP.arena(width=64,height=48,detail='cad')
        guard=CourtClearance(cd.model,articulated=True)
        try:
            for c0 in p['selected']:
                k=c0['case']['index'];r=source['rows'][k]; c=source['cards'][k]; saved=[]
                for picked in c0['retained']:
                    fork=picked['fork'];e=picked['root'];s=t.prefix(a,r,c,fork);d=Drive(a);axes=a._arm_ids[1][2]
                    ref=a.data.ctrl[axes].copy();stride=a._joint_increments[axes]*a.control_dt/a.model.opt.timestep
                    u,fit=t.tempo(a,d,fork,e,ref[:5],stride[:5],a._joint_low[axes][:5],a._joint_high[axes][:5])
                    if abs(fit['refined']['weighted_terminal_error']-picked['fit']['refined']['weighted_terminal_error'])>2.e-8:
                        raise ValueError('Candidate no longer reproduces the sealed original body-only fit')
                    for offset in (0,-1,1):
                        direct=t.extend(u,np.array(r['actions'][fork:]));direct[:,:5]=np.roll(direct[:,:5],offset,axis=0)
                        if offset==1:direct[0,:5]=0.
                        if offset==-1:direct[-1,:5]=0.
                        branch=monitor(a,offset,e,lambda:t.replay(a,s,c,r,direct,guard))
                        x=branch['actual'];branch['fit']=fit;branch['fork']=fork
                        if x['qualified']:
                            full=np.vstack((np.asarray(r['actions'][:fork]),np.asarray(x['controls'])))
                            fresh=t.prefix(a,r,c,0); rep=t.replay(a,fresh,c,r,full,guard)
                            if not rep['qualified'] or x['event_sha256']!=rep['event_sha256']:
                                raise ValueError('Learned early candidate did not repeat from an original full launch')
                            branch['independent_launch_repeat']=dict(full_controls=rep['controls'],event_sha256=rep['event_sha256'],clearance=rep['clearance'])
                        saved.append(branch)
                        print('TT228 early actual',c['id'],e['face'],offset,x['landed'],x['qualified'],
                              x.get('near_shot_netted'),None if x['actual'] is None else x['actual']['radius'],flush=True)
                results.append(dict(case=c0['case'],nominated=saved));_write(O,dict(protocol=_hash(P),rows=results,complete=False))
        finally:a.close();cd.close()
    _write(O,dict(protocol=_hash(P),rows=results,complete=True,cpu_s=process_time()-begin))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('stage',choices=('seal','run'))
    globals()[ap.parse_args().stage]()

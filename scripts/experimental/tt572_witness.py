"""Independent signed physical proofs of centered repairs, spoilage and old play."""
from pathlib import Path
from time import process_time,perf_counter
from unittest.mock import patch
import os

import mujoco

from . import tt572_native as N,tt462_streak_witness as W
from .tt37_opponent_audit import guarded,verify_clearance
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _read,_write,_hash


def main():
    p=N.check();S=N.S;os.sched_setaffinity(0,{p['core']});os.nice(max(0,p['niceness']-os.getpriority(os.PRIO_PROCESS,0)))
    ready=_read(S.C.NEAR.source.PLAN)['ready'];proofs=[];cpu,wall=process_time(),perf_counter()
    with (S.C.speed.fast_court(),W.court(ready) as (a,cad),S.C.NEAR.local.partner.enabled([]),
          patch.object(S.M.C.core,'draw',S.C.plan.DRAW)):
        for c in p['held']:
            if c['id'] not in (6092,10623,3424):continue
            path=N.ROOT/f"held-{c['trial_index']:02}-centered.json.gz";row=_read(path)
            a.launch(row['shot'],card=row['card']);a.partner.reset(seed=row['card']['seed']);guarded(a,cad)
            start=process_time()
            for t,u in enumerate(row['actions']):
                _,_,done,cap,_=a.exchange(u,S.MP.FAR_COMMAND)
                if (done or cap) and t+1<len(row['actions']):raise ValueError('Earlier signed native terminal')
            events=a.events;places=a.point_placements();verify_clearance(a)
            if any(digest_json(v)!=digest_json(row[k]) for k,v in [('events',events),('placements',places)]):
                raise ValueError('Signed held events/placements differ')
            score=N.T.R.pair_result(dict(events=events,placements=places),c['leg'])
            if score!=row['target']:raise ValueError('Signed earned target/following differs')
            end=mujoco.MjData(cad.model);end.qpos[:]=a.data.qpos
            final=min(cad.distances(end,horizon=.025),default=None,key=lambda q:q[2]);clear=a.clearance_result()
            if clear['penetration_samples'] or final and final[2]<-cad.tolerance:raise ValueError('Signed physical clearance failed')
            proofs.append(dict(id=c['id'],kind='matched_current_and_following',source=str(path),source_sha256=_hash(path),
                controls=len(row['actions']),target=score,exact_events_placements=True,point_complete=done,
                CAD=clear,terminal_clearance_m=None if final is None else final[2],cpu_s=process_time()-start))
            print('TT572 signed held',c['id'],score,flush=True)
        for c in p['old']:
            path=N.ROOT/f"old-{c['index']:02}-centered.json.gz";row=_read(path);count=0;points=[]
            for z in row['points']:
                q=W.replay_point(a,cad,z,'success_centered');count=W.validate_record(q,z,count)['closing']
                if not q['clearance']['clear']:raise ValueError('Old replay clearance failed')
                points.append(q)
            if count!=row['returns']:raise ValueError('Whole-streak native count differs')
            proofs.append(dict(id=c['id'],kind='actual_whole_streak',source=str(path),source_sha256=_hash(path),
                controls=sum(z['controls'] for z in points),paid=count,points=points,exact_events_placements=True))
            print('TT572 signed old',c['id'],count,flush=True)
    _write(N.ROOT/'signed-witness.json',dict(native_protocol_sha256=_hash(N.PLAN),model_sha256=_hash(N.C.MODEL),
        source_sha256=_hash(Path(__file__)),proofs=proofs,cpu_s=process_time()-cpu,wall_s=perf_counter()-wall,
        camera_used=False,near_actor_used=False,forced_contacts=False))


if __name__=='__main__':main()

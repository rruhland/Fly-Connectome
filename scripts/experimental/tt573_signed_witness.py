"""Independent raw-signed replay of new held capacity and the learned paid loss."""
from pathlib import Path
from time import process_time,perf_counter
from unittest.mock import patch
import os

import mujoco

from . import tt573_effect_choice as T,tt462_streak_witness as W
from .tt37_opponent_audit import guarded,verify_clearance
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _read,_write,_hash


def main():
    p=T.check();S=T.A.S;os.sched_setaffinity(0,{1})
    ready=_read(S.C.NEAR.source.PLAN)['ready'];proof=[];cpu,wall=process_time(),perf_counter()
    with (S.C.speed.fast_court(),W.court(ready)as(a,cad),S.C.NEAR.local.partner.enabled([]),
          patch.object(S.M.C.core,'draw',T.A.DRAW)):
        for ident,k in ((15222,8),(8156,10),(9913,11)):
            c=next(d['case']for d in p['held']if d['case']['id']==ident)
            path=T.dest(c,k);z=_read(path);source=T.A.grade_record(c['origin'],c['point'])
            actions=source['actions'][:z['cut']['t']]+z['actual_suffix']
            if digest_json(source['actions'][:z['cut']['t']])!=z['cut']['prefix']:raise ValueError('Prefix provenance differs')
            a.launch(source['shot'],card=source['card']);a.partner.reset(seed=source['card']['seed']);guarded(a,cad)
            start=process_time()
            for tick,u in enumerate(actions):
                _,_,done,cap,_=a.exchange(u,S.MP.FAR_COMMAND)
                if(done or cap)and tick+1<len(actions):raise ValueError('Raw replay terminates earlier')
            events=a.events;places=a.point_placements();verify_clearance(a)
            if digest_json(events)!=digest_json(z['events'])or digest_json(places)!=digest_json(z['placements']):
                raise ValueError('Raw signed events or placements differ')
            score=T.A.receipts.pair_result(dict(events=events,placements=places),c['leg'])
            if score!=z['target']:raise ValueError('Actual target/following payoff differs')
            end=mujoco.MjData(cad.model);end.qpos[:]=a.data.qpos
            final=min(cad.distances(end,horizon=.025),default=None,key=lambda q:q[2]);clear=a.clearance_result()
            if clear['penetration_samples']or final and final[2]<-cad.tolerance:raise ValueError('Physical clearance fails')
            proof.append(dict(id=ident,option=k,source=str(path),source_sha256=_hash(path),controls=len(actions),
                exact_events_placements=True,target=score,point_complete=bool(done),CAD=clear,
                terminal_clearance_m=None if final is None else final[2],cpu_s=process_time()-start))
            print('TT573 independent signed',ident,T.T.NAMES[k],score,flush=True)
    _write(T.ROOT/'signed-witness.json',dict(protocol=_hash(T.PLAN),source_sha256=_hash(Path(__file__)),proofs=proof,
        cpu_s=process_time()-cpu,wall_s=perf_counter()-wall,camera_used=False,near_actor_used=False,forced_contacts=False))


if __name__=='__main__':main()

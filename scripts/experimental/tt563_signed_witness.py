"""Independently reissue TT563 gained and lost movements without eyes or a pupil."""
from argparse import ArgumentParser
from pathlib import Path
from time import process_time,perf_counter
from unittest.mock import patch
import os
import numpy as np
import mujoco

from . import tt563_matched_course as C,tt462_streak_witness as W
from .tt37_opponent_audit import guarded,verify_clearance
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _read,_write,_hash


def run():
    p=C.check();os.sched_setaffinity(0,{p['core']});os.nice(max(0,p['niceness']-os.getpriority(os.PRIO_PROCESS,0)))
    jobs=[]
    for ident,roles,reason in [(6449,('base','old','dual'),'oldfit held current rescue versus same dense input'),
                               (5536,('base','dual'),'dualfit paid following response lost')]:
        case=next(c for c in p['cases'] if c['id']==ident);original=C.original(case)
        for role in roles:
            path=C.ROOT/f"held-{case['index']:02}-{role}.json.gz"
            row=_read(path);jobs.append((path,dict(row,card=original['card'],shot=original['shot']),case['leg'],reason))
    for role in ('base','dual'):
        path=C.ROOT/f'retain-10932-{role}.json.gz';jobs.append((path,_read(path),0,'ordinary30Hz whole-point regression'))
    S=C.S;ready=_read(S.C.NEAR.source.PLAN)['ready'];results=[];cpu,wall=process_time(),perf_counter()
    with (S.C.speed.fast_court(),W.court(ready) as (a,cad),S.C.NEAR.local.partner.enabled([]),
          patch.object(S.M.C.core,'draw',S.C.plan.DRAW)):
        for path,row,leg,reason in jobs:
            start=process_time();a.launch(row['shot'],card=row['card']);a.partner.reset(seed=row['card']['seed']);guarded(a,cad)
            for t,u in enumerate(row['actions']):
                _,_,done,cap,_=a.exchange(u,S.MP.FAR_COMMAND)
                if (done or cap) and t+1<len(row['actions']):raise ValueError('Signed replay reached an earlier terminal')
            events=a.events;placements=a.point_placements();verify_clearance(a)
            if any(digest_json(v)!=digest_json(row[k]) for k,v in [('events',events),('placements',placements)]):
                raise ValueError('Independent native movement changed earned ball events')
            target=C.R.R.pair_result(dict(events=events,placements=placements),leg)
            if 'graded' in row and target!=row['graded']:raise ValueError('Independent scored target differs')
            end=mujoco.MjData(cad.model);end.qpos[:]=a.data.qpos
            nearest=min(cad.distances(end,horizon=.025),default=None,key=lambda x:x[2])
            clear=a.clearance_result()
            if clear['penetration_samples'] or nearest and nearest[2]<-cad.tolerance:raise ValueError('Native clearance failed')
            results.append(dict(id=row['card']['id'],role=row['role'],reason=reason,source=str(path),source_sha256=_hash(path),
                commands=len(row['actions']),target=target,point_complete=done,deliberate_resolved_trial_prefix=not done,
                exact_events_and_placements=True,CAD=clear,terminal_clearance_m=None if nearest is None else nearest[2],
                paid=sum(z['legal'] for z in C.R.rally_outcomes(events)),cpu_s=process_time()-start))
            print('TT563 signed witness',results[-1]['id'],row['role'],target,clear['samples'],flush=True)
    _write(C.ROOT/'signed-witness.json',dict(protocol_sha256=_hash(C.PLAN),model_sha256=_hash(C.MODEL),
        source_sha256=_hash(Path(__file__)),results=results,cpu_s=process_time()-cpu,wall_s=perf_counter()-wall,
        camera_used=False,near_actor_used=False,no_forced_contact=True))


if __name__=='__main__':run()

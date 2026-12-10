"""Independent signed native replay of a rescued and a remaining lost old opening."""
from argparse import ArgumentParser
import os
from unittest.mock import patch
from . import tt543_ephemeral_vision as E, tt462_streak_witness as W
from .tt4_transfer_trial import _hash, _read, _write


def run(core):
    os.sched_setaffinity(0,{core})
    S=E.S
    p=E.seal()
    result=_read(E.REPORT)
    recovery=next(q['id'] for q in result['rows']
        if q['kind']=='known_shutter_loss' and q['alive_first']['ephemeral']['powered'][1])
    missed=next(q['id'] for q in result['rows']
        if q['kind']=='known_shutter_loss' and not q['alive_first']['ephemeral']['legal'][1])
    cases=[c for c in p['cases'] if c['id'] in (recovery,missed)]
    rows=[]
    with (S.C.speed.fast_court(),W.court(_read(S.C.NEAR.source.PLAN)['ready']) as (a,cad),
          S.C.NEAR.local.partner.enabled([]),patch.object(S.M.C.core,'draw',S.C.plan.DRAW)):
        for case in cases:
            for role in E.ROLES:
                f=E.path(case,role) if role=='ephemeral' else E.Path(case[role])
                point=_read(f) if role=='ephemeral' else E.first_point(f)
                z=W.replay_point(a,cad,point,role)
                if (not z['clearance']['clear'] or z['stats']['near_score_times']!=point['counted_times']
                        or z['stats']['far']!=point['offers']):
                    raise ValueError('Signed native or physical witness disagrees')
                rows.append(dict(id=case['id'],role=role,tape=str(f),sha256=_hash(f),witness=z))
    _write(E.ROOT/'signed-witness.json',dict(plan_sha256=_hash(E.PLAN),results_sha256=_hash(E.REPORT),
          retained=recovery,remaining_loss=missed,independent=True,near_actors_run=False,rows=rows))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('--core',type=int,default=0)
    run(p.parse_args().core)

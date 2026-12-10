"""Independently verify a newly earned live opening using only its recorded signs."""
from argparse import ArgumentParser
import os
from unittest.mock import patch

from . import tt462_streak_witness as W
from . import tt580_branchless_flight as F, tt580_shared_choice as D
from .tt4_transfer_trial import _read, _write, _hash


def run(core):
    os.sched_setaffinity(0,{core})
    protocol=F.check()
    raw=9627
    i=next(j for j,a in enumerate(protocol['decks']['course']['assessment'])if a['id']==raw)
    files={k:F.path(k,i)for k in ('frozen','carried')}
    old,new=[_read(files[k])for k in files]
    match=D.difference(new,old)
    if (not match or not match['same_actual_incoming'] or any(match['explores']) or match['point']!=0
        or match['carried']['leg']!=0 or not match['carried']['legal']or match['other']['legal']):
        raise ValueError('The verified opening must be a causal learned legal change')
    a=F.A
    ready=_read(a.S.C.NEAR.source.PLAN)['ready']
    records=[]
    with (a.S.C.speed.fast_court(),W.court(ready) as (court,cad),
          a.S.C.NEAR.local.partner.enabled([]),patch.object(a.S.M.C.core,'draw',a.DRAW)):
        for role,z in [('frozen',old),('carried',new)]:
            score=0;points=[]
            for q in z['points']:
                p=W.replay_point(court,cad,q,role)
                score=W.validate_record(p,q,score)['closing']
                if not p['clearance']['clear']:raise ValueError('Signed path has a collision')
                points.append(p)
            if score!=z['returns']:raise ValueError('Signed physical score does not reproduce')
            records.append(dict(role=role,returns=score,points=points,source=str(files[role]),
                                sha256=_hash(files[role])))
    _write(F.ROOT/'signed-opening-9627.json.gz',dict(id=raw,protocol=_hash(F.PLAN),
        same_camera_encoder_cue=match,verification=records,near_actor=False,stereo=False,
        actual_carried_prior_hash=_hash(F.path('carried',i-1))))
    print('TT580 independently verified',raw,[(r['role'],r['returns'],
        sum(q['clearance']['native_steps_and_final']for q in r['points']))for r in records],flush=True)


if __name__=='__main__':
    a=ArgumentParser(description=__doc__)
    a.add_argument('--core',type=int,default=2)
    run(a.parse_args().core)

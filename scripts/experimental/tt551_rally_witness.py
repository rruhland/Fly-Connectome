"""Verify the first exact curriculum opening rescue from signed joint commands."""
from argparse import ArgumentParser
import os
from unittest.mock import patch

from . import tt551_rally_curriculum as T, tt462_streak_witness as W
from .tt4_transfer_trial import _hash,_read,_write
from .tt_rally_credit import rally_outcomes

OUT=T.ROOT/'signed-opening-rescue.json'
S=T.S


def run(core):
    os.sched_setaffinity(0,{core});p=T.seal();r=_read(T.RESULT)
    i=next(j for j,x in enumerate(r['paired']['curriculum']['rows'])
           if any(y['leg']==0 and y['legal']==[False,True] for y in x['matched']))
    ready=_read(S.C.NEAR.source.PLAN)['ready'];R=[]
    with (S.C.speed.fast_court(),W.court(ready) as (a,cad),S.C.NEAR.local.partner.enabled([]),
          patch.object(S.M.C.core,'draw',T.ORD)):
        for role in ('stock','curriculum'):
            f=T.file('held',role,i);z=T.verify(f)['point']
            if z['card']!=p['held'][i]:raise ValueError('Assignment changed')
            proof=W.replay_point(a,cad,z,role)
            if not proof['clearance']['clear']:raise ValueError('Signed replay was not physically clear')
            W.validate_record(proof,z,0)
            first=z['placements']['delivered'][0]
            R.append(dict(role=role,source_sha256=_hash(f),source=str(f),
                           incoming=S.V.T.origin.arrival(z['events'],first),contact=first['near_contact'],
                           referee=rally_outcomes(z['events']),proof=proof))
            print('TT551 signed rescue',z['card']['id'],role,proof['stats']['near'],flush=True)
    if (R[0]['incoming']!=R[1]['incoming'] or
        [z['referee'][0]['legal'] for z in R]!=[False,True]):
        raise ValueError('Same physical payout failed to replay')
    _write(OUT,dict(assessment_sha256=_hash(T.RESULT),assignment=i,id=p['held'][i]['id'],
                    native_controls_only=True,rows=R))


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__);cli.add_argument('--core',type=int,default=4)
    run(cli.parse_args().core)

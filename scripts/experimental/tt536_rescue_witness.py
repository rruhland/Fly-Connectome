"""Independently reissue the first exact opening rescued by the new real image clocks."""
from argparse import ArgumentParser
import os
from unittest.mock import patch
from . import tt536_interleaved_vision as M,tt462_streak_witness as audit
from .tt4_transfer_trial import _hash,_read,_write

OUT=M.ROOT/'signed-rescue.json'

def run(core):
    os.sched_setaffinity(0,{core});p=M.seal();score=_read(M.RESULT)
    i=next(j for j,r in enumerate(score['rows']) if r['first_match'] and r['first_match']['legal']==[False,True]
           and r['first_match']['powered'][1])
    ready=_read(M.C.NEAR.source.PLAN)['ready'];rows=[]
    with (M.C.speed.fast_court(),audit.court(ready) as (a,cad),M.C.NEAR.local.partner.enabled([]),
         patch.object(M.M.C.core,'draw',M.C.plan.DRAW)):
        for role in ('stock','dense'):
            file=M.filename('live',role,i);tape=_read(file);proof=audit.replay_point(a,cad,tape,role)
            if not proof['clearance']['clear']:raise ValueError('Replayed actual arm contact was not clear')
            d=a.point_placements()['delivered'][0]
            rows.append(dict(source=str(file),sha256=_hash(file),incoming=M.T.origin.arrival(a.events,d),
               first_actual_contact=d['near_contact'],first_own_landed=d['near_landed'],**proof))
            print('TT536 independent signed witness',proof['id'],role,proof['stats']['near'],flush=True)
    if (rows[0]['incoming']!=rows[1]['incoming'] or [r['first_own_landed'] for r in rows]!=[False,True]):
        raise ValueError('The independent replay did not recover the same-ball rescue')
    _write(OUT,dict(protocol_sha256=_hash(M.PLAN),pilot_sha256=_hash(M.RESULT),signed_near_commands_only=True,rows=rows))
    return rows

if __name__=='__main__':
    cli=ArgumentParser(description=__doc__);cli.add_argument('--core',type=int,default=4);run(cli.parse_args().core)

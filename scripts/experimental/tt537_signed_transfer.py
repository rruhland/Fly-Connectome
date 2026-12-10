"""Verify first exact fresh earned opening and any first adverse example without vision."""
from argparse import ArgumentParser
import os
from unittest.mock import patch
from . import tt537_dense_streaks as S,tt462_streak_witness as W
from .tt4_transfer_trial import _hash,_read,_write

OUT=S.ROOT/'signed-opening-transfer.json'

def run(core):
    os.sched_setaffinity(0,{core});S.seal();d=_read(S.RESULT);roles={}
    for role,Q in d['pairs'].items():
        for target,state in [('new answered',[False,True]),('paid lost',[True,False])]:
            found=next((r for r in Q['cases'] if r['common'] and any(z['receipt']==1 and z['paid']==state and
                         (target!='new answered' or z['powered'][1]) for z in r['common'][0]['exact_received'])),None)
            if found:
                z=roles.setdefault(found['id'],dict(stock='ordinary reference'));z[role]=target
    if not roles:return None
    R=[];p=S.seal();ready=_read(S.C.NEAR.source.PLAN)['ready']
    with (S.C.speed.fast_court(),W.court(ready) as (a,cad),S.C.NEAR.local.partner.enabled([]),
          patch.object(S.M.C.core,'draw',S.C.plan.DRAW)):
        for ident,A in roles.items():
            i=next(i for i,a in enumerate(p['assessment']) if a['id']==ident);seen=[]
            for role,purpose in A.items():
                f=S.dest(i,role);tape=_read(f);count=0;list_proof=[]
                for z in tape['points']:
                    g=W.replay_point(a,cad,z,role)
                    if not g['clearance']['clear']:raise ValueError('Independent physical arm replay has collision')
                    next_=W.validate_record(g,z,count);count=next_['closing']
                    list_proof.append(g)
                if tape['returns']!=count:raise ValueError('Carried official control replay score differs')
                p0=list_proof[0];d0=tape['points'][0]
                exact=S.V.T.origin.arrival(d0['events'],d0['placements']['delivered'][0])
                seen.append(dict(role=role,kind=purpose,source_sha256=_hash(f),initial_incoming=exact,returns=count,points=list_proof))
                print('TT537 signed transfer',ident,role,count,flush=True)
            if len({z['initial_incoming']for z in seen})!=1:raise ValueError('Opening match changed')
            R.append(dict(id=ident,roles=seen))
    _write(OUT,dict(source_summary_sha256=_hash(S.RESULT),signed_actions_only=True,cases=R))
    return R

if __name__=='__main__':
    a=ArgumentParser(description=__doc__);a.add_argument('--core',type=int,default=4);run(a.parse_args().core)

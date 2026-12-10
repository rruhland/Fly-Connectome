"""Independent exact signed native verification of the largest TT571 live gain."""
from argparse import ArgumentParser
import os
from unittest.mock import patch

import numpy as np

from . import tt462_streak_witness as W, tt571_public_online as P
from .tt4_transfer_trial import _read, _write, _hash
from .tt19_view_full_game import digest_json


def same_opportunity(control,learner,seed):
    seq=np.random.default_rng(seed).integers(1,2**30,size=24)
    for j,(a,b) in enumerate(zip(control['points'],learner['points'])):
        first=next((k for k,(u,v) in enumerate(zip(a['actions'],b['actions']))if u!=v),None)
        if first is None:
            if a['actions']!=b['actions'] or a['events']!=b['events']:raise ValueError('Physical divergence before signed commands diverged')
            continue
        ev=lambda q:[e for e in q['events']if e['time']<=first/60.+1e-9]
        if ev(a)!=ev(b) or a['card']!=b['card'] or a['shot']!=b['shot']:raise ValueError('Different common physical prefix')
        idx=[]
        for q in (a,b):
            idx.append(max(k for k,v in enumerate(q['windows'])if v['t']<=first))
        x,y=(z['windows'][i]for z,i in zip((a,b),idx,strict=True))
        if idx[0]!=idx[1] or x['t']!=y['t'] or x['feature']!=y['feature']:
            raise ValueError('First productive choice was not supported on the same public cue')
        noise=np.random.default_rng(np.random.SeedSequence([int(seq[control['index']]),j,idx[0]]))
        return dict(point=j,first_issued_separation=first,feature_clock=x['t'],optical_ordinal=idx[0],
            preceding_controls_sha256=digest_json(a['actions'][:first]),public_feature=x['feature'],
            matching_events_before_action=True,shared_ticket=float(noise.random()),
            reset=dict(mode=x['mode'],command=a['actions'][first],gains=x['predicted_gain'],probe=x['explore'],support=x['available']),
            carried=dict(mode=y['mode'],command=b['actions'][first],gains=y['predicted_gain'],probe=y['explore'],support=y['available']))
    raise ValueError('No changed signed input on a reportedly improved streak')


def run(core):
    os.sched_setaffinity(0,{core})
    a=P.original.C.A;p=a.check();final=_read(P.RESULT)
    if final['protocol']!=_hash(P.PLAN):raise ValueError('Online witness requires an unchanged reported public course')
    best=max(final['rows'],key=lambda q:q['out']['carried']['score']-q['out']['reset']['score'])
    i=best['index'];p0={'reset':P.file('reset',i),'carried':P.file('carried',i)}
    tapes={k:_read(f)for k,f in p0.items()};cue=same_opportunity(tapes['reset'],tapes['carried'],_read(P.PLAN)['seed'])
    ready=_read(a.S.C.NEAR.source.PLAN)['ready'];result=[]
    with (a.S.C.speed.fast_court(),W.court(ready) as (court,cad),a.S.C.NEAR.local.partner.enabled([]),
          patch.object(a.S.M.C.core,'draw',a.DRAW)):
        for k,t in tapes.items():
            count=0;proof=[]
            for q in t['points']:
                z=W.replay_point(court,cad,q,k);count=W.validate_record(z,q,count)['closing']
                if not z['clearance']['clear']:raise ValueError('Independent physical clearance failed')
                proof.append(z)
            if count!=t['returns']:raise ValueError('Independent full native score diverged')
            result.append(dict(role=k,signed_source=str(p0[k]),sha256=_hash(p0[k]),returns=count,points=proof))
    _write(P.ROOT/'signed-online-witness.json.gz',dict(protocol=_hash(P.PLAN),results=_hash(P.RESULT),
            id=best['id'],index=i,common_opportunity=cue,verification=result,near_actor=False,stereo=False))
    print('TT571 online native verify',best['id'],[(q['role'],q['returns'])for q in result],
          'first shared cue',cue,flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('--core',type=int,default=1);a=p.parse_args();run(a.core)

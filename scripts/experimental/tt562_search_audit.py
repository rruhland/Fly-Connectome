"""Read settled TT562 physical tapes without opening more practice or updating a policy."""
from collections import Counter

import numpy as np

from . import tt562_rehearsal_course as C
from .tt4_transfer_trial import _read, _write, _hash
from .tt_rally_credit import rally_outcomes


def run():
    p=C.check();figures={};rows=[];maxima={}
    for r in (C.ZERO,*C.ROLES):
        summaries={};settled=[]
        for c in C.stages(p,'search'):
            src=C.destination('search',c,r);v=_read(src)
            if not v['complete']:raise ValueError('Do not use an incomplete physical tape as a legal loss')
            d,i=C.recipe(p,'search',c);C.S.match.verify_stream(v,d,i)
            q0=_read(C.destination('search',c,C.ZERO));receipt=[s for q in v['points'] for s in rally_outcomes(q['events'])]
            r0=C.H.live.match_pair(q0,v)
            early=r0['first_playable'];clk=[q['residual']['first'] for q in v['points']]
            lag=sum(q['residual']['clocks'] for q in v['points'])
            plen=max(len(q['counted_times']) for q in v['points'])
            z=dict(role=r,id=c['id'],bank=c['bank'],width=c['width'],score=v['returns'],
                longest_point=plen,source_sha256=_hash(src),cpu=sum(q['point_cpu_s'] for q in v['points']),
                physical=sum(q['physical_s'] for q in v['points']),n_points=len(v['points']),
                reasons=dict(Counter(q['reason'] for q in v['points'])),
                powered=sum(s['powered'] for s in receipt),received=len(receipt),
                command_clocks=lag,first_change=clk,initial=early,exact_receipts=r0['exact_receipts'])
            settled.append(z);rows.append(z)
        maxima[r]=max(x['longest_point'] for x in settled)
        for b in ('new','old'):
            summaries[b]={}
            for w in C.W:
                a=[x for x in settled if x['bank']==b and x['width']==w]
                paid=[old for x in a for old in x['exact_receipts'] if old['receipt']>1]
                v=[x['score'] for x in a]
                summaries[b][w]=dict(scores=v,median=float(np.median(v)),sum=sum(v),
                     active=sum(x['command_clocks']>0 for x in a),
                     exact_openings=sum(bool(x['initial'] and x['initial']['exact_signed_prefix']) for x in a),
                     exact_later_gain=sum(x['legal']==[False,True] for x in paid),
                     exact_later_loss=sum(x['legal']==[True,False] for x in paid),
                     actual_replies=sum(x['powered'] for x in a),cpu=sum(x['cpu'] for x in a))
        figures[r]=summaries
    total=Counter()
    for z in rows:total.update(z['reasons'])
    _write(C.ROOT/'search-audit.json',dict(protocol=_hash(C.PLAN),rows=rows,signs=figures,longest=maxima,
        count=len(rows),cpu=sum(q['cpu'] for q in rows),physical=sum(q['physical'] for q in rows),
        points=dict(total),legal=sum(q['score'] for q in rows),answers=sum(q['powered'] for q in rows)))
    print('TT562 searched',len(rows),'natural points',dict(total),sum(q['score'] for q in rows),
          sum(q['powered'] for q in rows),'longest',maxima,flush=True)


if __name__=='__main__':
    run()

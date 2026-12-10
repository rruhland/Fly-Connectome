"""Retain uncapped physical evidence of alternate-skill replication, even when it fails."""
from collections import Counter
from statistics import median

from . import tt565_committed_course as C
from .tt4_transfer_trial import _read, _write, _hash
from .tt_rally_credit import rally_outcomes


def run():
    p=C.check();fit=_read(C.MODEL);rows=[]
    for i,id_,w,g in C.files(p,'train',C.KNOWN):
        a,b=[g[k] for k in C.KNOWN];paired=C.original.H.live.match_pair(a,b)
        early=paired['first_playable'];matching=paired['exact_receipts']
        values={}
        for k,z in g.items():
            received=[x for q in z['points'] for x in rally_outcomes(q['events'])]
            values[k]=dict(total=z['returns'],powered=sum(x['powered'] for x in received),received=len(received),
                           cpu=sum(q['point_cpu_s'] for q in z['points']),physical=sum(q['physical_s'] for q in z['points']),
                           no_feed=sum(q['reason']=='no_playable_feed' for q in z['points']),
                           first=None if not received else received[0]['legal'],committed=z['selected'])
        rows.append(dict(index=i,id=id_,width=w,early=early,matched_later=[q for q in matching if q['receipt']>1],
                         values=values,expert_sources={k:_hash(C.dest('train',i,k)) for k in C.KNOWN}))

    order={}
    for w in ('all',*C.W):
        examples=[r for r in rows if w=='all' or r['width']==w]
        q={}
        for k in C.KNOWN:
            x=[z['values'][k] for z in examples];s=[a['total'] for a in x]
            q[k]=dict(median=median(s),total=sum(s),zeros=s.count(0),played_opening_losses=sum(a['first'] is False for a in x),
                      unavailable_openings=sum(a['first'] is None for a in x),best=max(s),
                      physically_available=sum(a['committed'] is not None for a in x),
                      actually_committed=dict(Counter(a['committed'] or 'no_choice' for a in x)),
                      **{v:sum(a[v] for a in x) for v in ('powered','received','cpu','physical','no_feed')})
        differences=[r['values'][C.P.WIDE]['total']-r['values'][C.P.BASE]['total'] for r in examples]
        order[w]=dict(actors=q,exact_first=sum(bool(r['early'] and r['early']['exact_signed_prefix']) for r in examples),
                      later_gains=sum(q['legal']==[False,True] for r in examples for q in r['matched_later']),
                      later_losses=sum(q['legal']==[True,False] for r in examples for q in r['matched_later']),
                      wins=sum(v>0 for v in differences),losses=sum(v<0 for v in differences),ties=differences.count(0))
    d=dict(protocol=_hash(C.PLAN),fit=_hash(C.MODEL),advanced=fit['advance'],result=order,rows=rows)
    _write(C.ROOT/'acquisition-audit.json',d)
    print('TT565 native acquisition',order,flush=True)


if __name__=='__main__':
    run()

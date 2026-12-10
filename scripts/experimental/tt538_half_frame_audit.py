"""Audit matched incoming balls and native response after TT538 scoring."""
from collections import Counter
from pathlib import Path

import numpy as np

from . import tt538_half_frame_games as G
from .tt4_transfer_trial import _hash, _read, _write
from .tt_rally_credit import rally_outcomes

V = G.V
AUDIT = G.F.ROOT / 'common-arrivals.json'


def role(rows):
    grades = [q for z in rows for q in rally_outcomes(z['events'])]
    vals = [q['referee']['near'] for q in rows]
    clocks = sum(len(q['actions']) for q in rows)
    return dict(returns=vals, median=float(np.median(vals)),
                zeroes=sum(q==0 for q in vals), five=sum(q>=5 for q in vals),
                received_legs=len(grades), paid=sum(q['legal'] for q in grades),
                powered=sum(q['powered'] for q in grades),
                legal_foregone_next_reply=sum(q['legal'] and not q['powered'] for q in grades),
                actual_winners=dict(Counter(str(z['referee']['winner']) for z in rows)),
                actual_terminals=dict(Counter(z['referee']['reason'] for z in rows)),
                captures={str(i):sum(z['captures'].get(f'rendered_{i}',0) for z in rows) for i in (0,1)},
                controls=clocks, measured_full_cpu_ms_per_control=1000.*sum(q['cpu_s'] for q in rows)/clocks)


def audit():
    p=G.seal();r=_read(G.RESULT)
    if r['protocol_sha256']!=_hash(G.PROTOCOL):
        raise ValueError('Game results use a different fixed-input protocol')
    a,b=[],[]
    compare=[];totals=Counter();inputs={}
    for s in p['cards']:
        i=s['ordinal'];f0=V.filename('live','stock',i);f1=G.F.ROOT/f'live-{i:02d}-learned.json.gz'
        old,new=_read(f0),_read(f1)
        inputs[str(f0)]=_hash(f0);inputs[str(f1)]=_hash(f1)
        a.append(old);b.append(new)
        O,N=(q['placements']['delivered'] for q in (old,new))
        X,Y=(rally_outcomes(q['events']) for q in (old,new))
        R=[]
        for j in range(max(len(O),len(N))):
            gl=[rows[j] if j<len(rows) else None for rows in (X,Y)]
            path=[rows[j] if j<len(rows) else None for rows in (O,N)]
            bounce=[None if k is None or k['near_bounce'] is None else k['near_bounce']['location'] for k in path]
            same=all(q is not None for q in bounce) and V.T.origin.arrival(old['events'],path[0])==V.T.origin.arrival(new['events'],path[1])
            de=[None if row is None else bool(row['legal']) for row in gl]
            R.append(dict(leg=j, same_actual_incoming=same, bounce_xyz=bounce, legal=de,
                          powered=[None if row is None else row['powered'] for row in gl]))
            if same:totals['same_incoming']+=1
            elif all(q is not None for q in path):totals['alignable_ordinal_but_different_incoming']+=1
            elif path[1] is not None:totals['new_later_receipt']+=1
            else:totals['stock_only_later_receipt']+=1
            if same and de[0]!=de[1]:totals['same_incoming_legal_flips']+=1
        compare.append(dict(id=s['id'],rows=R))
    wide=next(q for q in a if q['id']==9899)
    dense=_read(V.filename('live','dense',4))
    clock=next(j for j,(u,v) in enumerate(zip(wide['actions'],dense['actions'])) if u!=v)
    d=dict(protocol_sha256=_hash(G.PROTOCOL), stock=role(a),learned=role(b),
           common=compare, comparisons=dict(totals), inputs_sha256=inputs,
           cost=dict(transition_mean_cpu_us=1.e6*sum(z['transition_cpu_s'] for z in b)/sum(len(z['actions']) for z in b),
                     transition_cpu_s=sum(z['transition_cpu_s'] for z in b)),
           dense_only_opening_witness=dict(id=9899, dense_first_changed_control=clock,
                stock_packet_at_that_clock=wide['public_base'][clock],
                actual_near_bounce_at_control_clock=60.*wide['placements']['delivered'][0]['near_bounce']['time'],
                source=str(V.filename('live','dense',4)),sha256=_hash(V.filename('live','dense',4))))
    _write(AUDIT,d)
    print(d['stock'],d['learned'],d['comparisons'],d['cost'],flush=True)


if __name__=='__main__':
    audit()

"""Recount full streaks, exact optical parity, real deliveries and control deadlines."""
from argparse import ArgumentParser
from collections import Counter
from statistics import median
import numpy as np

from . import tt537_dense_streaks as S
from .tt4_transfer_trial import _hash,_read,_write
from .tt_rally_credit import rally_outcomes

def timings(D):
    P=[q for d in D for q in d['points']]
    A=np.asarray([r for q in P for r in q['timing']])*1000.
    N=1000./60.
    h=dict(controls=len(A),meaning=['CPU full control','wall full control','CPU to issued command','wall to issued command'],
           mean_ms=A.mean(axis=0).tolist(),p90_ms=np.percentile(A,90,axis=0).tolist(),
           above_16p67_count=(A>N).sum(axis=0).tolist(),above_16p67_fraction=np.mean(A>N,axis=0).tolist(),
           even_odd_cpu_ms=[np.mean([r[0] for q in P for j,r in enumerate(q['timing']) if j%2==p])*1000 for p in (0,1)])
    h.update(point_process_cpu_s=sum(q['point_cpu_s']for q in P),point_wall_s=sum(q['point_wall_s']for q in P),
             physically_simulated_s=sum(q['physical_s']for q in P))
    return h

def scores(D):
    C=Counter();A=[r['returns']for r in D]
    for d in D:
        for p in d['points']:
            a=rally_outcomes(p['events'])
            C.update(points=1,actual_received=len(a),legal=sum(q['legal']for q in a),far_powered=sum(q['powered']for q in a),
                     opponent_missed_after_legal=sum(q['won_on_return']for q in a),no_feed=p['offers']==0,
                     touched=sum(q['near_contact'] is not None for q in p['placements']['delivered']),
                     exposures_even=p['captures'].get('rendered_0',0),exposures_odd=p['captures'].get('rendered_1',0),
                     new_odd_selected=p['captures'].get('odd_replaced',0))
            if p['reason']=='arm_fault':C[f"arm_fault:{p['terminal']['reason']}"]+=1
    return dict(scores=A,median=float(median(A)),zeros=A.count(0),
                at_least_5=sum(x>=5 for x in A),at_least_10=sum(x>=10 for x in A),
                best=max(A),**dict(C))

def pair(B,A):
    rows=[];c=Counter();stride_visible=0
    for a,b in zip(B,A,strict=True):
        z=dict(id=a['points'][0]['card']['id'],stock=a['returns'],new=b['returns'],common=[])
        for j,(u,v) in enumerate(zip(a['points'],b['points'])):
            if (u['card'],u['shot'])!=(v['card'],v['shot']):raise ValueError('Independent scheduled serve changed')
            first=next((i for i,(r,s) in enumerate(zip(u['actions'],v['actions'])) if r!=s),None)
            limit=np.inf if first is None else first/60.+1.e-9
            E=[e for e in u['events'] if e['time']<=limit];F=[e for e in v['events'] if e['time']<=limit]
            if E!=F:raise ValueError('Physical outcomes diverged before first unequal emitted motor action')
            U=[e for e in u['even'] if first is None or e['t']<=first];V=[e for e in v['even'] if first is None or e['t']<=first]
            if U!=V:raise ValueError('Original even RGB/history did not match through physical prefix')
            stride_visible+=len(U)
            P=[r['placements']['delivered'] for r in (u,v)];Q=[rally_outcomes(r['events'])for r in (u,v)]
            x=dict(point=j,serve=u['card']['id'],first_different_action=first,exact_even_packets=len(U),exact_received=[])
            for i,(p,q) in enumerate(zip(*P)):
                h,z1=[S.V.T.origin.arrival(E['events'],s)for E,s in ((u,p),(v,q))]
                t=p['far_contact']['step']+1
                if h!=z1:continue
                legal=[x1[i]['legal']for x1 in Q];answered=[x1[i]['powered']for x1 in Q]
                if j==0 and i==0:
                    c['original_opening_same_physical_flight']+=1
                    c[f'opening_paid:{int(legal[0])}→{int(legal[1])}']+=1
                    if u['actions'][:t]!=v['actions'][:t]:
                        x['same_initial_flight_but_prestrike_controls_changed']=dict(receipt=1,fingerprint=h,paid=legal,powered=answered)
                if u['actions'][:t]!=v['actions'][:t]:continue
                current=dict(receipt=i+1,fingerprint=h,paid=legal,powered=answered,
                             touch=[bool(t['near_contact'])for t in (p,q)],
                             next_legal=[v1[i+1]['legal'] if len(v1)>i+1 else None for v1 in Q])
                x['exact_received'].append(current)
                c[f'{int(legal[0])}→{int(legal[1])}']+=1
                if j==0 and i==0:c['original_opening_exact']+=1
            z['common'].append(x)
        rows.append(z)
    dif=[z['new']-z['stock']for z in rows]
    counts=np.arange(len(rows));rng=np.random.default_rng([S.SEED,82]);shape=(4999,len(rows)//2)
    ix=np.c_[rng.choice(counts[::2],size=shape),rng.choice(counts[1::2],size=shape)]
    old=np.asarray([z['stock'] for z in rows]);new=np.asarray([z['new'] for z in rows])
    U=old[ix];V=new[ix];diff=np.mean(V-U,axis=1);change=np.median(V,axis=1)-np.median(U,axis=1)
    return dict(even_public_and_RGB_frames_before_action_exact=stride_visible,exact_receives=dict(c),cases=rows,
        delta=dif,wins=sum(s>0 for s in dif),losses=sum(s<0 for s in dif),ties=dif.count(0),
        paired_width_stratified_bootstrap95=dict(mean_difference=np.quantile(diff,[.025,.975]).tolist(),
            pooled_median_difference=np.quantile(change,[.025,.975]).tolist()))

def report():
    p=S.seal();D={};sources={}
    for role in S.roles():
        R=[]
        for i in range(len(p['assessment'])):
            f=S.dest(i,role);d=_read(f)
            if (d['protocol_sha256']!=_hash(S.PLAN) or not d['complete'] or
                d['shutter_audit_sha256']!=_hash(S.QUOTA)):raise ValueError('Missing originally assigned native play')
            S.match.verify_stream(d,p,i);R.append(d);sources[str(f)]=_hash(f)
        D[role]=R
    a=dict(protocol_sha256=_hash(S.PLAN),optical_shutter_sha256=_hash(S.QUOTA),sources=sources,
           roles={role:dict(all=scores(r),compact=scores(r[::2]),lateral=scores(r[1::2]),timing=timings(r))
                  for role,r in D.items()},
           pairs={role:pair(D['stock'],r)for role,r in D.items()if role!='stock'})
    _write(S.RESULT,a)
    print('TT537 ',[(r,z['all']['median'],z['all']['legal'],z['timing']['mean_ms'][:2])for r,z in a['roles'].items()],flush=True)
    return a

if __name__=='__main__':
    cli=ArgumentParser(description=__doc__);cli.parse_args();report()

"""Fit an anchored preference from actual prospective randomized delayed credit."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from statistics import median
import numpy as np
from . import tt528_next_receipt as S
from .tt4_transfer_trial import _hash,_read,_write
from .tt_rally_credit import rally_outcomes

TRAIN=S.ROOT/'practice-effects.json';RESULT=S.ROOT/'held-results.json'

def load(plan,stage,role):
    Q=plan['decks'][stage]
    D=[]
    for i in range(len(Q['assessment'])):
        file=S.path(stage,role,i);d=_read(file)
        if not d['complete'] or d['protocol']!=_hash(S.PLAN):raise ValueError('Need all independently assigned real points')
        S.MATCH.verify_stream(d,Q,i);D.append(d)
    return D

def windows(r):
    for d in r:
        for p in d['points']:
            for q in p['windows']:
                yield d['stream'],p['point_index'],q

def aggregate(x):
    B=[(i,p,z)for i,p,z in x if z['earned'] is not None]
    c=Counter()
    for i,p,q in B:
        c['current_legal']+=q['current'] is True;c['has_next']+=q['next_received']
        c['next_legal']+=q['next'] is True;c['no_reply_win']+=q['closure']=='winner_no_reply'
        c['first_fault']+=q['closure']=='current_fault';c['stock_next_fault']+=q['closure']=='stock_following_fault'
        c['earned']+=q['earned'];c['actually_changed']+=q['option_changed_controls']>0
    for name in ('current_legal','has_next','next_legal','no_reply_win','first_fault','stock_next_fault','earned','actually_changed'):c[name]+=0
    return dict(assigned=len(x),settled=len(B),censored=len(x)-len(B),streams=len({i for i,_,_ in B}),
                two_pay_streams=len({i for i,_,r in B if r['next'] is True}),**dict(c))

def estimate(plan,context,D):
    raw=[(i,p,z) for i,p,z in windows(D) if z['context']==context]
    arms=[aggregate([r for r in raw if r[2]['dose']==i]) for i in (0,1)]
    keys=['current_legal','next_legal','earned']
    def dif(k):
        return None if not all(r['settled'] for r in arms) else arms[1][k]/arms[1]['settled']-arms[0][k]/arms[0]['settled']
    delta={k:dif(k) for k in keys}
    counts=plan['fitting'];groups={d['stream']:np.zeros((2,4)) for d in D}
    for i,_,z in raw:
        if z['earned'] is None:continue
        groups[i][z['dose']]+=[1,z['current'] is True,z['next'] is True,z['earned']]
    G=np.asarray(list(groups.values()));rng=np.random.default_rng([S.SEED,context,57])
    Res=G[rng.integers(0,len(G),size=(counts['bootstrap_replicates'],len(G)))].sum(axis=1)
    valid=np.all(Res[:,:,0]>0,axis=1)
    deltas=Res[valid,1,1:]/Res[valid,1,:1]-Res[valid,0,1:]/Res[valid,0,:1]
    intervals={}
    for j,k in enumerate(keys):
        q=[.05,counts['one_sided_cluster_bootstrap_quantile'],.95]
        intervals[k]=np.quantile(deltas[:,j],q).tolist() if len(deltas) else None
    support=all(a['settled']>=counts['min_settled'] and a['streams']>=counts['min_distinct_streams_per_arm'] for a in arms)
    gates=dict(support=support,counterfactual_credit_bound=bool(intervals['earned'] and intervals['earned'][1]>0.),
        practical_net=bool(delta['earned'] is not None and delta['earned']>=counts['mean_window_gain']),
        protects_first=bool(delta['current_legal'] is not None and delta['current_legal']>=counts['minimum_immediate_difference']),
        following_gain=bool(delta['next_legal'] is not None and delta['next_legal']>=counts['minimum_unconditional_next_gain']),
        genuine_distinct_powered_continuation=arms[1]['two_pay_streams']>=counts['minimum_alt_distinct_two_paid_streams'])
    return dict(context=context,label=S.CONTEXT[context],neutral_alternative=arms,effect=delta,cluster_percentiles=intervals,
                valid_bootstraps=int(valid.sum()),gates=gates,admit=all(gates.values()))

def fit():
    p=S.seal();D=load(p,'practice','random')
    rows=[estimate(p,i,D) for i in range(len(S.CONTEXT))]
    chosen=max((a for a in rows if a['admit']),key=lambda a:a['cluster_percentiles']['earned'][1],default=None)
    now=max((r for r in rows if r['gates']['support'] and r['effect']['current_legal']>0. and
             r['cluster_percentiles']['current_legal'][1]>0.),key=lambda a:a['cluster_percentiles']['current_legal'][1],default=None)
    for i,n,q in windows(D):
        if q['dose']!=S.assigned(i,n,q['receipt']):raise ValueError('Actual attempt was not prospectively randomized')
    result=dict(protocol=_hash(S.PLAN),practice={str(S.path('practice','random',i)):_hash(S.path('practice','random',i))
                 for i in range(len(D))},cells=rows,selected_context=None if chosen is None else chosen['context'],
                 immediate_only_context_diagnostic=None if now is None else now['context'],
                 missing_following='A point winner gets its official current +1 without imaginary next negative. Per-reply conditional outcomes are descriptive, not the randomized causal contrast.',
                 practice_all=overview(D),
                 practice_eligible_receipts=sum(1 for _ in windows(D)))
    _write(TRAIN,result)
    _write(S.MODEL,dict(practice_sha256=_hash(TRAIN),protocol=result['protocol'],selected_context=result['selected_context'],
                         selected_name=None if chosen is None else chosen['label'],default='TT503 stock'))
    print('TT528 causal practice',result['selected_context'],[(r['label'],r['effect'],r['gates'])for r in rows],flush=True)
    return result

def overview(D):
    c=Counter();scores=[z['returns'] for z in D]
    for d in D:
        for r in d['points']:
            cert=rally_outcomes(r['events'])
            c.update(points=1,received=len(cert),legal=sum(x['legal'] for x in cert),
                     powered=sum(x['powered'] for x in cert),real_winner=sum(x['won_on_return'] for x in cert),
                     no_feeds=r['offers']==0,windows=len(r['windows']),
                     material=sum(w['option_changed_controls']>0 for w in r['windows']),
                     cpu_s=r['seconds_cpu'],controls=len(r['actions']))
            if r['reason']=='arm_fault':c['arm_fault:'+r['terminal']['reason']]+=1
    return dict(streams=len(D),median=float(median(scores)) if scores else None,
                at_least5=sum(s>=5 for s in scores),at_least10=sum(s>=10 for s in scores),
                zeros=scores.count(0),best=max(scores,default=0),scores=scores,**dict(c))

def matched_window(x,y):
    wx={r['receipt']:r for r in x['windows']};wy={r['receipt']:r for r in y['windows']};pairs=[]
    for n in sorted(set(wx)&set(wy)):
        a,b=wx[n],wy[n];o=x['placements']['delivered'][n-1]
        end=int(o['far_contact']['step'])
        if a['incoming']!=b['incoming'] or x['actions'][:end+1]!=y['actions'][:end+1]:continue
        pairs.append(dict(id=x['card']['id'],receipt=n,target_incoming=a['incoming'],context=b['context'],
                         option=b['dose'],actual_changed=b['option_changed_controls'],
                         current=[a['current'],b['current']],following=[a['next'],b['next']],
                         following_was_delivered=[a['next_received'],b['next_received']],
                         next_incoming=[a['next_incoming'],b['next_incoming']],
                         following_stock_controls=[a['protected_stock_controls'],b['protected_stock_controls']],
                         closure=[a['closure'],b['closure']],windows_earned=[a['earned'],b['earned']]))
    return pairs

def held():
    p=S.seal();m=_read(S.MODEL)
    if m['selected_context'] is None:raise ValueError('Held allocations unopened by the frozen gate')
    B,H=[load(p,'held',r) for r in ('stock','learned')]
    rows=[]
    for a,b in zip(B,H,strict=True):
        d=dict(id=a['points'][0]['card']['id'],width=a['points'][0]['card']['exposure'],base=a['returns'],
               learned=b['returns'],common_windows=[],same_opening=None)
        for j,(x,y) in enumerate(zip(a['points'],b['points'])):
            E=[z['placements']['delivered'] for z in (x,y)]
            if j==0 and all(E):
                strict=[S.T.origin.arrival(k['events'],v[0]) for k,v in zip((x,y),E)]
                end=int(E[0][0]['far_contact']['step'])
                if strict[0]==strict[1] and x['actions'][:end+1]==y['actions'][:end+1]:
                    d['same_opening']=[bool(q[0]['near_landed'])for q in E]
            d['common_windows'].extend([dict(point=j,**v) for v in matched_window(x,y)])
        rows.append(d)
    eligible=[q for r in rows for q in r['common_windows'] if q['option'] and q['actual_changed']]
    following=[q for q in eligible if q['current']==[True,True] and q['following_was_delivered']==[True,True]]
    positive=[q for q in following if q['following']==[False,True]]
    negative=[q for q in following if q['following']==[True,False]]
    o=[r['same_opening'] for r in rows if r['same_opening'] is not None]
    base,active=overview(B),overview(H)
    native_losses=[q for q in eligible if q['current']==[True,False]]
    d=dict(protocol=_hash(S.PLAN),learner_sha256=_hash(S.MODEL),rows=rows,
           stock=base,anchored=active,per_width={k:dict(stock=overview([x for j,x in enumerate(B) if j%2==i]),
               learned=overview([x for j,x in enumerate(H) if j%2==i]))for i,k in enumerate(('compact','lateral'))},
           learned_real_following_rescues=positive,following_losses=negative,exact_target_early_losses=native_losses,
           both_current_paid_with_actual_stock_reply=len(following),
           exact_changed_target_windows=len(eligible),exact_openings=len(o),opening_gain=o.count([False,True]),
           opening_loss=o.count([True,False]))
    _write(RESULT,d);print('TT528 held',list(map(len,[eligible,following,positive,negative])),base['median'],active['median'],flush=True)
    return d

if __name__=='__main__':
    cli=ArgumentParser(description=__doc__);cli.add_argument('stage',choices=('fit','held'));a=cli.parse_args()
    (fit if a.stage=='fit' else held)()

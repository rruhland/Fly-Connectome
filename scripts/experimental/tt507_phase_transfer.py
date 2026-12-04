"""Fixed examination and retention after chronological TT507 practice."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt507_paid_phase_course as train
from . import tt462_streak_witness as witness
from .tt4_transfer_trial import _hash,_read,_write
from .tt_rally_credit import rally_outcomes


ROOT=train.ROOT/'transfer';RULE=ROOT/'protocol.json';OUT=ROOT/'results.json'
ROLES={'original':0,'after12':2,'after18':3}


def seal():
    p=train.seal();course=_read(train.INDEX);ROOT.mkdir(parents=True,exist_ok=True)
    if course['completed']!=3:raise ValueError('Independent assessment remains unopened until all chronological training blocks finish')
    a=dict(plan=_hash(train.PLAN),code=_hash(Path(__file__)),training=_hash(train.INDEX),
           checkpoints={k:train.digest(v) for k,v in ROLES.items()},
           study='All fixed independent first starts, new measured serving streams. The two endpoints were fixed before all training. '
                 'Use original vs final on all 16, and after twelve on the first eight only. Compare the final also to the six exact older '
                 'paid-control streams, using TT503 archived native baseline and one literal original native reissue sentinel.',
           reward='Full TT462 count carries on an actual won point. Missing deliveries and lets are distinct. A timeout is saved as '
                  'incomplete rather than a fault, and no incomplete point contributes to the final median.')
    if not RULE.exists():_write(RULE,a)
    if _read(RULE)!=a:raise ValueError('Changed frozen chronological end point or assessment')
    return a


def path(scope,i,role):return ROOT/f'{scope}-{i:02d}-{role}.json.gz'


def play(job):
    scope,i,role=job;p=train.seal() if scope=='new' else train.phase.seal();protocol=_read(RULE)
    f=path(scope,i,role);d=_read(f) if f.exists() else dict(plan=_hash(RULE),role=role,complete=False,returns=0,points=[])
    if d['plan']!=_hash(RULE) or d['role']!=role:raise ValueError('Attempted resume with another learned arm')
    if train.coach.TEACHER is not None:raise ValueError('Held learner unexpectedly owns a teacher')
    if d.get('unresolved') is not None:return dict(scope=scope,index=i,role=role,complete=False,returns=d['returns'])
    prior=train.match.verify_stream(d,p,i);S=train.STOCK;S0=train.M.WORLD[0][0];exchange=S0.exchange
    train.Expanded.BLOCK=ROLES[role];lesson=S.local.court
    while not d['complete']:
        ordinal=len(d['points']);c,shot=train.match.serve(p,i,ordinal);counter=train.match.PointCounter(prior)
        def observed(*a,**k):
            r=exchange(*a,**k);counter.observe(r[-1]['events']);return r
        with (patch.object(S0,'exchange',observed),patch.object(S.source,'far',S.local.partner),
              patch.object(lesson.actor,'Player',train.Expanded)):
            g=lesson.native(c,shot,'phased')
        r=g['record'];part=dict(point_index=ordinal,card=c,shot=shot,actions=r['actions'],events=r['events'],placements=r['placements'])
        if counter.terminal is None or counter.terminal['kind']=='timeout':
            d.update(unresolved=part,cpu_s=d.get('cpu_s',0.)+g['summary']['cpu_s']);_write(f,d)
            return dict(scope=scope,index=i,role=role,complete=False,returns=prior)
        tally=counter.finish();q={**part,**tally};native=witness.update_count(prior,witness.native_stats(r['events']));
        if native['closing']!=q['closing_count'] or native['reason']!=q['reason']:
            raise ValueError('Public teacher-free streak disagrees with the native scoring audit')
        prior=q['closing_count'];d['points'].append(q);d.update(complete=q['reason']=='arm_fault',returns=prior,
            cpu_s=d.get('cpu_s',0.)+g['summary']['cpu_s']);train.match.verify_stream(d,p,i);_write(f,d)
    return dict(scope=scope,index=i,role=role,complete=True,returns=prior)


def jobs():
    p=train.seal();held=p['assessment'];J=[]
    for i,c in enumerate(held):
        J.extend(('new',i,m) for m in ('original','after18'))
        if i<p['middle_n']:J.append(('new',i,'after12'))
    controls=p['protected'];J=[('old',controls[0]['index'],'original'),*[('old',v['index'],'after18') for v in controls],*J]
    return J


def run(cores):
    p=seal();J=jobs()
    with train.get_context('spawn').Pool(len(cores),initializer=train.worker,initargs=(tuple(cores),False)) as pool:
        for a in pool.imap_unordered(play,J,chunksize=1):print('TT507 transfers',a,flush=True)
    return report()


def exact_openings(a,b):
    out=[];arrival=train.STOCK.source.direct.lesson.prior.arrival
    for q,r in zip(a['points'],b['points']):
        if q['card']!=r['card'] or q['shot']!=r['shot']:break
        marks=next((t for t,(a,b) in enumerate(zip(q['actions'],r['actions'])) if a!=b),min(len(q['actions']),len(r['actions'])));
        A,B=[z['placements']['delivered'] for z in (q,r)];
        X,Y=[rally_outcomes(z['events']) for z in (q,r)];
        for j,(x,y) in enumerate(zip(A,B)):
            if x['far_contact']['time']*60.>marks+1.e-9 or arrival(q['events'],x)!=arrival(r['events'],y):break
            out.append(dict(point=q['point_index'],receipt=j+1,legal=[X[j]['legal'],Y[j]['legal']],powered=[X[j]['powered'],Y[j]['powered']]))
    return out


def sample(a):
    points=a['points'];f=[rally_outcomes(p['events']) for p in points];C=Counter(p['reason'] for p in points);
    return dict(total=a['returns'],complete=a['complete'],points=len(points),nofeed=C['no_playable_feed'],won=C['opponent_miss'],
                lets=C['let'],played=sum(bool(v) for v in f),first_legal=next((z[0]['legal'] for z in f if z),None),
                powered=sum(q['powered'] for g in f for q in g),open_point_returns=len(points[0]['counted_times']) if points else None,
                coach=0,cpu=a.get('cpu_s'))


def aggregate(rows,role,early=None):
    checks=[q[role] for q in rows if role in q and (early is None or q['index']<early)];m=[q['total'] for q in checks if q['complete']];
    return dict(assigned=len(checks),complete=len(m),returns=sum(m),median=float(np.median(m)) if m else None,
                zeros=m.count(0),at_least5=sum(x>=5 for x in m),at_least10=sum(x>=10 for x in m),
                nofeed_points=sum(r['nofeed'] for r in checks),won_points=sum(r['won'] for r in checks),
                noted_powered=sum(r['powered'] for r in checks),first_legal=sum(r['first_legal'] is True for r in checks),scores=m)


def paired_summary(rows,role):
    v=np.asarray([[r['original']['total'],r[role]['total']] for r in rows
                  if role in r and r['original']['complete'] and r[role]['complete']]);
    if not len(v):return dict(n=0)
    n=len(v);x=v[:,1]-v[:,0];j=np.random.default_rng(5071209).integers(0,n,(20000,n));s=v[j];
    d=np.median(s[:,:,1],axis=1)-np.median(s[:,:,0],axis=1)
    return dict(n=n,improved=int(sum(x>0)),worsened=int(sum(x<0)),same=int(sum(x==0)),paired_median=float(np.median(x)),
                distribution_median_change=float(np.median(v[:,1])-np.median(v[:,0])),
                distribution_median_95_paired_start_bootstrap=np.percentile(d,[2.5,97.5]).tolist())


def report():
    seal();p=train.seal();T=[];old=[]
    for i,c in enumerate(p['assessment']):
        z={'index':i,'id':c['id'],'scope':c['exposure']};W={};
        for k in ROLES:
            if k=='after12' and i>=p['middle_n']:continue
            W[k]=_read(path('new',i,k));z[k]=sample(W[k]);
        z['same']={k:exact_openings(W['original'],v) for k,v in W.items() if k!='original'};T.append(z)
    for j,c in enumerate(p['protected']):
        o=_read(Path(c['file']));f=_read(path('old',c['index'],'after18'));
        if j==0:
            replay=_read(path('old',c['index'],'original'));
            if o['points']!=replay['points']:raise ValueError('Original TT503 reissue sentinel diverged from independent archive')
        old.append(dict(id=c['id'],index=c['index'],scope=c['scope'],original=sample(o),after18=sample(f),same=exact_openings(o,f)))
    D={k:aggregate(T,k) for k in ROLES};D['first8_original']=aggregate(T,'original',8);Q={w:{k:aggregate([t for t in T if t['scope']==w],k) for k in ('original','after18')}
            for w in ('compact','lateral')};E={k:aggregate(old,k) for k in ('original','after18')};
    pairs={};
    for k in ('after12','after18'):
        ledger=[s for g in T for s in g['same'].get(k,[])];pairs[k]=dict(same=len(ledger),new=sum(x['legal']==[False,True] for x in ledger),lost=sum(x['legal']==[True,False] for x in ledger),
                opened_new=sum(x['receipt']==1 and x['point']==0 and x['legal']==[False,True] for x in ledger),
                opened_lost=sum(x['receipt']==1 and x['point']==0 and x['legal']==[True,False] for x in ledger));
    D0=util.normalize(dict(plan=_hash(RULE),total=D,width=Q,prior=E,matched=pairs,
                     paired_stats={r:paired_summary(T,r) for r in ('after12','after18')},
                     retention_paired=paired_summary(old,'after18'),held=T,protected=old));_write(OUT,D0);return D0


util=train.util


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('stage',choices=('run','report'));p.add_argument('--cores',type=int,nargs='+',default=[2,4]);a=p.parse_args()
    z=run(a.cores) if a.stage=='run' else report();print('TT507 complete original/expanded',z['total'],z['matched'],flush=True)

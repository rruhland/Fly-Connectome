"""The sealed every-receive online course, matched clocks and independent whole games."""
import argparse
from collections import Counter
import fcntl
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import numpy as np

from . import tt595_every_receive as F, tt592_live_continuation as older
from . import tt588_earn_once as E, tt584_population_course as T
from .tt4_transfer_trial import _hash,_read,_write
from .tt19_view_full_game import digest_json
from .tt_rally_credit import rally_outcomes

ROOT=F.ROOT
PLAN=ROOT/'protocol.json'
BANK=ROOT/'prior.json'
REPORT=ROOT/'results.json'
PRACTICE=168
FRESH=24
N=PRACTICE+FRESH
ROLES=('carry','reset','frozen')


def seal():
    if PLAN.exists():return check()
    ROOT.mkdir(exist_ok=True)
    b=F.prior()
    _write(BANK,b)
    with patch.multiple(T.R,ROOT=ROOT,NEW={'learning':PRACTICE,'closing':FRESH},SEED=F.SEED):
        d,scan=T.R.fresh_decks()
    old=E.check()['prior']['retention']
    rng=np.random.default_rng(F.SEED+2)
    source=[Path(__file__),Path(F.__file__),BANK,older.PLAN,older.BANK,E.PLAN,T.PLAN,
            *(Path(f)for f in b['source'])]
    z=dict(schema='tt595-every-later-receive-no-absent-feedback-v1',decks=d,
      old=old,chronology=[dict(deck='learning'if i<PRACTICE else 'closing',
        slot=i if i<PRACTICE else i-PRACTICE,ticket=int(rng.integers(1,2**31)))for i in range(N)],
      exploration=dict(learning=.46,closing=.30,neutral_given_explore=.30,law_choice='Uniform among intact alternatives after neutral seat, independent of evolving memory.'),
      goal='Expected >600 genuine post-opening deliveries. Use all published confirmed later balls, including missing-camera events as exact neutral. Observe only one actually issued signed feedback law (or exact neutral) per receipt, normal physical game and changed reply. Current own score immediately updates its body/context readout. Next actual return/fault is a delayed distinct on-policy label with both actions recorded, not uniquely caused by the previous movement. Never attribute a further reward across serves. Whole streak final authority.',
      controls='The carried learner updates from real public outcome during the native game and across all sequential points/streaks; reset updates within the same streak from the identical initial prior and identical tickets then forgets. Frozen uses the same initial prior and no updates/exploration. No native donor reuse. Literal TT553 is also assessed separately on the new closing 24; 12 earlier paid streaks test absolute retained skill. No opening change. Never replace assigned starts based on outcome.',
      sources_scanned=scan,pins={str(f):_hash(f)for f in source})
    _write(PLAN,z)
    return z


def check():
    z=_read(PLAN)
    for f,h in z['pins'].items():
        if _hash(Path(f))!=h:raise ValueError(f'Mutated online experiment input {f}')
    return z


def destination(stage,i,role):
    return ROOT/f'{stage}-{i:03}-{role}.json.gz'


def context(p,stage,i):
    if stage=='older':return E.context(_read(E.PLAN),'retention',p['old'][i])
    c=p['chronology'][i]
    return p['decks'][c['deck']],c['slot']


def tickets(p,i,role,stage):
    if stage=='older' or role not in ('carry','reset'):
        return [(False,0.)]*2048
    r=np.random.default_rng(p['chronology'][i]['ticket'])
    armed=p['exploration']['learning'if i<PRACTICE else 'closing']
    a=r.random((2048,2))
    return [(bool(x<armed),float(y))for x,y in a]


def audit_labels(q):
    ordinary=rally_outcomes(q['events'])
    first=0 if q['opening_count'] else 1
    own=[r for r in ordinary[first:]if r['reward'] is not None]
    v=q['visits'];current=[z for z in q['feedback']if z['channel']=='legal']
    if len(own)!=len(v)or len(v)!=len(current)or any(r['legal']!=t['legal'] for r,t in zip(own,v,strict=True)):
        raise ValueError('Unused or mislabeled genuine later feedback')
    pairs=[(a,b)for a,b in zip(v,v[1:])if a['legal']]
    actual=[z for z in q['feedback']if z['channel']=='next']
    expected=[(a['ordinal'],b['arm'],b['legal'])for a,b in pairs]
    if expected!=[(a['ordinal'],a['next_arm'],bool(a['value']))for a in actual]:
        raise ValueError('Delayed outcome or intervening action mismatches the ordinary ledger')
    if q['reason']!='timeout' and len(ordinary[first:])!=len(v):
        raise ValueError('Unsettled later offer in a completed regulation point')
    return len(own),len(actual)


def complete(p,stage,i,role,book,readonly=False):
    d,k=context(p,stage,i);f=destination(stage,i,role)
    id0=d['assessment'][k]['id']
    stamp=dict(protocol=_hash(PLAN),role=role,stage=stage,i=i,id=id0,start_model=book.stamp())
    z=_read(f)if f.exists()else dict(**stamp,points=[],returns=0,complete=False,ordinal=0)
    if any(z[k0]!=v for k0,v in stamp.items()):
        raise ValueError('A chronological learner did not resume from its exact previous checkpoint')
    E.verify(z,d,k)
    for q in z['points']:
        audit_labels(q)
        for a in q['feedback']:book.ingest(a)
        if q['readout_after']!=book.stamp():
            raise ValueError('Public training transcript cannot reproduce fitted checkpoint')
    units=tickets(p,i,role,stage);start=perf_counter()
    while not(z['complete']or z.get('native_censored')):
        j=len(z['points']);card,shot=F.S.match.serve(d,k,j)
        q=F.point(card,shot,j,z['returns'],book,z['ordinal'],units,dry=role=='stock')
        q['readout_after']=book.stamp();audit_labels(q)
        z['points'].append(q);z['ordinal']=q['next_index']
        z['complete']=q['reason']=='arm_fault'
        if q['reason']=='timeout':
            z['native_censored']=True;z['returns']+=len(q['counted_times'])
        else:z['returns']=q['closing_count']
        E.verify(z,d,k);_write(f,z)
    n=sum(len(q['visits'])for q in z['points'])
    acts=Counter(a['arm']for q in z['points']for a in q['visits'])
    print('TT595',stage,f'{i:03}',role,id0,z['returns'],'observed',n,'acts',dict(acts),
          'learned_interactions',int(book.n[:,0].sum()),'wall',round(perf_counter()-start,3),flush=True)
    return z


def live(role,core,shard,parts):
    p=seal();F.S.C.worker([core])
    prior=F.Readout(_read(BANK),updates=True)
    book=prior.clone(updates=role in ('carry','reset'))
    if role=='carry'and parts!=1:raise ValueError('Real chronological learning cannot be sharded')
    rg=range(PRACTICE,N)if role=='stock'else range(N)
    for i in rg:
        if i%parts!=shard:continue
        if role=='reset':book=prior.clone(updates=True)
        q=complete(p,'live',i,role,book)
        if role=='carry'and (i+1)%24==0:
            _write(ROOT/f'after-{i+1:03}-carry.json',dict(protocol=_hash(PLAN),stamp=book.stamp(),visits=int(book.n[:,0].sum()),
                channels=book.n.tolist(),history=book.history))
    if role=='carry':
        _write(ROOT/'last-carried.json',dict(protocol=_hash(PLAN),stamp=book.stamp(),visits=int(book.n[:,0].sum()),
              channels=book.n.tolist(),history=book.history))


def retention(role,core,shard,parts):
    p=check();F.S.C.worker([core])
    book=F.Readout(_read(BANK),updates=True)
    if role=='carry':
        z=_read(ROOT/'last-carried.json')
        for e in z['history']:book.ingest(e)
        if z['stamp']!=book.stamp():raise ValueError('Incorrect attained final learner')
    book.updates=False
    for i in range(len(p['old'])):
        if i%parts==shard:complete(p,'older',i,role,book)


def summary(data):
    a=[T.summarize(z)for z in data]
    score=[v['score']for v in a]
    live=[q for z in data for q in z['points']]
    visit=[v for q in live for v in q.get('visits',())]
    value=[v for q in live for v in q.get('feedback',())]
    return dict(scores=score,total=sum(score),median=median(score),zero=score.count(0),
        growth={str(k):sum(n>=k for n in score)for k in (1,2,5,10,30,100)},offers=sum(q['offers']for q in a),
        powered=sum(q['powered']for q in a),unfed=sum(q['no_feeds']for q in a),censored=sum(not q['complete']for q in a),
        physical_postopening=max(sum(q['offers']for q in a)-sum(q['opening']is not None for q in a),0),
        visible_visits=len(visit),epoch_labels=dict(Counter(z['channel']for z in value)),
        publicly_cued=sum(not v['no_optics']for v in visit),missing_optics=sum(v['no_optics']for v in visit),
        material=sum(v['motion']>=4 for v in visit),actions=dict(Counter(v['arm']for v in visit)),
        exploratory=sum(v['choice']['explore']for v in visit),ret_pos=sum(v['legal']for v in visit),
        other_action_next=sum(v['channel']=='next'and v['arm']!=v['next_arm']for v in value),
        unbroken_max=max(len(q['counted_times'])for z in data for q in z['points']),
        coresum=sum(q['point_cpu_s']for q in live),ordinary_calls=sum(len(q['actions'])for q in live))


def pair_score(a,b):
    return dict(wins=sum(x>y for x,y in zip(a,b,strict=True)),losses=sum(x<y for x,y in zip(a,b,strict=True)),
        total_delta=sum(a)-sum(b),median_delta=median(a)-median(b))


def report():
    p=check();z={}
    for role in ROLES:z[role]=[_read(destination('live',i,role))for i in range(N)]
    score={r:summary(x)for r,x in z.items()}
    close={r:summary(x[-FRESH:])for r,x in z.items()}
    close['stock']=summary([_read(destination('live',i,'stock'))for i in range(PRACTICE,N)])
    old={r:summary([_read(destination('older',i,r))for i in range(len(p['old']))])for r in ('carry','frozen')}
    old['stock']=summary([_read(Path(c['stocks']['tape']))for c in p['old']])
    cutoff={}
    for i in range(0,N,24):cutoff[str(i)]={r:summary(x[i:i+24])for r,x in z.items()}
    finish=_read(ROOT/'last-carried.json')
    out=dict(protocol=_hash(PLAN),all=score,closing=close,old=old,bins=cutoff,carried=finish['visits'],
       realized_learning_updates={r:(v['epoch_labels']if r in ('carry','reset')else {})for r,v in score.items()},
       contrasts={r:pair_score(close['carry']['scores'],b['scores'])for r,b in close.items()if r!='carry'})
    _write(REPORT,out)
    print('TT595 final closing',close,'older',old,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(__doc__);p.add_argument('stage',choices=('seal','live','older','report'))
    p.add_argument('--role',choices=(*ROLES,'stock'),default='carry')
    p.add_argument('--core',type=int,default=2);p.add_argument('--shard',type=int,default=0);p.add_argument('--parts',type=int,default=1)
    a=p.parse_args()
    if a.stage=='seal':
        q=seal();print('TT595 sealed',_hash(PLAN),len(q['chronology']),len(_read(BANK)['records']),flush=True)
    elif a.stage=='live':live(a.role,a.core,a.shard,a.parts)
    elif a.stage=='older':retention(a.role,a.core,a.shard,a.parts)
    else:report()

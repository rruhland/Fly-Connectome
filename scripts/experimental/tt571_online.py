"""Branchless, point-boundary TT571 learning versus matched frozen and reset learners."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np

from . import tt571_consolidation as C
from .tt4_transfer_trial import _read, _write, _hash
from .tt_rally_credit import rally_outcomes

ROOT=C.ROOT;PLAN=ROOT/'online-protocol.json';RESULT=ROOT/'online-results.json'
ROLES=('carried','reset','frozen')
SEED=5719031
PROBE=.19
UPDATE=.75
LIMIT=.25


def seal():
    C.check();p=C.A.check();m=_read(C.MODEL)
    if not m['advance']:raise ValueError('Need factual student-class causal recovery first')
    if PLAN.exists():return check()
    q=dict(schema='tt571-true-sequential-student-mode-learning',pins={str(f):_hash(f)for f in (
               Path(__file__),C.EXAM,C.MODEL,C.A.PLAN,C.A.skill.MODEL)},
           starts=[c['id']for c in p['deck']['online']['assessment']],seed=SEED,
           exact_initial='One balanced frozen initialization all arms, chosen before the frozen game outcomes. '
                         'No fresh or old retention score fits the online actor. Outcomes here test whether '
                         'actual single-stream updating helps, not authorization to displace TT553.',
           epochs='Choose one of the exactly enacted direct feedback modes at an observed inbound cue. '
                  'A small shared random draw by enrolled stream, actual point and optical action-window '
                  'ordinal permits one coherent trial on supported choices. No per-clock action noise. '
                  'Each actual native point is played once per arm; no restore/fork/retry for learning.',
           comparator='Frozen has identical exploration but does not update. Reset runs the identical online '
                      'update but forgets between independent assigned streaks; within a continued streak '
                      'it can already use its own real earlier points. Carried keeps that same state across '
                      'all 24. Paired starts and random tickets do not imply equivalent later arrivals.',
           feedback='Update only after that ordinary natural point. Align unique optical action windows '
                    'between actual public own legal awards, and genuine final offered arm faults. '
                    'An ambiguous association or unoffered next receive does not teach a negative. '
                    'Public legal current reward plus .40 real next payoff only when a next receive '
                    'was actually offered. Actual observed departure velocity is recorded independently '
                    'from official payoffs; it is not a clearance or force bonus.',
           consolidation='Fit only the actual chosen student mode with a carried regularized action value '
                         'update. Relative correction equals the change in current estimated mode output '
                         'minus the change for zero, starting from exact paired physical evidence. '
                         'Bound learning deviations and keep unsupported or known poor choices out of '
                         'exploration. Constant actuation matrices, ordinary current encoder and camera '
                         'feedback every tick, no privileged active teacher or trajectory replay.')
    _write(PLAN,q);return q


def check():
    q=_read(PLAN)
    if any(_hash(Path(f))!=v for f,v in q['pins'].items()):raise ValueError('Changed registered live learner or its initial physical evidence')
    return q


class Experience:
    def __init__(self,model,previous=None):
        self.source=model['absolute']
        a=self.source if previous is None else previous['history']
        self.history={k:dict(gram=np.asarray(z['gram']),moment=np.asarray(z['moment']))for k,z in a.items()}
        self.used=0 if previous is None else previous['used']
        self.weights={}
        self.refresh()

    def refresh(self):
        self.weights={k:np.linalg.solve(a['gram'],a['moment']) for k,a in self.history.items()}

    def adjustment(self,k,f):
        prior=self.source
        da=(self.weights[k]-prior[k]['beta'])@f
        dz=(self.weights['zero']-prior['zero']['beta'])@f
        return float(np.clip(da-dz,-LIMIT,LIMIT))

    def update(self,feedback):
        for d in feedback:
            a=self.history[d['mode']];x=np.asarray(d['feature']);y=float(d['target'])
            a['gram']+=UPDATE*np.outer(x,x);a['moment']+=UPDATE*x*y;self.used+=1
        if feedback:self.refresh()

    def dump(self):
        return dict(used=self.used,history={k:{j:x.tolist()for j,x in a.items()}for k,a in self.history.items()})


class Online(C.Policy):
    def __init__(self,model,state,seed,j):
        super().__init__(model);self.state=state;self.seed=seed;self.j=j;self.meta=None

    def select(self,f):
        _,base=super().select(f)
        g={m:v+self.state.adjustment(m,f) for m,v in base.items() if v>-.9999}
        a=max(g,key=g.get) if g and max(g.values())>C.ADV else 'zero'
        safe=[k for k in C.A.MODES[1:]if k in g and min(g[k],base[k])>=-.16]
        rng=np.random.default_rng(np.random.SeedSequence([self.seed,self.j,len(self.windows)]))
        explore=bool(safe and rng.random()<PROBE)
        if explore:a=('zero',*safe)[int(rng.integers(0,1+len(safe)))]
        self.meta=dict(explore=explore,available=safe,balanced_prior=base)
        return a,g

    def command(self,x,q,ref,stride,lo,hi):
        n=len(self.windows);u=super().command(x,q,ref,stride,lo,hi)
        if len(self.windows)!=n:self.windows[-1].update(self.meta,departure=[])
        if self.windows and x is not None and x[4]>.65 and -1.66<x[1]<-.70:
            d=self.windows[-1]['departure']
            if len(d)<3:d.append(np.asarray(x[3:6]).tolist())
        return u


def settle(point):
    # Only public referee awards and ordered, physically actuated optical windows.
    times=list(point['counted_times']);offers=rally_outcomes(point['events']);b=list(times)
    bits=[1.]*len(b)
    if point['reason']=='arm_fault' and len(offers)>len(times):
        b.append(float(point['terminal']['time']));bits.append(0.)
    windows=point['windows'];feedback=[];ambiguous=0;start=-1.e-6
    for i,end in enumerate(b):
        prev=[w for w in windows if start<w['t']/60.<=end+1.e-9]
        if len(prev)==1:
            a=prev[0];power=bool(i<len(offers) and offers[i]['powered']);next_score=bits[i+1] if power and i+1<len(bits) else None
            departure=a['departure']
            feedback.append(dict(t=a['t'],mode=a['mode'],feature=a['feature'],explore=a['explore'],
                legal=bits[i],powered=power,following=next_score,target=bits[i]+(C.REV*next_score if next_score is not None else 0.),
                measured_departure=None if len(departure)<2 else np.median(departure,axis=0).tolist()))
        elif len(prev)>1:ambiguous+=len(prev)
        start=end
    return feedback,ambiguous


def file(role,i):return ROOT/f'online-{role}-{i:02}.json.gz'


def stream(deck,i,role,base,prior,seed):
    f=file(role,i);tag=_hash(PLAN)
    start=Experience(base).dump() if role!='carried' else prior
    z=_read(f) if f.exists() else dict(role=role,index=i,protocol=tag,points=[],complete=False,returns=0,
                                       start=start,current=start)
    if z['protocol']!=tag or z['start']!=start:raise ValueError('Lost assigned chronological model history')
    if not z.get('censored'):C.A.S.match.verify_stream(z,deck,i)
    state=Experience(base,z['current'])
    while not z['complete'] and not z.get('censored'):
        j=len(z['points']);c,shot=C.A.S.match.serve(deck,i,j)
        rr=C.episode(c,shot,j,z['returns'],Online(base,state,seed,j))
        labels,ambiguous=settle(rr) if rr['reason']!='timeout' else ([],0)
        q=dict(rr,score_feedback=labels,ambiguous=ambiguous)
        if role!='frozen':state.update(labels)
        z['points'].append(q)
        if q['reason']=='timeout':z['censored']=True;_write(f,z);break
        z.update(complete=q['reason']=='arm_fault',returns=q['closing_count'],current=state.dump())
        C.A.S.match.verify_stream(z,deck,i);_write(f,z)
    if z.get('censored'):raise ValueError('Native timeout preserved with no fabricated progress')
    print('TT571 online',role,i,deck['assessment'][i]['id'],z['returns'],state.used,flush=True)
    return z['current']


def play(role,core):
    p=C.A.check();plan=check();C.A.S.C.worker([core]);base=_read(C.MODEL)['groups']['balanced'];d=p['deck']['online']
    state=Experience(base).dump();rng=np.random.default_rng(plan['seed'])
    for i,seed in enumerate(rng.integers(1,2**30,size=len(d['assessment']))):
        state=stream(d,i,role,base,state,int(seed))


def report():
    p=C.A.check();check();d=p['deck']['online'];out={};rows=[]
    for i,c in enumerate(d['assessment']):
        history={k:_read(file(k,i)) for k in ROLES};o={}
        for k,v in history.items():
            if not v['complete'] or v['protocol']!=_hash(PLAN):raise ValueError('Online timeline is incomplete')
            C.A.S.match.verify_stream(v,d,i)
            w=[e for q in v['points']for e in rally_outcomes(q['events'])]
            chosen=[a for q in v['points']for a in q['windows']]
            labels=[a for q in v['points']for a in q['score_feedback']]
            o[k]=dict(score=v['returns'],opening=None if not w else w[0]['legal'],powered=sum(x['powered']for x in w),
                      unbroken=max(len(q['counted_times'])for q in v['points']),learned=v['current']['used'],
                      choice=dict(Counter(a['mode']for a in chosen)),explored=sum(a['explore']for a in chosen),
                      labelled=len(labels),eligible=sum(bool(a['available'])for a in chosen),
                      measured=sum(a['measured_departure'] is not None for a in labels),
                      ambiguous=sum(q['ambiguous']for q in v['points']),cpu=sum(q['point_cpu_s']for q in v['points']))
        rows.append(dict(index=i,id=c['id'],width=c['exposure'],out=o))
        if i==0:
            match_start=all(history[k]['points'][0]['actions']==history['frozen']['points'][0]['actions']for k in ROLES)
            if not match_start:raise ValueError('The live entrants differed before any real update')
    for k in ROLES:
        u=[r['out'][k]for r in rows]
        out[k]=dict(summary=C.stats(rows,k),actual_cpu=sum(q['cpu']for q in u),
                    exploration=sum(q['explored']for q in u),labelled=sum(q['labelled']for q in u),
                    measured=sum(q['measured']for q in u),prefix_counts=[sum(q['score']for q in u[:j])for j in (6,12,18,24)])
    _write(RESULT,dict(protocol=_hash(PLAN),first_point_exact=match_start,rows=rows,roles=out))
    print('TT571 online',out,flush=True)


if __name__=='__main__':
    a=ArgumentParser(description=__doc__);a.add_argument('task',choices=('seal','play','report'))
    a.add_argument('--role',choices=ROLES,default='carried');a.add_argument('--core',type=int,default=3);q=a.parse_args()
    if q.task=='play':play(q.role,q.core)
    else:globals()[q.task]()

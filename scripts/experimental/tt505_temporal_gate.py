"""Preserve the exact inexpensive learned motor; learn only when its early use pays."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt505_earned_prefix as t,tt505_paid_pupil as splits
from .tt4_transfer_trial import _hash,_read,_write
from .tt_rally_credit import rally_outcomes


RULE=t.ROOT/'temporal-gate-protocol.json';BANK=t.ROOT/'learned-temporal-select.json';LOO=t.ROOT/'temporal-select-result.json'
EXAM=t.ROOT/'held-temporal.json.gz';END=t.ROOT/'held-temporal-summary.json'


def seal():
    p=dict(protocol=_hash(t.PLAN),factual=_hash(t.RESULT),source=_hash(Path(__file__)),
           method='Keep exact TT503 cheap model on its own publicly eligible clocks and retain TT487 before and after it. '
                 'One release-excluded legality/continuation contrast fit selects the early gate. No command imitation or learning on held.',
           promote='Fixed cheap arm eligible for an independent transfer check if physical acquisition earned at least two '
                   'powered repaired faults with zero lost protected legal receipts. Add contextual comparison only if its '
                   'leave-one-release-out choices also retain that positive physical pattern. Both use the same teacher-free direct map.',
           exam='All assigned 16 new complete points for each included policy. Preserve score, no-feed status, actual replies, '
                'opening legal transitions, median, and paired exact-arrival comparisons. No new model fitting once opened.')
    if RULE.exists() and _read(RULE)!=p:raise ValueError('Changed registered exact-motor comparison')
    if not RULE.exists():_write(RULE,p)
    return p


def enabled(x,b):
    if b is None:return False
    if b.get('all'):return True
    I=b['rows'];d=np.sqrt(np.mean((np.asarray([z['key'] for z in I])-x)**2,axis=1));
    s=np.exp(-.5*(d/.68)**2)*np.clip((1.4-d)/.48,0.,1.);Y=np.asarray([q['advantage'] for q in I]);bad=np.asarray([q['lost'] for q in I]);
    return bool(np.sum(s)>.65 and (s@Y)/(np.sum(s)+.41)>.08 and (s@bad)/(np.sum(s)+.41)<.20)


def predict():
    p=seal();r=_read(t.RESULT);T=r['rows'];
    def example(g):
        z=g['data']['cheap'];return dict(id=g['group'],key=z['origin'],
             advantage=float(z['legal'])-float(z['baseline_legal'])+.15*np.clip(z['continuation']-z['baseline_score'],-4.,4.),
             new=z['earned'] and z['actual_powered'] and not z['baseline_legal'],lost=z['baseline_legal'] and not z['legal'],
             baseline_full=z['baseline_score'],candidate_full=z['continuation'])
    S=[example(g) for g in T];P=[];C=Counter()
    for z in S:
        yes=enabled(z['key'],dict(rows=[x for x in S if x['id']!=z['id']]));
        P.append(dict(id=z['id'],enable=yes,new=yes and z['new'],lost=yes and z['lost'],score=z['candidate_full'] if yes else z['baseline_full']));
        C.update(new_P=bool(yes and z['new']),lost_P=bool(yes and z['lost']),selected=yes,prior=z['baseline_full'],learnt=P[-1]['score'])
    d=t.src.normalize(dict(protocol=_hash(RULE),rows=P,validation=C,
             fixed=bool(sum(z['new'] for z in S)>=2 and not any(z['lost'] for z in S)),
             learnt=bool(C['new_P']>=2 and not C['lost_P'])));
    _write(LOO,d)
    if d['learnt']:_write(BANK,t.src.normalize(dict(rows=S,protocol=_hash(RULE))))
    return d


class Player(t.STOCK.Player):
    ROLE=None;ALL=[]

    def __init__(self,role):
        super().__init__('residual');self.motor=t.factored.CheapControls();self.fresh=True;self.on=False;self.prev=None;self.chosen=[];self.n=0;self.moves=[]
        self.ALL.append(self)

    def command(self,x,q,ref,stride,lo,hi):
        start=process_time();raw,_,nominal=t.current(self,x,q,ref,stride,lo,hi);target,_,active=self.motor.observe(x,q,raw);
        if x is not None and x[4]>.90 and x[1]>-1.05:self.fresh=True;self.on=False
        if self.fresh and x is not None and -.79<x[1]<-.20 and x[4]<-1.04:
            self.fresh=False;self.n+=1;key=t.src.observation(x,q,ref,q if self.prev is None else self.prev);
            self.on=enabled(key,self.ROLE);self.chosen.append(dict(tick=self.calls,n=self.n,on=self.on))
        if self.on and x is not None and (x[1]<=t.CAP_DEPTH or x[4]>-.72):self.on=False
        command=t.motor_issue(target,ref,stride,lo,hi) if self.on and active else nominal
        if np.max(abs(command-nominal))>.085:self.moves.append(dict(tick=self.calls,n=self.n));
        self.calls+=1;self.cpu+=process_time()-start;self.prev=q.copy();return command


def physical(j):
    key,c,s,package=j;Player.ALL=[];Player.ROLE=package;
    with patch.object(t.STOCK.source,'far',t.STOCK.local.partner),patch.object(t.STOCK.local.court.actor,'Player',Player):
        g=t.STOCK.local.court.native(c,s,'residual');
    a=Player.ALL[0];g['record'].update(gate_choices=a.chosen,material_receives=len({v['n'] for v in a.moves}));
    return dict(key=key,card=c,summary=g['summary'],record=g['record'])


def native(cores):
    learned=predict();p=t.seal()
    if not learned['fixed'] and not learned['learnt']:return None
    R=dict(tt487=None)
    if learned['fixed']:R['exact_early_temporal']=dict(all=True)
    if learned['learnt']:R['gated_early_temporal']=_read(BANK)
    jobs=[(f"{c['id']}/{r}",c,p['shots'][str(c['id'])],b) for c in p['held'] for r,b in R.items()];
    sig={r:t.digest_json(b) for r,b in R.items()};owned=_read(EXAM) if EXAM.exists() else dict(protocol=_hash(RULE),modes=sig,rows=[])
    if owned['modes']!=sig or owned['protocol']!=_hash(RULE):raise ValueError('Different sealed temporal comparison')
    have={z['key']:z for z in owned['rows']};todo=[q for q in jobs if q[0] not in have];
    if todo:
        with t.get_context('spawn').Pool(len(cores),initializer=t.worker,initargs=(tuple(cores),False)) as w:
            for z in w.imap_unordered(physical,todo,chunksize=1):
                have[z['key']]=z;owned['rows']=[have[q[0]] for q in jobs if q[0] in have];_write(EXAM,owned)
                print('TT505 exact temporal fresh',z['key'],z['summary']['legal'],z['record']['material_receives'],flush=True)
    R0={};A={z['key']:z for z in owned['rows']};
    for r in R:
        rows=[];S=[];C=Counter();
        for c in p['held']:
            key=f"{c['id']}/{r}";z=A[key];f=z['summary'];q=rally_outcomes(z['record']['events']);old=A[f"{c['id']}/tt487"];
            same=splits.verified_matches(old['record'],z['record']);C.update(nofeed=not q,paid_opening=bool(q and q[0]['legal']),
                zero_playable=bool(q and not f['legal']),legal=f['legal'],answered=f['powered'],
                material_receives=z['record']['material_receives'],same=len(same),exact_new=sum(o['legal']==[False,True] for o in same),
                same_lost=sum(o['legal']==[True,False] for o in same));
            rows.append(dict(id=c['id'],width=c['exposure'],scored=f['legal'],powered=f['powered'],
                             delivered=len(q),same=same,material=z['record']['material_receives']));
            if q:S.append(f['legal'])
        R0[r]=t.src.normalize(dict(summary=C,median=np.median([x['scored'] for x in rows]),
                median_playable=np.median(S) if S else None,paired=rows));
    out=dict(protocol=_hash(RULE),held=_hash(EXAM),report=R0);_write(END,out);return out


if __name__=='__main__':
    a=ArgumentParser(description=__doc__);a.add_argument('stage',choices=('predict','exam'));a.add_argument('--cores',type=int,nargs='+',default=[2,4]);o=a.parse_args()
    if o.stage=='predict':print(predict(),flush=True)
    else:native(o.cores)

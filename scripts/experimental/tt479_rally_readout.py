"""Fit one causal support-aware decision using actual comparative suffix rewards."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np

from . import tt479_rally_choice as t
from .tt435_effect_report import pair
from .tt475_effect_report import summarize_scores
from .tt4_transfer_trial import _hash, _read, _write
from .tt_rally_credit import rally_outcomes


RULE=t.ROOT/'readout-protocol.json'; AUDIT=t.ROOT/'practice-audit.json'; RESULT=t.ROOT/'results.json'
WEIGHT=np.array([1.,.68,.49,.37,.29,.23]); PRIOR=1.65; SIGMA=.59; MIN_DELTA=.105
METRIC=np.array([1.10,1.0,.90,1.1,1.05,1.1,.58,1.1,.78,.84,.58,.61,.68,.85,.37]); METRIC/=METRIC.mean()


def seal():
    t.seal(); pins={str(f):_hash(f) for f in (Path(__file__),t.PLAN)}
    if RULE.exists():
        p=_read(RULE)
        if p['pins']!=pins:raise ValueError('Different frozen feature, credit or fit source')
        return p
    p=dict(pins=pins,method='A fixed 15-component public sensory/body cue. Estimate counterfactual suffix gains with one normalized '
                            'local empirical estimate plus a regularized linear estimate on all actual branches. No positive evidence '
                            'from release ID, a desired hit position, or predicted outgoing outcome. Distance mask and two independent '
                            'positive neighbors protect the original on unfamiliar queries.',
           credit='One public credit per own legal return, even a winning return the far side cannot answer. For decision utility '
                  'the six nearest successive own legal returns are discounted by '+str(WEIGHT.tolist())+'. '
                  'Preservation cost subtracts .34 additional utility if the alternative destroys an incumbent legal first exchange. '
                  'No bonus for a visible-looking departure or for an opponent error before receipt. No input features from this outcome.',
           override=dict(stability_prior=PRIOR,sensory_radius=SIGMA,utility_margin=MIN_DELTA,required_positive_releases=2),
           practice_evaluation='Leave one measured release out, including all its later opportunities. Freeze and play the three '
                               'fully paired actual roles on all new held points regardless of leave-one-out score. No further sweeps.',
           selection='The episode choice is made once from the first public inbound cue. The motor is still one direct feedback '
                     'joint output on each control and the choice is released when the ball is visibly far/outward.')
    _write(RULE,p);return p


def outcome(s):
    if not s or any(r['reward'] is None for r in s):raise ValueError('Only completed actual receive suffixes may earn a training label')
    pay=sum(r['reward'] for r in s);power=sum(r['powered'] for r in s); first=s[0]['reward'];
    return dict(own=int(pay),powered=int(power),first=int(first),winner=bool(s[-1]['won_on_return']),
                utility=round(float(WEIGHT[:int(pay)].sum()),3))


def targets(r):
    a,b=[outcome(q) for q in r['roles']]; d=b['utility']-a['utility'];lost=a['first'] and not b['first']
    return [a,b],d-.34*int(lost)


def normalized(keys):return np.column_stack((np.ones(len(keys))*.85,keys*np.sqrt(METRIC/len(METRIC))))


def learn(rows):
    K=np.array([r['key'] for r in rows]); Y=np.asarray([targets(r)[1] for r in rows]);G=np.array([r['id'] for r in rows]);freq=Counter(G)
    weight=np.array([1./np.sqrt(freq[q]) for q in G]); D=normalized(K)
    b=np.linalg.solve(D.T@(weight[:,None]*D)+3.25*np.eye(D.shape[1]),D.T@(weight*Y))
    labels={j:i for i,j in enumerate(sorted(set(G)))}
    return dict(key=K.tolist(),utility=Y.tolist(),weight=weight.tolist(),groups=[labels[g] for g in G],linear=b.tolist())


class Readout:
    """Read only the current causal cue. No case identity or scoring state enters."""
    def __init__(self,package):
        self.K=np.asarray(package['key']);self.Y=np.asarray(package['utility']);self.W=np.asarray(package['weight']);
        self.groups=np.asarray(package['groups']);self.B=np.asarray(package['linear']);self.good=self.Y>=.2;

    def __call__(self,k):
        d=np.sqrt(np.mean(METRIC*(k-self.K)**2,axis=1));w=self.W*np.exp(-.5*(d/SIGMA)**2)
        anchor=self.good&(d<.73);gain_releases=len(set(self.groups[anchor]));
        support=float(np.sum(w)); protected=float(w@np.maximum(0.,-self.Y));benefit=float(w@np.maximum(0.,self.Y));
        local=float((benefit-protected)/(PRIOR+support));linear=float(normalized(np.atleast_2d(k))[0]@self.B)
        forecast=.70*local+.30*linear;decision=bool(gain_releases>=2 and forecast>MIN_DELTA)
        return decision,dict(prediction=forecast,local=local,linear=linear,gaining_sources=gain_releases,
                             support=support,closest=float(d.min()),local_positive_mass=benefit,local_negative_mass=protected)


def fit():
    seal(); plan=t.cuts();a=_read(t.BRANCH)
    if a['source']!=_hash(t.CUT) or [(r['id'],r['leg']) for r in a['rows']]!=[(r['id'],r['leg']) for r in plan['rows']]:
        raise ValueError('All assigned native acquisition outcomes are needed')
    r=a['rows']; supported=[q for q in r if q['changed']]
    if not supported:raise ValueError('No actual signed action changed in acquisition')
    package=learn(r); folds={release:Readout(learn([q for q in r if q['id']!=release])) for release in {q['id'] for q in r}}
    stats={};details=[]
    full=Readout(package)
    for q in r:
        book,benefit=targets(q);lo,detail=folds[q['id']](np.asarray(q['key']));seen=full(np.asarray(q['key']))[0]
        z=stats.setdefault('later' if q['leg'] else 'first',Counter()); diff=book[1]['own']-book[0]['own'];
        z.update(dict(real_controls=bool(q['changed']),comparison=1,first_both_pay=all(p['first'] for p in book),
                      new_legal=book[1]['first'] and not book[0]['first'],lost_first=book[0]['first'] and not book[1]['first'],
                      all_action_suffix_gain=diff,all_action_better=diff>0,all_action_worse=diff<0,loo_action=lo,
                      loo_more_score=lo and diff>0,loo_less_score=lo and diff<0,loo_scores_delta=diff if lo else 0,
                      loo_lost_first=lo and book[0]['first'] and not book[1]['first']))
        details.append(dict(id=q['id'],leg=q['leg'],source=q['source'],roles=book,signed_utility=benefit,
                            physical_motion=bool(q['changed']),chose_loo=lo,exact_model_choice=seen,**detail))
    package.update(rules=_hash(RULE),data=_hash(t.BRANCH),plan=_hash(t.PLAN));_write(t.MODEL,package)
    _write(AUDIT,dict(model=_hash(t.MODEL),counts={k:dict(v) for k,v in stats.items()},rows=details,
                     training_cpu_s=sum(r0['cpu_s'] for r0 in r)))
    print('TT479 learned actual suffix audit',stats,flush=True);return package


def report():
    t.seal();seal();p=_read(t.ASSESS);d=t.seal()['decks']['held']['assessment'];ids=[c['id'] for c in d]
    if p['source']!=_hash(t.MODEL) or p['plan']!=_hash(t.PLAN):raise ValueError('Frozen held controller changed')
    r={k:[q for q in p['rows'] if q['role']==k] for k in t.ROLES}
    if any([z['id'] for z in q]!=ids for q in r.values()):raise ValueError('All assigned full held games are required')
    balls={k:[q['game'] for q in A] for k,A in r.items()}; audit={}
    for k,A in r.items():
        g=summarize_scores([dict(row=q['game'],cpu_s=q['cpu_s']) for q in A]);before=Counter();coverage={};eventual=[]
        for c,game in zip(d,balls[k],strict=True):
            scoped=t.native_cue_rows(game);R=rally_outcomes(game['events']);D=game['placements']['delivered'];a=Counter();
            by=(R[0]['reward'] if R else None);first=next((q for q in scoped if not q['leg']),None)
            for q in scoped:
                j=q['leg'];z=R[j];phase='later' if j else 'first'; touched=D[j]['near_contact'] is not None
                a[phase+'_offered_cue']+=1
                o=q['observable_index'];active=any(v['observable_index']==o for v in game['impulse']);
                a[phase+'_acted']+=active;a[phase+'_paid_under_action']+=active and z['legal'];
                a[phase+'_answered_under_action']+=active and z['powered'];a[phase+'_act_touched']+=active and touched
            for q in game['decision']:
                if q['chosen'] and not any(q['observable_index']==v['observable_index'] for v in scoped):a['chosen_before_any_official_receipt']+=1
            v=coverage.setdefault(c['exposure'],dict(own=[],entries=0,points=0,receives=0,low_x=None,high_x=None));v['own'].append(game['own']);
            v['entries']+=bool(R);v['points']+=1;v['receives']+=len(R)
            xs=[q['receive_line']['xyz'][0] for q in D if q['receive_line'] is not None];
            if xs:v['low_x']=min(xs) if v['low_x'] is None else min(v['low_x'],min(xs));v['high_x']=max(xs) if v['high_x'] is None else max(v['high_x'],max(xs))
            before.update(a);eventual.append(dict(id=c['id'],exposure=c['exposure'],own=game['own'],far=game['far'],
                first_paid=by,first_decision=first,later=[q for q in scoped if q['leg']],actual=dict(a)))
        audit[k]=dict(scores=g,received_activation=dict(before),coverage=coverage,points=eventual)
    pairings={k:pair(balls['trusted'],balls[k]) for k in ('adaptive','always')}
    pairings['adaptive_vs_always']=pair(balls['always'],balls['adaptive'])
    result=dict(plan=_hash(t.PLAN),model=_hash(t.MODEL),native=_hash(t.ASSESS),roles=audit,comparisons=pairings)
    _write(RESULT,result)
    print('TT479 fresh full points',[(k,v['scores'],v['received_activation']) for k,v in audit.items()],flush=True)
    print('TT479 identical receipts',[(k,v['actual_exact']) for k,v in pairings.items()],flush=True);return result


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('step',choices=('seal','fit','report'));cmd=p.parse_args()
    {'seal':seal,'fit':fit,'report':report}[cmd.step]()

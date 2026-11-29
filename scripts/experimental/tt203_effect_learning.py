"""Fit and test direct motor feedback from paired public movement effects."""
from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch
from time import process_time

import numpy as np
from . import tt203_public_effect as cal
from . import tt199_joint_feedback as t
from . import tt199_native_search as physical
from .tt4_transfer_trial import _hash,_read,_write

ROOT=cal.ROOT; PLAN=ROOT/'learning.protocol.json'; FIT=ROOT/'frozen-effect-policy.json'; OUT=ROOT/'native-matched.json.gz'
AMPLIFY=1.85; PENALTY=.67; SHUFFLE=(2,0,1); FLIP=(-1,1,-1)


class Larger(t.History):
    """Increase exploratory authority only off a supported existing lease."""
    def choose(self,theta,features,gate,stock,safe):
        if features is None or gate<=0. or not np.any(theta):
            self.memory.fill(0.);return stock.copy()
        desired=t.AMP*AMPLIFY*gate*np.tanh(np.sum(theta*features,axis=1))
        self.memory=.57*desired+.43*self.memory
        return np.clip(stock+(t.PROTECT/AMPLIFY if safe else 1.)*self.memory,-.8,.8)


class Feedback(t.Feedback):
    def begin(self):
        super().begin();self.hist=Larger(self.ready)


def seal():
    base=t.checked(); d=cal.checked(); source=_read(t.SOURCE)
    ids={q['release'] for q in d['calibration']};held=base['local_check'].copy()
    for i in (27,21):
        c,r=source['cards'][i],source['rows'][i];a=r['placements']['delivered'][0]
        held.append(dict(index=i,id=c['id'],role='independent transition miss',archived_paid=bool(a['near_landed']),had_touch=bool(a['near_contact'])))
    if ids.intersection(x['id'] for x in held) or len({x['id'] for x in held})!=len(held):raise ValueError('Leaked physical qualification releases')
    p=dict(schema='tt203-signed-public-effect-policy-1',sources={str(x):_hash(x) for x in (cal.PLAN,t.PLAN,t.POLICY,physical.OUT,Path(__file__))},
           held=held,shuffle=SHUFFLE,flips=FLIP,amplify=AMPLIFY,public_gain=PENALTY,
           comparison='One fixed norm-matched update from the three real antithetic directions. Only paired actually observed comparable signed camera responses supply feedback. Both arms are zero initialized. The control permutes/reverses the same public differences. The literal true-payoff-only update is unchanged zero. No native audit statistic, timestamp, trajectory, contact normal, geometry or label enters policy feature or reward calculation. Retain ordinary incoming camera and stock search. Bigger envelope only where a robust plan is not protected, absolute actor bounds unchanged.',
           gate='Six untouched same-offer native forks, two true paid routine/low controls. At least one new actual paid and ordinarily answered formerly unscored input unique to signed progress and no lost prior paid control before independent broad full-law games. Confirm exact legal native continuation and CAD before any teaching. No extra seed, post-outcome tuning or substituted case.')
    if PLAN.exists():raise FileExistsError('Already sealed')
    _write(PLAN,p)


def bound_vectors(grad,sigma,shuffled=False):
    probe=np.asarray(_read(t.PLAN)['directions']); x=np.asarray(grad)
    if shuffled:x=x[np.asarray(SHUFFLE)]*np.asarray(FLIP)
    v=np.tensordot(x,probe,axes=1); length=float(np.linalg.norm(v))
    if length<1.e-8:return np.zeros(t.SHAPE)
    return (.81*sigma*np.sqrt(t.WIDTH))*v/length


def fit():
    p=_read(PLAN); a=_read(cal.OUT); history=_read(physical.OUT); prep=_read(t.OFFLINE)
    if any(_hash(Path(k))!=v for k,v in p['sources'].items()):raise ValueError('Changed sealed action cohort')
    if not a.get('summary',{}).get('opens_real_learning'):raise ValueError('No observable signed training effect')
    episodes={v['case']['id']:v for v in history['practice']};score=[];use=[]
    for i in range(3):
        raw=[]
        for r in a['rows']:
            pair=[r['arms'][s+str(i)] for s in ('p','m')];z=episodes[r['release']]['arms']['zero']
            if any(v['score'] is None for v in pair):continue
            if any(physical.utility(v)<physical.utility(z) for v in pair) and episodes[r['release']]['case']['role']=='paid routine':continue
            # Every term is a recorded public optical effect or a referee paid/answered scalar reward.
            real=physical.utility(pair[0])-physical.utility(pair[1]); dense=pair[0]['score']-pair[1]['score']
            raw.append(real+PENALTY*dense)
            use.append(dict(id=r['release'],dir=i,paid_difference=real,public_difference=dense))
        score.append(float(np.mean(raw)) if raw else 0.)
    zero=np.asarray(_read(t.POLICY)['theta']);observed=bound_vectors(score,prep['sigma']);blind=bound_vectors(score,prep['sigma'],True)
    distinct=not np.array_equal(observed,blind) and np.any(observed)
    result=dict(protocol=_hash(PLAN),optical=_hash(cal.OUT),reward_only=zero.tolist(),signed=observed.tolist(),
                shuffled=blind.tolist(),directions=score,common_observed_pairs=use,opens_native=bool(distinct))
    _write(FIT,result);print('TT203 frozen',score,len(use),distinct,flush=True)


def qualification():
    p=_read(PLAN); f=_read(FIT)
    if f['protocol']!=_hash(PLAN) or not f['opens_native']:raise ValueError('No learned public-score direction')
    out=_read(OUT) if OUT.exists() else dict(protocol=_hash(PLAN),fit=_hash(FIT),rows=[])
    if out['fit']!=_hash(FIT):raise ValueError('Changed fitting weights on an untouched test')
    now=process_time()
    with patch.object(t,'Feedback',Feedback):
        for r in physical.short_cases(t.checked(),p['held'][len(out['rows']):],[(k,np.asarray(f[k])) for k in ('signed','shuffled')]):
            out['rows'].append(r);_write(OUT,out)
    e=[r for r in out['rows'] if r['eligible']];raw=[r['arms'] for r in e]
    novel=[c['case']['id'] for c in e if c['arms']['signed']['answered'] and not c['arms']['zero']['paid'] and not c['arms']['shuffled']['paid']]
    lost=[c['case']['id'] for c in e if c['arms']['zero']['paid'] and not c['arms']['signed']['paid']]
    out.update(complete=len(out['rows'])==len(p['held']),signed_unique_answered=novel,prior_paid_losses=lost,
               learned_reward={k:sum(physical.utility(r[k]) for r in raw) for k in ('zero','signed','shuffled')},
               cpu_s=process_time()-now,qualifies_for_full=bool(novel and not lost and len(e)==len(p['held'])))
    _write(OUT,out);print('TT203 learn',len(e),novel,lost,out['learned_reward'],out['qualifies_for_full'],flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('stage',choices=('seal','fit','qualification'));globals()[p.parse_args().stage]()

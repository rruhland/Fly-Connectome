"""Train one real current-action pupil from the weighted wider practice bank."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt558_physical_collection as C, tt553_preference_fit as F, tt553_direct_development as D
from . import tt546_install as camera, tt558_reservation_receipt as cr
from .tt4_transfer_trial import _hash,_read,_write

G=C.G;R=G.R;S=R.S
ROOT=G.ROOT;PLAN=ROOT/'direct-protocol.json'
MODEL=ROOT/'direct-bank.json.gz';ASSESS=ROOT/'matched-results.json'


def seal():
    with patch.object(G,'seal',cr.verify):
        source=C.seal()
    paths=[Path(__file__),G.PLAN,G.FRAME,C.PLAN,D.PLAN,D.OUT,F.TRAIN,Path(F.__file__),cr.OUT,Path(cr.__file__),
           *[R.role_path(r,'half') for r in R.seal()['assignments']]]
    d=dict(pins={str(f):_hash(f) for f in paths},practice=source['assignments_sha256'] if 'assignments_sha256' in source else _hash(G.PLAN),
           terms='Keep both original TT553 cue and current-action metrics, radii, shrink and minimum two witnessed positive '
                 'source rule. One physical practice record per release. Normalize approach vote weights to the actual '
                 'paid/fault × width shares in the eligible stock archive frame. For paid population use deterministic '
                 'inverse inclusion weights on the designated probability sample capped at three times the median; '
                 'secondary rim data get fixed 15% within each available paid stratum. Locally comparable physical losses '
                 'and ties teach zero; no response or no fitted alternative is not a zero. Format movement as actual '
                 'public instantaneous teacher-minus-stock issued rates at reached states, not a memorized command or '
                 'desired reference. Never adjust the original strength thresholds after tests.',
           held='Separate model from every protected release. Reuse all 16 original TT553 comparison releases in original '
                'order, preserving matched native incoming and original stock prefix; only measurement harness forces '
                'unchanged stock on the next receive. Original release-held pupil results are immutable. Report absent '
                'public onsets, gate undercoverage, negligible actuator change, changed fault, and paid loss separately.',
           advance='Only consider a separate never previously played whole game panel if matched native pupil earns at '
                'least three new current legal plus physically powered returns, including one additional lateral '
                'save not earned by the old pupil, and worsens at most one originally paid current/next control.')
    if PLAN.exists() and _read(PLAN)!=d:raise ValueError('Changed broad fit protocol')
    _write(PLAN,d);return d


def shaped(v):
    return v['actual'] or dict(legal=False,powered=False,won=False,next_legal=None)


def pick(row,branches):
    options=row['options']
    admitted=[r for r,v in options.items() if v['delta'] is not None]
    winners=[r for r in admitted if options[r]['delta']>0.]
    if not admitted:return None,None
    if not winners:
        return None,0.
    top=max(options[r]['delta'] for r in winners)
    keep=[r for r in winners if options[r]['delta']==top]
    if all(shaped(options[r])['powered'] and shaped(options[r])['next_legal'] is not None for r in keep):
        if any(shaped(options[r])['next_legal'] for r in keep):
            keep=[r for r in keep if shaped(options[r])['next_legal']]
    chosen=min(keep,key=lambda r:F.effort(branches[r]))
    return chosen,top


def read_lessons(practical):
    out=[]
    for row in practical['rows']:
        case=row['case'];options=row['options']
        branches={r:C.read_branch(case,r) for r in options}
        chosen,value=pick(row,branches)
        if value is None:continue
        b=branches[chosen or 'half'];cut=b['cut']
        if cut is None:raise ValueError('Comparative realized action without public anchor')
        samples=[dict(feature=r['feature'],delta=F.motor_delta(r)[:5].tolist()) for r in b['public_issued']
                 if r['inward']] if chosen else []
        if chosen and not samples:raise ValueError('Preferred physical change has no observed current actions')
        out.append(dict(id=case['id'],leg=case['leg'],width=case['width'],depth=case['depth'],
                        paid=case['paid'],stratum=case['stratum'],
                        inverse_p=1./case['inclusion_given_available'],anchor=cut['key'],
                        chosen=chosen,value=value,samples=samples,
                        first_delta=samples[0]['delta'] if samples else [0.]*5,
                        actual_largest_loss=min((r['delta'] for r in options.values() if r['delta'] is not None),default=0.)))
    return out


def weights(bank,frame):
    N=Counter((r['width'],r['paid']) for r in frame if r['visible_later_limit'])
    weights=np.zeros(len(bank));k=float(len(bank))
    def distribute(index,amount):
        w=np.asarray([bank[i]['inverse_p'] for i in index])
        w=np.minimum(w,3.*np.median(w));weights[index]+=amount*w/w.sum()
    for lane in ('compact','lateral'):
        for paid in (True,False):
            ids=[i for i,x in enumerate(bank) if (x['width'],x['paid'])==(lane,paid)]
            if not ids:continue
            share=k*N[(lane,paid)]/sum(N.values())
            if paid:
                ordinary=[i for i in ids if bank[i]['stratum'].endswith('/ordinary-paid')]
                edge=[i for i in ids if i not in ordinary]
                if ordinary and edge:
                    distribute(ordinary,.85*share);distribute(edge,.15*share)
                    continue
            distribute(ids,share)
    if not np.isfinite(weights).all() or np.any(weights<=0):
        raise ValueError('Invalid calibration weights')
    return weights


class Balanced(F.Preference):
    def __init__(self,lessons):
        super().__init__(lessons)
        self.design=np.asarray([r['weight'] for r in lessons])
        self.diag=[]

    def gate(self,key):
        d=np.sqrt(np.mean(((self.anchor-key)*F.ANCESTOR)**2,axis=1))
        ok=d<F.SUPPORT
        w=np.exp(-.5*(d/F.SIGMA)**2)*ok*self.design
        p=self.val>0.
        n=int(np.sum(ok&p));productive=float(w[p].sum());rest=float(w[~p].sum())
        yes=bool(n>=2 and productive>1.05+rest)
        self.diag.append(dict(positive_releases=n,positive_weight=productive,zero_weight=rest,
                              nearest=float(np.min(d)),enabled=yes))
        return w if yes else None


class Player(F.Player):
    def __init__(self,role='learned',checkpoint=None):
        c=_read(MODEL) if checkpoint is None else checkpoint
        super().__init__(role,c)
        if role=='learned':self.performance=Balanced(c['lessons'])
        self.support_cues=[]

    def command(self,x,q,ref,stride,lo,hi):
        t=self.t;n=len(self.performance.diag) if self.performance else 0
        u=super().command(x,q,ref,stride,lo,hi)
        if self.performance is not None and len(self.performance.diag)!=n:
            self.support_cues.append(dict(t=t,**self.performance.diag[-1]))
        return u


def fit():
    seal();a=_read(C.RESULT)
    if not a['complete'] or a['collection_sha256']!=_hash(C.PLAN):
        raise ValueError('Need all factual practice before fitting')
    b=read_lessons(a)
    if not b:
        raise ValueError('No usable signed experience')
    for r,w in zip(b,weights(b,_read(G.FRAME)['rows']),strict=True):
        r['weight']=float(w)
    excluded=set(cr.verify()['exclusions']);old={c['id'] for c in R.seal()['assignments']}
    if old.intersection(r['id'] for r in b) or excluded.intersection(r['id'] for r in b):
        raise ValueError('A held release entered training')
    _write(MODEL,dict(protocol_sha256=_hash(PLAN),collection_sha256=_hash(C.RESULT),lessons=b))
    print('TT558 lessons',Counter((x['width'],x['depth'],x['value']>0) for x in b),flush=True)


def case_file(i):return ROOT/f'reused-held-{i:02d}.json.gz'


def held_case(c,cut,d,roi):
    made=[]
    def build(role,checkpoint):
        a=Player(role,checkpoint);made.append(a);return a
    with patch.object(D.F,'Player',build), camera.installed(enabled=roi):
        a=D.point(c,cut,d)
    if len(made)!=1:raise ValueError('Expected one frozen direct controller')
    x=made[0];after=[q for q in x.support_cues if q['t']>=cut['t']]
    available=[q for q in x.onsets if q['t']>=cut['t']]
    a.update(gate_at_exact_cut=next((q for q in after if q['t']==cut['t']),None),
        public_cues_after_cut=after,available_direct_commands=available,roi=roi)
    return a


def held(core):
    seal();m=_read(MODEL)
    if m['protocol_sha256']!=_hash(PLAN) or m['collection_sha256']!=_hash(C.RESULT):
        raise ValueError('Different frozen broad sample')
    S.C.worker([core]);p=R.seal();original=_read(D.OUT);results=[]
    for c,old in zip(p['assignments'],original['rows'],strict=True):
        f=case_file(c['index'])
        cut=_read(R.role_path(c,'half'))['cut']
        if f.exists():
            a=_read(f)
            if (a['model_sha256'],a['tt558_plan'])!=(_hash(MODEL),_hash(PLAN)):
                raise ValueError('Different resumed held test')
        else:
            a=held_case(c,cut,m,_read(C.SENTINEL)['advance'])
            a.update(tt558_plan=_hash(PLAN),model_sha256=_hash(MODEL));_write(f,a)
        control=a['original'];graded=a['graded'];delta=a['compared']
        returned=bool(graded['legal'] and graded['powered'])
        opportunity=next(r for r in _read(R.RESULT)['rows'] if r['id']==c['id'])
        motion=a['material_changed']
        gate=a['gate_at_exact_cut']
        reason=('no-public-onset' if gate is None else 'unsupported-gate' if not gate['enabled']
                else 'issued-no-material-change' if not motion else 'changed-but-fault' if not graded['legal'] else 'actual-legal')
        base=G.point(c['source'])
        depth='deep' if base['placements']['delivered'][c['leg']]['near_bounce']['location'][1]<G.DEEP else 'short'
        results.append(dict(id=c['id'],leg=c['leg'],lane=c['width'],depth=depth,why=reason,
                      stock=control,graded=graded,delta=delta,old_delta=old['compared'],changed=motion,
                      actual_current_save=delta==1 and returned,
                      available_coached_save=any(x is not None and x==1 for x in opportunity['value'].values()),
                      bank_used_for_next_receive=False))
        print('TT558 reused held',c['id'],c['leg'],c['width'],old['compared'],delta,motion,reason,flush=True)
    saves=[r for r in results if r['actual_current_save']]
    harms=[r for r in results if r['stock']['legal'] and r['delta'] is not None and r['delta']<0.]
    test=dict(at_least_three=len(saves)>=3,additional_lateral=any(r['lane']=='lateral' and r['old_delta']!=1 for r in saves),
              protects_paid=len(harms)<=1)
    _write(ASSESS,dict(protocol_sha256=_hash(PLAN),model_sha256=_hash(MODEL),rows=results,
                       gate=test,advance=all(test.values())))
    print('TT558',test,flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('stage',choices=('seal','fit','held'))
    p.add_argument('--core',type=int,default=1);a=p.parse_args()
    if a.stage=='held':held(a.core)
    else:globals()[a.stage]()

"""Confirm a local prediction-error update without replacing the archived policy."""
from argparse import ArgumentParser
from collections import Counter
from multiprocessing import Value
from pathlib import Path

import numpy as np

from . import tt435_sequential_effects as t, tt435_archive_control as static
from . import tt435_effect_report as report, tt435_encoder_compat as compat
from .tt4_transfer_trial import _hash,_read,_write

ROOT=t.ROOT/'confirmation'
PLAN=ROOT/'protocol.json'
ROLES=('warm','archive','pooled','cold','frozen')
B=t.B.reshape(5,40)
PROJECT=B.T/np.sum(B**2,axis=1)


def source(role):
    return t.ROOT/f'course-{role}.json.gz'


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(k))!=v for k,v in p['pins'].items()):raise ValueError('Changed frozen confirmation policy or experience')
        return p
    d=static.confirm()
    p=dict(schema='tt435-sparse-prediction-error-confirmation',assessment=d['assessment'],shots=d['shots'],
           source='All canonical actual signed pairs from the completed sixteen chronological acquired practice points, '
                  'separately in cold and warm. Replay fitting only, no new exploration or update on these assessment starts.',
           rules='Warm keeps the original independent archive effect predictor, protects its commands where new signed evidence '
                 'has weak local weight, and changes one present bounded joint command map using a local ridge prediction-error estimate. '
                 'Cold uses the same error update with no prior. Compare each to unchanged TT411, to the archived action model alone '
                 'and to the earlier pooled archive-plus-course fit. Measured optical height remains separately masked and secondary '
                 'to official actual return and an actual powered answer. No model choose, actuation threshold tune or case router '
                 'on any of the 24 frozen teacher-free pairs.',
           primary='Warm innovation relative to archive alone and to previously pooled carried; also report cold and unchanged. '
                   'Keep all native failures. Report actual activated cue counts, strict paired losses and nonpaying marginal '
                   'activations separately rather than describing all visible alterations as gains.',
           pins={str(k):_hash(k) for k in (Path(__file__),t.PLAN,t.ARCHIVE,static.CONFIRM,source('carried'),source('cold'),
                                         t.ROOT/'checkpoint-carried.json.gz',t.ROOT/'archive-control-results.json',
                                         Path(t.__file__),Path(compat.__file__))})
    ROOT.mkdir(parents=True,exist_ok=True);_write(PLAN,p);return p


def regress(a,w,y,ridge):
    return np.linalg.solve(a.T@(w[:,None]*a)+ridge*np.eye(a.shape[1]),a.T@(w*y))


def pay(r):
    return float(r['paid']+.7*r['answer'])


def target(e):
    u,v=e['plus'],e['minus']
    h=[z['departure'][0] for z in (u,v)]
    return .5*(pay(u)-pay(v)),float('nan') if any(y is None for y in h) else .5*(h[0]-h[1])


class Innovation:
    """One public per-receive residual on a preserved independent action prior."""
    def __init__(self, archive, historic_body, new, new_body):
        self.prior=compat.Compatible(archive,historic_body)
        self.k=np.asarray([r['key'] for r in new])
        self.u=np.asarray([np.asarray(r['dw'])@PROJECT for r in new])
        self.delta=[]
        self.body=compat.Compatible([],historic_body+new_body)
        for r in new:
            y,z=target(r)
            py,pz=self.expected_archive(r)
            self.delta.append([y-py,z-pz])
        self.delta=np.asarray(self.delta)

    def expected_archive(self,e):
        a=self.prior
        if not len(a.k):return 0.,0.
        q=np.asarray(e['key']);w=np.exp(-.26*np.sum((a.k-q)**2,axis=1));u=np.asarray(e['dw'])/.22
        dy=.5*(a.pay[:,0]-a.pay[:,1]);y=float(u@regress(a.w,w,dy,.95))
        z=a.o[:,:,0];m=np.isfinite(z).all(1)
        h=float(u@regress(a.w[m],w[m],.5*(z[m,0]-z[m,1]),.95)) if m.any() else 0.
        return y,h

    def act(self,k,q,base=None,rails=None):
        a,tele=self.prior.act(k,q,base,rails)
        if not len(self.delta):return a,dict(**tele,innovation_norm=0.,innovation_weight=0.)
        d=np.linalg.norm(self.k-k,axis=1)
        l=np.exp(-.5*(d/.96)**2)*t.start.smooth((2.4-d)/.75)
        weight=float(l.sum())
        adjust=regress(self.u,l,self.delta[:,0],.16)
        m=np.isfinite(self.delta[:,1])
        if np.any(m):
            eff=regress(self.u[m],l[m],np.clip(self.delta[m,1]/.20,-1.,1.),.16)
            adjust+=.14*eff
        b=self.body
        R=np.eye(5)
        if len(b.bk):
            u=np.exp(-.2*np.sum((b.bk-q)**2,axis=1))
            mm=np.linalg.solve(b.du.T@(u[:,None]*b.du)+.025*np.eye(5),b.du.T@(u[:,None]*b.dy))
            R+=.22*(mm@mm.T)/(.045**2)
        out=np.clip(.47*(weight/(1.10+weight))*np.linalg.solve(R,adjust),-.29,.29)
        z=np.clip(a+out,-.64,.64)
        if base is not None:
            lo,hi=rails
            avail=np.where(z>=0.,hi-base,base-lo)
            z=np.sign(z)*np.minimum(abs(z),np.clip(avail/.76,0.,.64))
        return z,dict(**tele,innovation_norm=float(np.linalg.norm(z-a)),innovation_weight=weight,
                      new_optical_weight=float(l[m].sum()))


def actor(role):
    prior=t.initial()
    if role=='frozen':return None
    if role=='archive':return t.Effect(prior['outcome'],prior['body'])
    if role=='pooled':
        old=_read(t.ROOT/'checkpoint-carried.json.gz')
        return compat.Compatible(old['outcome'],old['body'])
    course=_read(source('carried' if role=='warm' else 'cold'))['rows']
    new=[r for q in course for r in q['new']['outcome']]
    b=[r for q in course for r in q['new']['body']]
    return Innovation(prior['outcome'] if role=='warm' else [],prior['body'] if role=='warm' else [],new,b)


def play(role,core):
    p=seal();f=ROOT/f'{role}.json.gz'
    out=_read(f) if f.exists() else dict(protocol=_hash(PLAN),role=role,rows=[])
    if out['protocol']!=_hash(PLAN) or out['role']!=role or [r['id'] for r in out['rows']]!=[q['id'] for q in p['assessment'][:len(out['rows'])]]:
        raise ValueError('Refuse unmatched held continuation')
    model=actor(role)
    t.t.world_init([core],Value('i',0));world=t.t.WORLD
    for c in p['assessment'][len(out['rows']):]:
        r,_=t.actual_game(world,c,p['shots'][str(c['id'])],model,False)
        r['new']=dict(outcome=[],body=[],actual_signed_probes=[])
        out['rows'].append(r);_write(f,out)
        print('TT435 confirmation',role,c['index']+1,c['id'],r['own'],r['far'],r['paid_power'],flush=True)
    return out


def summarize():
    p=seal();S={};raw={}
    follows=dict(warm=('archive','pooled','frozen','cold'),pooled=('archive','frozen'),cold=('frozen',),archive=('frozen',))
    for r in ROLES:
        f=ROOT/f'{r}.json.gz';d=_read(f)
        if d['protocol']!=_hash(PLAN) or [z['id'] for z in d['rows']]!=[c['id'] for c in p['assessment']]:
            raise ValueError('All frozen paired claims require the complete actual cohort')
        rows=d['rows'];raw[r]=rows
        S[r]=dict(physical=report.contacts(rows),tape_sha256=_hash(f))
        k=Counter()
        for x in rows:
            o={v['leg']:v for v in x['placements']['delivered']}
            for b in x['decisions']:
                if b['support'].get('innovation_norm',0.)<=.01:continue
                i=b['clock']*t.MP.DT
                since=sum(e['kind']=='legal_return' and e['side']==1 and e['time']<=i for e in x['events'])-1
                v=o.get(since)
                k['innovation_nonzero']+=1
                if not v:k['separate_no_actual_offer']+=1;continue
                k['on_actual_offer']+=1
                k['innovated_and_paid']+=v['near_landed']
                k['innovated_and_answered']+=v['near_landed'] and since+1 in o
                k['innovated_but_unpaid']+=not v['near_landed']
        S[r]['observed_activation']=dict(k)
    contrasts={}
    for r,k in follows.items():
        for v in k:
            pref=report.pair(raw[v],raw[r])
            p0={x['id']:x for x in raw[r]}
            cases=[]
            for rr in pref['rows']:
                x=p0[rr['id']]
                y={z['leg']:z for z in x['placements']['delivered']}
                # Count hard causal false positives separately from unexpected misses on
                # different subsequent actual input. Nothing is edited by this audit.
                for e in rr['same_receipts']:
                    j=e['leg']
                    if e['paid']!=[True,False]:continue
                    b=y[j]
                    def eligible(a):
                        c=a['clock']
                        n=sum(e['kind']=='legal_return' and e['side']==1 and e['time']<=c*t.MP.DT for e in x['events'])-1
                        return b['far_contact']['step']<=c and n==j and a['support'].get('innovation_norm',0.)>.01
                    first=next((a['clock'] for a in x['decisions'] if eligible(a)),None)
                    cases.append(dict(id=x['id'],leg=j,innovation_activated_clock=first))
            contrasts[r+'_vs_'+v]=dict(**pref,strict_previously_paid_losses=cases)
    out=dict(assessment_sha256=_hash(PLAN),native=S,paired=contrasts)
    _write(ROOT/'results.json',out)
    for k,v in S.items():print('TT435 confirmation',k,v['physical']['median'],v['physical']['counts'],v['observed_activation'],flush=True)
    return out


if __name__=='__main__':
    a=ArgumentParser(description=__doc__);a.add_argument('run',choices=('seal','report',*ROLES))
    a.add_argument('--core',type=int,default=2);q=a.parse_args()
    if q.run=='seal':seal()
    elif q.run=='report':summarize()
    else:play(q.run,q.core)

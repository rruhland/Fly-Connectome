"""One admitted historical physical triplet for nearest versus compositional attained transport."""
from argparse import ArgumentParser
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt312_public_low_overlap as pre, tt287_ordinary_cell_learning as ref
from .tt19_view_full_game import digest_json
from .tt258_matched_receives import arrival
from .tt4_transfer_trial import _hash, _read, _write

ROOT=pre.ROOT
PLAN=ROOT/'issued-protocol.json'
RESULT=ROOT/'played-results.json'
SOURCE=Path('artifacts/tt307_carried_transfer/live.json.gz')
ROLES=('stock','nearest','composed')
DT=pre.DT


def checked():
    p=_read(PLAN)
    if any(_hash(Path(k))!=h for k,h in p['inputs'].items()):
        raise ValueError('Physical target, sealed input, or transfer code changed')
    return p


def seal():
    if PLAN.exists():
        return checked()
    original=pre.checked(); x=_read(pre.RESULT)
    admitted=[k for k in x['targets'] if k['earliest_pass']]
    if len(admitted)!=1 or admitted[0]['target']!=['tt307/after',12799,2]:
        raise ValueError('Only the actual preflight-permitted target can be issued')
    v=admitted[0]; s,i,leg=v['target']; path=pre.SOURCES[s]
    base=_read(path); c,r=pre.point(base,i)
    anchors=v['earliest_pass']['gated_by_release']
    shots={q['id']:q for q in original['cases']}
    if r['memory']['before']!=_read(SOURCE)['rows'][-1]['memory']['after']:
        raise ValueError('Stock endpoint does not have identical earned entrance memory')
    p=dict(schema='tt312-bounded-actual-attained-movement-1',assessment=[c],case=v['target'],shot=r['shot'],cap=base['cap'],
           exact_arrival=arrival(r['events'],r['placements']['delivered'][leg]),
           support=anchors,source=r['memory']['before'],
           inputs={str(f):_hash(f) for f in (pre.PLAN,pre.RESULT,Path(__file__),*pre.SOURCES.values(),SOURCE,ref.weights(SOURCE),
                  *[Path(q['reused_public']) if q['reused_public'] else ROOT/(pre.key(q)+'.json.gz') for q in original['cases']])},
           scope='Stock plus one nearest and one combined program on the single admitted historical receipt. Each '
                 'complete point uses the same real TT307 frozen entrance, launch and opponent streams. The '
                 'experimental authority is enabled at the nominated count of ordinary public own rewards, not by '
                 'a native contact timing flag. Recognition uses only a current and preceding causal two-camera '
                 'forecast, acquired encoder state and issued reference. Continue each point naturally after the lease.',
           method='Nearest selects one own previously answered low trajectory with minimum support norm. Composition '
                  'uses matched release-distinct own trajectories with fixed positive weights 1/(.15+d^2). '
                  'Match the same live cue and only initiate at or later than the shortest supported public anchor '
                  'lead. Match the relative attained encoder and reference path in normalized predicted time-to-depth '
                  'and use the same bounded encoder displacement feedback in both. No nominal legality veto, new '
                  'memory writes, prescribed face target, per-role duration, or exact-ball retries.',
           pass_target='An independently replayed paid reversal on the native-identical assigned ball, followed by an '
                       'actual powered far response. Terminal table winners retain a real score, never claimed as an '
                       'answered rescue. If neither alternative offers a true answered rescue, seal no held triplets.')
    _write(PLAN,p);return p


def bank(p,stride,lo,hi):
    chosen=[]; spec={pre.spec(v):v for v in pre.checked()['cases']}
    for q in p['support']:
        key=tuple(q['spec']); k=spec[key]; d=_read(pre.SOURCES[key[0]]);_,r=pre.point(d,key[1]);
        data=pre.read_public(k,r); enc=np.asarray(data['encoder_blade'])[:,1:6]
        refs=pre.ref_tape(r,d['ready'],stride,lo,hi)[:,:5]; a=q['cue']['t']; eta=q['cue']['forecast'][-1]
        n=int(np.ceil(eta/DT))+4
        if min(len(enc),len(refs))<=a+n:
            raise ValueError('Not enough lawful achieved action support through the optical appointment')
        chosen.append(dict(spec=key,cue=q['cue'],q=enc[a:a+n+1]-enc[a],refs=refs[a:a+n+1]-refs[a],eta=eta))
    return chosen


class Mover:
    def __init__(self,a,rig,support,role,prior_own):
        self.flight=pre.BallFlight(a);self.rig=rig;self.source=support;self.role=role;self.ordinal=prior_own
        self.read=False;self.own=0;self.raw=[];self.detector=None
        self.past={};self.enc={};self.start=None;self.executed=[];self.expired=False;self.details=[];self.cpu=0.

    def rewards(self,info):
        for j in info['events']:
            if j['kind']!='legal_return':
                continue
            if j['side']==-1:
                self.read=True
            elif self.read:
                self.own+=1

    def step(self,t,eye,x,q,ref0,stock,bounced):
        sec=process_time()
        if self.detector is None:
            self.detector=eye.tracker.detector
            def tap(im,prior):
                v=self.detector(im,prior)
                self.raw.append(None if v is None else dict(center=v.center.tolist(),clipped=v.clipped))
                return v
            eye.tracker.detector=tap
        self.enc[t]=q[:5].copy()
        ximg,repro=pre.optic.stereo_selected(self.raw,self.rig) if len(self.raw)==2 else (None,None)
        self.raw.clear()
        if self.start is None and self.read and self.own==self.ordinal and self.role!='stock':
            fresh=t%2==0 and ximg is not None and repro<=1.8 and x is not None and -.99<x[1]<.48 and x[4]<-1.05
            if fresh and eye.latest is not None and abs(eye.latest.time-t*DT)<=.002:
                h=pre.find_crossing(self.flight,np.asarray(x),bounced)
                if h is not None:
                    self.past[t]=h; old=self.past.get(t-2)
                    if (old is not None and pre.LEAD[0]<=h[-1]<=pre.LEAD[1] and .245<h[0]<.465 and .900<h[1]<1.049
                            and np.max(abs((h-np.r_[old[:-1],old[-1]-2*DT])/pre.COH))<=1. and t-2 in self.enc):
                        motion=dict(forecast=h,q=q[:5],qd=(q[:5]-self.enc[t-2])/(2*DT),lag=ref0[:5]-q[:5])
                        support=[]
                        for donor in self.source:
                            n,b=pre.compare_cue(motion,donor['cue']);k=max(n,*b)
                            if k<=1.:
                                support.append((k,donor))
                        admissible=len(support)>=3 and h[-1]<=min(d['eta'] for _,d in support)
                        self.details.append(dict(tick=t,forecast=h.tolist(),local_groups=[list(d['spec']) for _,d in support],
                                                 enough_support=bool(admissible),lag=motion['lag'].tolist()))
                        if admissible:
                            support.sort(key=lambda x:x[0]); picked=support if self.role=='composed' else support[:1]
                            weights=np.array([1./(.15+d**2) for d,_ in picked]);weights/=weights.sum()
                            self.start=dict(t=t,eta=float(h[-1]),q=q[:5].copy(),reference=ref0[:5].copy(),
                                            support=[a for _,a in picked],weights=weights)
        out=stock
        if self.start and not self.expired:
            s=self.start; lead=t-s['t']; elapsed=lead*DT
            # Stop at the same public deadline and act no further on a later receive.
            if (elapsed>s['eta']+2*DT or (elapsed>=.090 and ximg is not None and x is not None and x[4]>.85)):
                self.expired=True
            else:
                def displacement(d,k):
                    tau=min(len(d[k])-1., elapsed*d['eta']/max(s['eta'],.14)/DT)
                    j=int(tau);f=tau-j
                    return (1-f)*d[k][j]+f*d[k][min(j+1,len(d[k])-1)]
                target_q=s['q']+sum(w*displacement(d,'q') for w,d in zip(s['weights'],s['support'],strict=True))
                wanted=s['reference']+sum(w*displacement(d,'refs') for w,d in zip(s['weights'],s['support'],strict=True))
                desired=wanted+np.clip(.50*(target_q-q[:5]),-.085,.085)
                self.executed.append(dict(tick=t,q=q[:5].tolist(),ref=ref0[:5].tolist(),predicted_relative_q=target_q.tolist(),
                                          desired=desired.tolist(),ordinary=np.asarray(stock)[:5].tolist()))
                out=np.r_[desired,np.asarray(stock)[5]]
        if t-3 in self.enc:
            del self.enc[t-3]
        if t-3 in self.past:
            del self.past[t-3]
        self.cpu+=process_time()-sec
        return out


def run(role):
    p=checked();out=ROOT/('played-'+role+'.json.gz'); real=ref.MP.play
    def measured(f):
        if Path(f)!=ref.FEEDS:
            raise ValueError('Wrong pinned measured source')
        return {p['assessment'][0]['id']:p['shot']}
    def instrument(*a,**kw):
        arena,rig,stride,lo,hi,player=(a[i] for i in (0,2,3,4,5,10)); step=player.step; exchange=arena.exchange
        runner=Mover(arena,rig,bank(p,stride,lo,hi),role,p['case'][-1]);
        def action(t,eye,x,q,ref0,raw):
            wanted=step(t,eye,x,q,ref0,raw)
            return runner.step(t,eye,x,q,ref0,wanted,player.engine.bounced)
        def advance(*args,**kwargs):
            z=exchange(*args,**kwargs);runner.rewards(z[-1]);return z
        with patch.object(player,'step',action),patch.object(arena,'exchange',advance):
            r=real(*a,**kw)
        changed=[]
        for v in runner.executed:
            j=v['tick']; control=np.asarray(r['actions'][j][:5]); reference=np.asarray(v['ref'])
            def clip(x):return np.clip((np.clip(x,lo[:5],hi[:5])-reference)/stride[:5],-.8,.8)
            if not np.array_equal(clip(v['desired']),control):
                raise ValueError('Expected ordinary clipped rail disagrees with issued motion')
            if not np.array_equal(clip(v['ordinary']),control):
                changed.append(j)
        sess=runner.start
        r['tt312']=dict(role=role,start=None if sess is None else dict(t=sess['t'],eta=sess['eta'],
                        weights=sess['weights'].tolist(),source=[list(w['spec']) for w in sess['support']]),
                        actual_local_changes=changed,encounter_search=runner.details,issued=runner.executed,cpu_s=runner.cpu)
        return r
    with patch.object(ref.MP,'play',instrument),patch.object(ref.MP,'measured_launches',measured),patch.object(ref,'checked',lambda:p):
        ref.evaluate(role='attained-'+role,plan=PLAN,path=out,source=SOURCE,draw_count=1)


def report():
    p=checked();s,i,leg=p['case']; orig=pre._read(pre.SOURCES[s]);_,prior=pre.point(orig,i)
    clips={}; proof={}; gains=[]
    for role in ROLES:
        d=_read(ROOT/f'played-{role}.json.gz');r=d['rows'][0];f=r['tt312']; o=r['placements']['delivered'][leg]
        if (arrival(r['events'],o)!=p['exact_arrival'] or r['memory']['before']!=p['source']
                or r['memory']['after']!=p['source']):
            raise ValueError('Did not preserve the admitted observed arrival or frozen memory')
        first=next((k for k,(a,b) in enumerate(zip(r['actions'],prior['actions'])) if a!=b),None)
        if role=='stock' and (first is not None or digest_json(r['events'])!=digest_json(prior['events'])):
            raise ValueError('Archived source policy does not reproduce stock')
        if role!='stock' and first is not None and (not f['actual_local_changes'] or first!=f['actual_local_changes'][0]
             or [e for e in r['events'] if e['time']<=first*DT]!=[e for e in prior['events'] if e['time']<=first*DT]):
            raise ValueError('Unexpected physical prefix change')
        dep=next((x for x in r['events'] if o['near_contact'] and x['kind']=='separation'
                  and x.get('collider')=='learner_racket' and x['time']>=o['near_contact']['time']),None)
        clips[role]=dict(own=r['score']['learner'],far=r['score']['opponent'],first_changed_tick=first,
                         paid=o['near_landed'],touched=o['near_contact'],depart=dep,
                         answered=bool(o['near_landed'] and len(r['placements']['delivered'])>leg+1),
                         tape=_hash(ROOT/f'played-{role}.json.gz'),support=f['start'],wall_s=r['tt243']['wall_s'],
                         cpu_s=r['runtime_cpu_s'],native_s=r['tt243']['native_game_s'])
        if clips[role]['answered'] and first is not None:
            gains.append(role)
        datum=ref.fresh.replay_record(role,d,r)
        datum['score']={k:datum['score'][k] for k in ('learner','opponent')}
        if datum['clearance']['penetration_samples']:
            raise ValueError('Verified physical branch has penetration')
        proof[role]=datum
    _write(RESULT,dict(plan_sha256=_hash(PLAN),target=p['case'],clips=clips,independent_native=proof,
                       answered_exact_gain=gains,open_independent_full_games=bool(gains)))
    print('TT312 exact physical triplet', {r:(x['own'],x['far'],x['paid'],x['answered'],x['first_changed_tick']) for r,x in clips.items()},flush=True)


if __name__=='__main__':
    q=ArgumentParser(description=__doc__);q.add_argument('stage',choices=('seal',*ROLES,'report')); z=q.parse_args().stage
    if z=='seal':seal()
    elif z=='report':report()
    else:run(z)

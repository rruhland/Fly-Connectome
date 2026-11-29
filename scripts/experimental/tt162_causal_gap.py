"""Identify short physically issued motor-to-contact-gap effects without stroke imitation."""

import argparse
from copy import deepcopy
from pathlib import Path
from time import process_time

import numpy as np

from . import tt111_continual_retention as prior
from .tt4_transfer_trial import _hash,_read,_write
from .tt19_view_full_game import digest_json
from .tt29_rally_physics import BladeIK
from .tt39_opportunity_map import projected_height
from .tt44_paired_credit import State
from .tt54_training_speedups import enabled

ROOT=Path('artifacts/tt162_causal_gap')
PLAN=ROOT/'protocol.json'
PRACTICE=ROOT/'practice.json.gz'
FIT=ROOT/'identified-response.json'
SOURCE=prior.ROOT/'live.json.gz'
COURSE,SEASON=prior.course,prior.season
MP=COURSE.mpc
AMP=.14
DT=MP.DT
EARLY=-.63
LATE=-.93
# Four real reach axes. Wrist roll is available to the original stroke but
# deliberately omitted from this position-only actuator identification.
AXES=np.eye(5)[:4]


def cases():
    a=_read(SOURCE); rows=[]
    for i,(c,r) in enumerate(zip(a['cards'],a['rows'],strict=True)):
        for o in r['placements']['delivered']:
            line=o['receive_line']
            if o['near_landed'] or not o['near_bounce'] or line is None:continue
            h=projected_height(line)
            p,v=line['xyz'],line['velocity']; t=(-1.53-p[1])/(.98*v[1]); deep=p[0]+t*v[0]
            if not (.965<=h<=1.105 and .095<=abs(deep)<=.320):continue
            rows.append(dict(id=c['id'],index=i,leg=o['leg'],x_m=deep,height_m=h,
                             touched=o['near_contact'] is not None,side='right' if deep>0 else 'left'))
    return rows


def seal():
    if PLAN.exists():raise FileExistsError('TT162 cases already fixed')
    pool=cases(); rng=np.random.default_rng(16213511)
    used=set(); train=[]; held=[]
    for touched in (False,True):
        for side in ('left','right'):
            rows=[r for r in pool if r['side']==side and r['touched']==touched and r['id'] not in used]
            # Cap prefix length without looking at the outcome of a changed stroke.
            rows=[r for r in rows if r['leg']<=(9 if not touched and side=='left' else 5)]
            permutation=rng.permutation(len(rows))
            n=2 if not touched else 1
            if len(rows)<2*n:raise ValueError('Need independent wing/transition miss contexts')
            dev=[rows[k] for k in permutation[:n]]; test=[rows[k] for k in permutation[n:2*n]]
            train+=dev;held+=test;used.update(r['id'] for r in dev+test)
    src=[SOURCE,COURSE.OPTIC,MP.BANK,COURSE.PRACTICE,SEASON.fresh.RISK,Path(__file__)]
    _write(PLAN,dict(schema='tt162-measured-precontact-causal-gap-1',train=train,held=held,
        hashes={str(p):_hash(p) for p in src if p!=Path(__file__)},
        perturbation=dict(amplitude_rad=AMP,axes=AXES.tolist(),phase_range_m=[LATE,EARLY],
                          clock='first public inbound rising stereo after the measured far separation marked by the evaluator',
                          output='Difference of later genuine encoder blade poses and causal RGB centers at a shared fixed precontact horizon.'),
        scope='Six actual wing/transition terminal misses for practice, six release-disjoint actual terminal misses for held intervention. Original centered stock, no change to opponent, output scorer, signed rate, collision or motor envelope. The designs contain touched and untouched, left and right. The held actor never reuses prerecorded motor suffixes or donor swings.',
        gate='Require release-held signed direction of physical blade displacement before testing a genuine intervention. The larger continuation is not authorized without at least one native same-ball new contact and a powered legal return. False virtual contacts do not count.'))
    print('TT162 plan',[(s,[r['id'] for r in x]) for s,x in [('train',train),('held',held)]],flush=True)


def checked():
    p=_read(PLAN)
    if any(_hash(Path(f))!=d for f,d in p['hashes'].items()):raise ValueError('Pinned source physical tapes changed')
    return p


def admit(x):
    return x is not None and LATE<x[1]<=EARLY and x[4]<-1.3 and x[5]>.55 and x[2]>.79


def horizon(x):
    # Always study the same causal precontact label clock for all controls.
    return int(np.clip(round((-1.39-x[1])/(.98*x[4]*DT)),9,17))


def gains(step,clock):
    # Constant small reference innovation, fading immediately after its
    # identification clock. No axis or time waveform of a prior good stroke.
    return float(np.clip((clock+4-step)/4,0.,1.))


def refs(ready,acts,stride,lo,hi):
    rows=[np.asarray(ready).copy()]
    for u in acts:rows.append(np.clip(rows[-1]+stride*np.asarray(u),lo,hi))
    return np.asarray(rows)


def command(g,ref,stride,lo,hi):
    return np.clip((np.clip(g,lo,hi)-ref)/stride,-.8,.8)


def prefix(a,case,c,row,res,reference):
    cam,rig,*_=res
    a.launch(row['shot'],card=c); a.partner.reset(seed=c['seed'])
    eye=MP.Vision(rig,a.control_dt,raw=True);eye.eye=MP.LearnedOptics(eye.eye,COURSE.OPTIC)
    target=row['placements']['delivered'][case['leg']]; begin=target['far_contact']['time']
    hit=target['near_contact']['time'] if target['near_contact'] is not None else float('inf')
    previous=None
    for t,u in enumerate(row['actions']):
        q=a.joints.copy();x=MP.observed(eye,t,cam.capture() if not t%2 else None,q)
        if begin<t*DT<hit and admit(x):
            expected=[e for e in row['events'] if e['time']<=a.data.time+1.e-8]
            if digest_json(expected)!=digest_json(a.events):raise ValueError('Archived physical prefix changed')
            if not np.allclose(reference[t],a.data.ctrl[a._arm_ids[1][2]],rtol=0.,atol=1.e-10):
                raise ValueError('Recorded prior queue not attained')
            return t,State(a),deepcopy(eye),x,q,(q-previous)/DT if previous is not None else np.zeros(6)
        previous=q;a.exchange(u,MP.FAR_COMMAND)
    return None


def intervention(a,geom,res,source,e,k,state,eye,pv,goal):
    cam,_,stride,lo,hi=res; state.restore(a); eye=deepcopy(eye)
    start=a.data.time; span=horizon(pv); taps=[]; issued=[]; out=None
    for j in range(span+1):
        t=k+j;q=a.joints.copy();r=a.data.ctrl[a._arm_ids[1][2]].copy()
        x=pv if j==0 else MP.observed(eye,t,cam.capture() if not t%2 else None,q)
        pos,n=geom.pose(q[:5]); new_contacts=[ev for ev in a.events if ev['time']>start+1.e-8 and ev['kind']=='contact' and ev['side']==1]
        if j==span:
            out=dict(q=q.tolist(),center=pos.tolist(),normal=n.tolist(),pv=None if x is None else x.tolist(),
                     precontact=not bool(new_contacts),rgb_age_s=None if eye.eye.latest is None else t*DT-eye.eye.latest.time)
            break
        wanted=e[t+1].copy();wanted[:5]+=gains(j,span)*goal
        u=command(wanted,r,stride,lo,hi)
        if not np.any(goal):
            saved=np.asarray(source['actions'][t]);
            if not np.allclose(u,saved,rtol=0.,atol=1.e-10):raise ValueError('Zero-pulse prefix cannot reconstruct old bounded action')
            u=saved
        issued.append(u.tolist());taps.append((u[:5]*stride[:5]).tolist())
        _,_,done,capped,_=a.exchange(u,MP.FAR_COMMAND)
        if done or capped:break
    return dict(goal=goal.tolist(),issued=issued,measured=out,integrated_command_change=taps,
                post_prefix_events=[z for z in a.events if z['time']>start+1.e-8])


def practice(cohort, limit=None):
    p=checked();m=_read(SOURCE); ready=m['ready']; path=PRACTICE if cohort=='train' else ROOT/'held-authority.json.gz'
    d=_read(path) if path.exists() else dict(plan=_hash(PLAN),rows=[])
    if d['plan']!=_hash(PLAN):raise ValueError('Mismatched archive')
    with enabled(),MP.centered(ready):
        a=MP.arena();res=MP.resources(a);geom=BladeIK(a)
        try:
            for c in p[cohort][len(d['rows']):limit]:
                i=c['index']; source=m['rows'][i]; card=m['cards'][i]
                e=refs(ready,source['actions'],*res[2:]); begin=process_time()
                seen=prefix(a,c,card,source,res,e); r=dict(case=c,available=seen is not None)
                if seen is not None:
                    k,s,eye,x,q,v=seen;h=horizon(x)
                    if k+h>=len(source['actions']):raise ValueError('Source ended before the predeclared observed clock')
                    variants=[np.zeros(5)]
                    if cohort=='train':variants.extend(AMP*axis*sgn for axis in AXES for sgn in (-1.,1.))
                    r.update(tick=k,span=h,pv=x.tolist(),q=q.tolist(),rate=v.tolist(),reference=e[k].tolist(),
                             e=intervention(a,geom,res,source,e,k,s,eye,x,variants[0]))
                    if len(variants)>1:
                        r['pair_effects']=[intervention(a,geom,res,source,e,k,s,eye,x,g) for g in variants[1:]]
                d['rows'].append(r);d['complete']=len(d['rows'])==len(p[cohort]);_write(path,d)
                print('TT162',cohort,c['id'],r['available'],None if not seen else (r['tick'],r['span']),round(process_time()-begin,2),flush=True)
        finally:
            res[0].close();a.close()


def feature(row):
    return np.r_[row['q'][:5],np.asarray(row['rate'][:5])*.10,np.asarray(row['reference'][:5])-np.asarray(row['q'][:5]),row['span']*.04]


def examples(rows):
    out=[]
    for r in rows:
        if not r.get('available'):continue
        for j in range(len(AXES)):
            a,b=r['pair_effects'][2*j:2*j+2]; x,y=a['measured'],b['measured']
            if x is None or y is None or not (x['precontact'] and y['precontact']):continue
            # One actuator's *differential achieved joint configuration*
            # inferred without any ball labels, physical joint position only.
            dd=(np.asarray(y['q'][:5])-np.asarray(x['q'][:5]))/(2*AMP)
            dp=np.asarray(y['center'])-np.asarray(x['center'])
            optical=None
            if x['pv'] is not None and y['pv'] is not None and max(x['pv'][4],y['pv'][4])<-.9:
                optical=(np.asarray(y['pv'][:3])-y['center'])-(np.asarray(x['pv'][:3])-x['center'])
            out.append(dict(id=r['case']['id'],axis=j,context=feature(r),response=dd,observed_position_change=dp,
                            measured_gap_change=optical))
    return out


class Atlas:
    def __init__(self,rows):
        self.data=examples(rows)

    def at(self,query):
        output=np.zeros((5,5)); coverage=[]
        for j in range(len(AXES)):
            seen=[r for r in self.data if r['axis']==j]
            if not seen:
                coverage.append(None);continue
            ds=np.linalg.norm((np.stack([z['context'] for z in seen])-query)/np.r_[np.full(5,.55),np.full(5,.27),np.full(5,.32),.26],axis=1)/4
            w=np.exp(-.5*(ds/.75)**2)
            output[:,j]=(w@np.stack([s['response'] for s in seen]))/(.12+w.sum())
            coverage.append(float(ds.min()))
        return output,coverage


def figure():
    d=_read(PRACTICE);r=d['rows'];atlas=Atlas(r);p=[]
    for z in atlas.data:
        other=Atlas([a for a in r if a['case']['id']!=z['id']]); y,c=other.at(z['context']); response=y[:,z['axis']]
        q0=np.linalg.norm(z['response']); q1=np.linalg.norm(response)
        cosine=None if q0*q1<1.e-8 else float(z['response']@response/(q0*q1))
        truth=z['measured_gap_change']; dp=z['observed_position_change']
        p.append(dict(id=z['id'],axis=z['axis'],cosine=cosine,achieved_mm=float(np.linalg.norm(dp)*1000),
                      optical_change_agrees=None if truth is None else bool(truth@(-dp)>0),
                      observed_gap_delta_mm=None if truth is None else (1000*truth).tolist(),support=c[z['axis']]))
    q=[a for a in p if a['cosine'] is not None]; m=[a for a in p if a['optical_change_agrees'] is not None]
    s=dict(contexts=len({a['id'] for a in p}),pairs=len(p),joint_cosine_median=float(np.median([a['cosine'] for a in q])) if q else None,
           optical_pairs=len(m),optical_signed_agreement=sum(a['optical_change_agrees'] for a in m),
           median_displacement_mm=float(np.median([a['achieved_mm'] for a in p])) if p else None,
           gate=bool(len(q)>=12 and len({a['id'] for a in q})>=4 and len(m)>=8 and
                     np.median([a['cosine'] for a in q])>=.55 and sum(a['optical_change_agrees'] for a in m)/len(m)>=.75))
    _write(FIT,dict(source=_hash(PRACTICE),summary=s,paired=p));print(s,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('plan','practice','authority','figure'));p.add_argument('--limit',type=int)
    a=p.parse_args()
    if a.mode=='plan':seal()
    elif a.mode=='figure':figure()
    else:practice('train' if a.mode=='practice' else 'held',a.limit)

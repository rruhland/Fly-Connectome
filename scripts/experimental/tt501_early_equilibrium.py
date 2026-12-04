"""Earn an early measured-paddle preparation on top of the unmodified TT487 finisher."""
from argparse import ArgumentParser
from collections import Counter
from functools import lru_cache
from multiprocessing import get_context
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt487_teacher_residual as stock
from . import tt489_direct_streaks as earlier, tt497_earned_rehearsal as recent
from . import tt475_impact_policy as paddle
from . import tt490_deep_reward as lesson
from .tt4_transfer_trial import _hash,_read,_write
from .tt19_view_full_game import digest_json
from .tt_rally_credit import rally_outcomes


ROOT=Path('artifacts/tt501_early_equilibrium')
PLAN=ROOT/'protocol.json'
ALLOC=ROOT/'allocation.json'
CONTROL=ROOT/'reissue.json.gz'
CUT=ROOT/'actual-cuts.json'
BRANCH=ROOT/'acquired.json.gz'
FIT=ROOT/'causal-policy.json'
GRADE=ROOT/'acquisition-results.json'
EXAM=ROOT/'complete-transfer.json.gz'
PRACTICE=ROOT/'sealed-physical-origins.json'
SEED=5018124
SCOPES=('compact','lateral')
# Directions relative to the *currently observed* ball bearing, in metres and
# face-normal components. These are task displacements, never a fixed joint stroke.
SETTINGS=((-.19,.020,.022,0.,0.),(.19,.038,.040,0.,0.),
          (.13,-.070,-.075,0.,.11),(.14,.095,.090,0.,-.11))


def point_view(row,shot=None,slot=0):
    return dict(card=row['card'],shot=shot if shot is not None else row['shot'],actions=row.get('actions',row.get('commands')),
                events=row['events'],placements=row['placements'],slot=slot)


def origins():
    # These previously played examinations are now explicitly acquisition only.
    paths=[recent.PLAN,earlier.PLAN];v=[]
    p=_read(recent.PLAN)
    for c in p['held']:
        f=recent.ROOT/f"held-{c['id']}-residual.json.gz";p0=_read(f)
        paths.append(f);v.append((f,point_view(p0,p['shots'][str(c['id'])])))
    p=_read(earlier.PLAN)
    for j,c in enumerate(p['assessment']):
        f=earlier.ROOT/f'streak-{j:02d}-residual.json.gz';d=_read(f);paths.append(f)
        for row in d['points']:
            if row['reason']=='arm_fault':v.append((f,point_view(row,slot=row['point_index'])))
    return paths,v


def select():
    files,tapes=origins();N=[]
    for f,g in tapes:
        c=g['card'];ex=c['exposure'];i=c['id'];R=rally_outcomes(g['events']);D=g['placements']['delivered'];
        for j,(r,d) in enumerate(zip(R,D,strict=True)):
            if r['reward'] is None:continue
            N.append(dict(file=str(f),slot=g['slot'],id=i,leg=j,scope=ex,paid=r['legal'],powered=r['powered'],
                          touched=d['near_contact'] is not None,native_lane=d['observed_lane'],ordinal=len(g['actions']),
                          sampling_key=digest_json([SEED,i,j]),card=c,shot=g['shot']))
    used=set(); chosen=[]
    # Include the already known rare non-contact faults, but do not pretend the
    # typical study is an untouched-miss population. Protect four earlier paid shots.
    untouched=sorted((v for v in N if not v['paid'] and not v['touched']),key=lambda v:v['sampling_key'])[:2]
    for z in untouched:
        if z['id'] not in used:used.add(z['id']);chosen.append(z)
    for scope in SCOPES:
        for yes in (False,True):
            p=sorted([r for r in N if r['scope']==scope and r['paid']==yes],
                     key=lambda r:(r['leg']==0,r['sampling_key']));seq=[]
            for z in p:
                if z['id'] in used:continue
                used.add(z['id']);seq.append(z)
                if len(seq)==(2 if yes else 4):break
            chosen+=seq
    return files,chosen,N


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(k))!=v for k,v in p['pins'].items()):raise ValueError('Early intervention assets changed')
        return p
    ROOT.mkdir(parents=True,exist_ok=True)
    files,rows,population=select();archive=dict(rows=rows,available=len(population),residual_total_played=len({r['id'] for r in population}));_write(PRACTICE,archive)
    a=stock.source.direct.lesson.prior.seal(ALLOC,Path(__file__),SEED,4,1000)
    held=[q for scope in SCOPES for q in [v for v in a['assessment'] if v['exposure']==scope][:8]]
    if len(held)!=16 or {g['id'] for g in held}&{g['id'] for g in rows}:raise ValueError('Require independent frozen assessment')
    p=dict(schema='tt501-rewarded-early-blade-equilibrium-on-tt487',seed=SEED,practice=rows,held=held,shots=a['shots'],
          pins={str(f):_hash(f) for f in (Path(__file__),PRACTICE,ALLOC,stock.PLAN,stock.ROOT/'residual.npz',
               paddle.actuator.board.MAP,Path(stock.local.partner.__file__),lesson.plant.PLANT,*files)},
          settings=SETTINGS,
          actor='Only current optical ball bearing/depth, present encoders and the normal TT487 instantaneous target. Coherent whole-arm '
                'position/face displacement early, smooth removal as the ball approaches the blade. Regulation ends before intended contact, '
                'leaving the TT487 motor policy in sole late control. No queued trajectory, owner change, plan/hidden estimate of ball contact.',
          acquisition='Reuse archived actual reached TT487 points as deficit-enriched development only. Exact incumbent commands/score/placement '
                      'reissue and observed first early cue required. Four coherent branch attempts and no other releases per enrolled state. '
                      'Record no eligibility, physical width and touched faults. Fit official legal payment including unreturned wins, actual far answer '
                      'and clipped complete-route change only. Successful actual states choose which early path to issue, not unissued teacher suggestions.',
          decision='In release-excluded practice require two new genuinely powered receipts and no discarded previously legal receipt, then '
                   'play the frozen local reward readout on all 16 independently preassigned complete points under the same TT478. No held tuning. '
                   'Require median gain and same or better playable zero rate, report recall and paired exact arrivals.')
    _write(PLAN,normalize(p));return _read(PLAN)


def arr(a):return np.asarray(a,dtype=float)


def normalize(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,dict):return {str(k):normalize(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)):return [normalize(v) for v in x]
    return x


def smooth(z):
    r=np.clip(z,0.,1.);return r*r*(3.-2.*r)


def phase(y):return smooth((-y-.16)/.39)*smooth((y+1.41)/.39)


@lru_cache(maxsize=1)
def mapper():return paddle.body()[0]


def observation(x,q,ref,prev):
    g=mapper().predict(q)[0];x=arr(x);n=g[3:]*np.where(g[4]<0.,-1.,1.);motion=arr(q)-arr(prev);
    return np.r_[(x[0]-g[0])/.26,(x[2]-g[2])/.19,(x[1]+.50)/.28,x[3]/1.2,(x[4]+3.8)/1.6,x[5]/1.6,
                 n[[0,2]]/.45,arr(q)[:3]/.60,motion[:3]/.07,(arr(ref)-arr(q))[:3]/.20]


def displaced(x,q,target,k):
    if k<0 or x is None or x[4]>=-.83:return target,None
    a=phase(x[1]);
    if a<.002:return target,None
    wrist=mapper().predict(q)[0];J=paddle.actuator.blade_jacobian(mapper(),q);
    bearing=np.tanh((x[0]+.09*x[3]-wrist[0])/.105)
    goal=arr(SETTINGS[k]);goal[[0,3]]*=bearing
    # Known local derivative of a learned camera/encoder map. Weight position
    # and face components on measured scales, keeping the mechanical slew rails.
    scale=arr([.078,.075,.070,.42,.42]);G=J/scale[:,None];w=goal*a/scale;
    d=np.linalg.solve(G.T@G+.12*np.eye(5),G.T@w);ret=target.copy();ret[:5]+=np.clip(d,-.60,.60)
    return ret,a*goal


def _advantage(raw,trial):
    # In matched data stronger downstream actual play matters, but never enough
    # to convert an immediately lost paid return into a positive lesson.
    return (float(trial['legal'])-float(raw['legal']))+ .14*np.clip(trial['score']-raw['score'],-5.,5.)


def reader(key,package):
    if not package:return -1
    G=package['examples'];x=arr(key);d=np.sqrt(np.mean((arr([o['key'] for o in G])-x)**2,axis=1));
    w=np.exp(-.5*(d/.55)**2)*smooth((1.15-d)/.36);
    if np.sum(w)<.6:return -1
    effects=arr([g['utility'] for g in G]);ever=arr([g['new_legal'] for g in G]);hazard=arr([g['lost_legal'] for g in G]);
    good=(w@effects)/(np.sum(w)+.64);
    new=(w@ever);bad=(w@hazard);
    eligible=(new>.22)&(bad<.44*new)&(good>.17);
    return int(np.argmax(np.where(eligible,good,-1.))) if np.any(eligible) else -1


class Player(stock.Player):
    COLLECT=[];BRANCH=None;MODEL=None
    def __init__(self,role):
        super().__init__('residual');self.armed=True;self.number=0;self.previous=None;self.choice=-1;self.cues=[];self.issued=[];
        self.COLLECT.append(self)

    def command(self,x,q,ref,stride,lo,hi):
        t=process_time();d=self.observed.base(x,q).copy();key=self.observed.key(x,q,ref,d);d[:5]+=self.adjustment(key);
        nominal=np.clip((np.clip(d,lo,hi)-ref)/stride,-.8,.8)
        if x is not None and x[4]>.9 and x[1]>-1.05:self.armed=True;self.choice=-1
        if self.armed and x is not None and -.79<x[1]<-.20 and x[4]<-1.04:
            self.armed=False;self.number+=1;v=observation(x,q,ref,q if self.previous is None else self.previous);
            self.choice=self.BRANCH[1] if self.BRANCH is not None and self.BRANCH[0]==self.number else reader(v,self.MODEL);
            self.cues.append(dict(n=self.number,tick=self.calls,key=v.tolist(),choice=self.choice));
        shift,body=displaced(x,q,d,self.choice);u=np.clip((np.clip(shift,lo,hi)-ref)/stride,-.8,.8)
        if body is not None:
            self.issued.append(dict(n=self.number,tick=self.calls,change=float(np.max(abs(u-nominal))),request=body.tolist()));
        self.calls+=1;self.cpu+=process_time()-t;self.previous=q.copy();return u


def play(job):
    key,c,shot,branch,model=job;Player.COLLECT=[];Player.BRANCH=branch;Player.MODEL=model
    with patch.object(stock.source,'far',stock.local.partner),patch.object(stock.local.court.actor,'Player',Player):
        r=stock.local.court.native(c,shot,'residual');
    a=Player.COLLECT[0];r['record'].update(cues=a.cues,moves=a.issued)
    return dict(key=key,card=c,result=r)


def batch(file,jobs,cores,key):
    p=seal();d=_read(file) if file.exists() else dict(plan=_hash(PLAN),tag=key,rows=[]);
    if d['plan']!=_hash(PLAN) or d['tag']!=key:raise ValueError('Changed sealed TT501 jobs or weights')
    got={q['key']:q for q in d['rows']};work=[q for q in jobs if q[0] not in got];
    if work:
        with get_context('spawn').Pool(len(cores),initializer=stock.source.motor.worker,initargs=(tuple(cores),)) as pool:
            for z in pool.imap_unordered(play,work,chunksize=1):
                got[z['key']]=z;d['rows']=[got[q[0]] for q in jobs if q[0] in got];_write(file,d);
                s=z['result']['summary'];print('TT501',file.stem,z['key'],s['legal'],s['powered'],s['offers'],flush=True)
    return d


def audit_original(original,new):
    if (original['actions'],original['events'],original['placements'])!=(new['actions'],new['events'],new['placements']):
        raise ValueError('Exact qualified TT487 roll-in is no longer the archived point')


def archived(z):
    p=_read(Path(z['file']));
    if 'points' in p:p=p['points'][z['slot']]
    return point_view(p,z['shot'],z['slot'])


def actual_cue(g,j):
    R=g['placements']['delivered'];a=R[j]['far_contact']['time']*60.;b=R[j+1]['far_contact']['time']*60. if j+1<len(R) else len(g['actions']);
    return next((q for q in g['cues'] if a<=q['tick']<b),None)


def acquire(cores):
    p=seal();J=[(str(z['id']),z['card'],z['shot'],None,None) for z in p['practice']];B=batch(CONTROL,J,cores,'tt487-identical')
    data={int(z['key']):z['result']['record'] for z in B['rows']};R=[];Q=[]
    for z in p['practice']:
        i,j=z['id'],z['leg'];g=data[i];audit_original(archived(z),g);cue=actual_cue(g,j);R.append(dict(origin=z,cue=cue));
        if cue is not None:
            for k in range(len(SETTINGS)):Q.append((f'{i}/{k}',z['card'],z['shot'],(cue['n'],k),None))
    d=dict(protocol=_hash(PLAN),control=_hash(CONTROL),rows=R);
    if CUT.exists() and _read(CUT)!=d:raise ValueError('Changed actual reached practice clocks')
    if not CUT.exists():_write(CUT,d)
    return batch(BRANCH,Q,cores,_hash(CUT))


def action_effect(incumbent,altered,origin,cue):
    tick,j=cue['tick'],origin['leg'];A,B=map(rally_outcomes,(incumbent['events'],altered['events']));D,E=[x['placements']['delivered'] for x in (incumbent,altered)];
    if (incumbent['actions'][:tick]!=altered['actions'][:tick] or A[:j]!=B[:j] or len(B)<=j or D[:j+1] and
        stock.source.direct.lesson.prior.arrival(incumbent['events'],D[j])!=stock.source.direct.lesson.prior.arrival(altered['events'],E[j])):
        raise ValueError('Different native roll-in, earlier legal awards or actual arrival')
    C=actual_cue(altered,j)
    if C is None or C['tick']!=tick or C['n']!=cue['n'] or not np.allclose(C['key'],cue['key'],atol=1.e-12,rtol=0.):
        raise ValueError('Intervention does not start on the same current camera/body state')
    if any(m['n']!=cue['n'] for m in altered['moves']):raise ValueError('Continued override outside the assigned ball')
    R={};V=incumbent['public_demonstration'];W=altered['public_demonstration'];
    for h in (4,8,12):
        if tick+h>=min(len(V),len(W)):continue
        P=mapper().predict([V[tick+h]['q'],W[tick+h]['q']]);R[str(h)]=(P[1]-P[0]).tolist()
    effect=max([0.,*[m['change'] for m in altered['moves']]])
    return dict(legal=B[j]['legal'],powered=B[j]['powered'],won=B[j]['won_on_return'],score=sum(z['legal'] for z in B),
                touched=E[j]['near_contact'] is not None,actuated=effect>.085,command_mag=effect,
                first_change=next((m['tick'] for m in altered['moves'] if m['change']>.085),None),
                last_change=next((m['tick'] for m in reversed(altered['moves']) if m['change']>.085),None),
                attained_body=R,branch_clocks=len(altered['actions']))


def labels():
    rr=_read(CUT);A={int(z['key']):z['result']['record'] for z in _read(CONTROL)['rows']};B={z['key']:z['result']['record'] for z in _read(BRANCH)['rows']};
    G=[]
    for row in rr['rows']:
        z,k=row['origin'],row['cue'];i,j=z['id'],z['leg'];r=A[i];O=rally_outcomes(r['events']);u=O[j];
        base=dict(legal=u['legal'],powered=u['powered'],score=sum(z['legal'] for z in O),touched=z['touched']);
        if k is None:continue
        options=[action_effect(r,B[f'{i}/{j0}'],z,k) for j0 in range(len(SETTINGS))];
        G.append(dict(id=i,leg=j,scope=z['scope'],raw=base,alternatives=options,tick=k['tick'],key=k['key'],
                      utility=[_advantage(base,o) for o in options],new_legal=[not u['legal'] and o['legal'] for o in options],
                      lost_legal=[u['legal'] and not o['legal'] for o in options]));
    return G


def fit():
    p=seal();data=labels();decisions=[];C=Counter()
    for z in data:
        others=[q for q in data if q['id']!=z['id']];k=reader(z['key'],dict(examples=others));r=z['raw'];
        q=r if k<0 else z['alternatives'][k];C.update(raw_returns=r['score'],chosen_returns=q['score'],changed=k>=0,
              legal_gain=not r['legal'] and q['legal'],powered_gain=not r['legal'] and q['powered'],lost=r['legal'] and not q['legal']);
        decisions.append(dict(id=z['id'],leg=z['leg'],choice=k,raw=r,chosen=q))
    proposal={str(k):{} for k in range(len(SETTINGS))};
    for k in range(len(SETTINGS)):
        s=Counter();
        for z in data:
            a=z['alternatives'][k];b=z['raw'];s.update(total=1,actuated=a['actuated'],legal_gain=not b['legal'] and a['legal'],
              powered_gain=not b['legal'] and a['powered'],lost_legal=b['legal'] and not a['legal'],consecutive_score_delta=a['score']-b['score']);
        proposal[str(k)]=dict(s)
    advance=C['powered_gain']>=2 and not C['lost'];
    D=normalize(dict(plan=_hash(PLAN),cuts=_hash(CUT),actual=_hash(BRANCH),eligible=len(data),requested=len(p['practice']),
                     counts=C,proposal_counts=proposal,decisions=decisions,physical=data,advance=advance));_write(GRADE,D)
    if advance:_write(FIT,normalize(dict(examples=data,plan=_hash(PLAN),physical=_hash(BRANCH))))
    print('TT501 roll-in earned gate',D['counts'],proposal,advance,flush=True);return D


def exam(cores):
    p=seal();s=_read(GRADE)
    if not s['advance']:return s
    f=_read(FIT);J=[(f"{c['id']}/{r}",c,p['shots'][str(c['id'])],None,None if r=='tt487' else f)
                    for c in p['held'] for r in ('tt487','learned')];
    return batch(EXAM,J,cores,_hash(FIT))


if __name__=='__main__':
    ap=ArgumentParser(description=__doc__);ap.add_argument('stage',choices=('seal','acquire','fit','exam','all'));ap.add_argument('--cores',type=int,nargs='+',default=[2,4]);z=ap.parse_args()
    if z.stage=='seal':seal()
    if z.stage in ('acquire','all'):acquire(z.cores)
    if z.stage in ('fit','all'):fit()
    if z.stage in ('exam','all'):exam(z.cores)

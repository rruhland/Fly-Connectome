"""Fit factual paid-minus-failed board motion in calibrated optical coordinates."""
from pathlib import Path
from multiprocessing import Value
import argparse

import numpy as np

from . import tt437_terminal_learning as z, tt438_ninth_ball_family as f, tt429_effect_feedback as ef
from . import tt433_local_seed_learning as local
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash,_read,_write

ROOT=Path('artifacts/tt442_task_transport')
MODEL=ROOT/'effect-model.json.gz'
T=z.course
A=Path('artifacts/tt441_independent_receives/practice.json.gz')
BODY=ef.ROOT/'pulse-effects.json.gz'
DT=ef.DT
H=4
SCALES=np.array([.020,.022,.020,.079,.075,.022,.023,.021,.078,.095])
FULL=z.ROOT/'practice.json'
FAILED=z.START/'held-trained.json.gz'


def public(x,q,mapper):
    v,q=np.asarray(x),np.asarray(q)
    g=ef.blade_values(mapper,q)
    return np.r_[(v-[0.,-1.03,1.,0.,-3.66,.2])/[.18,.34,.16,.85,.72,2.4],
                 (v[[0,2]]-g[[0,2]]) / [.26,.20]]


def pose(mapper,qs):
    v=mapper.predict(qs)
    v[:,3:]*=np.where(v[:,4,None]>=0,1.,-1.)
    return v[:,[0,1,2,3,5]]


def to_rows(s):
    if not s:return []
    if isinstance(s[0],dict):
        return [[x['tick'],x['camera'],x['q'],x['ref'],x['u']] for x in s]
    return s


def check_pay(before,after,leg):
    def vals(r):
        O={x['leg']:x for x in r['placements']['delivered']};x=O[leg]
        return x['near_landed'],x['near_landed'] and leg+1 in O,T.C.mixed.h.arrival(r['events'],x)
    a,b=vals(before),vals(after)
    if a[2]!=b[2] or a[0] or not b[1]:raise ValueError('A transport label must be an exact failed to earned powered receipt')
    return a[2]


def public_windows(a,b,cue,identity,mapper):
    A={x[0]:x for x in a};B={x[0]:x for x in b};r=[]
    p,q=A[cue],B[cue]
    if p[1:4]!=q[1:4] and not all(np.allclose(x,y,atol=1e-8,rtol=0.) for x,y in zip(p[1:4],q[1:4],strict=True)):
        raise ValueError('Physical target control did not start at the same public camera/encoder/reference')
    for tick in range(cue,cue+25,2):
        ix=range(tick,tick+H+1)
        if any(i not in A or i not in B for i in ix):continue
        ra,rb=([x[i] for i in ix] for x in (A,B))
        x=ra[0][1]
        if x is None or not (-1.57<x[1]<-.61 and x[4]<-.9):continue
        if any(u[-1][1] is None or u[-1][1][4]>-.7 or u[-1][1][1]<-1.64 for u in (ra,rb)):
            continue
        p0,p1=(pose(mapper,[e[2] for e in u]) for u in (ra,rb))
        D=p1-p0
        dP=(D[-1]-D[0])*3/H
        dv=(D[-1]-D[-3])*(3/2)
        u=np.mean(np.asarray([o[4][:5] for o in rb[:-1]])-np.asarray([o[4][:5] for o in ra[:-1]]),axis=0)
        r.append(dict(identity=identity,cue=cue,clock=tick,key=public(x,ra[0][2],mapper).tolist(),
                      goal=np.r_[dP,dv].tolist(),copied_signed_rate=u.tolist(),
                      q=ra[0][2],camera=x,full_window_q=[[o[2] for o in arm] for arm in (ra,rb)]))
    return r


def actual_reobserve(world,c,shot,doc,cue):
    """Reissue the archived signed gameplay; capture encoders around the true source window."""
    a,res=world[:2];cam,rig,stride,lo,hi=res
    a.launch(shot,card=c);a.partner.reset(seed=c['seed'])
    e=T.MP.Vision(rig,a.control_dt,raw=True);e.eye=T.MP.LearnedOptics(e.eye,T.G.COURSE.OPTIC)
    ref=world[2].home.copy();rows=[];t0=max(0,cue-44)
    for i,u0 in enumerate(doc['actions'][:cue+33]):
        q=a.joints.copy();u=np.asarray(u0)
        if i<t0:
            if i%2==0:local.batch.shared.prepare_rgb_state(a)
        else:
            x=T.MP.observed(e,i,cam.capture() if i%2==0 else None,q)
            if i>=cue:rows.append([i,None if x is None else x.tolist(),q.tolist(),ref.tolist(),u.tolist()])
        v=a.exchange(u,T.MP.FAR_COMMAND);ref=np.clip(ref+u*stride,lo,hi)
        if v[2] or v[3]:break
    native=[e for e in doc['events'] if e['time']<=a.data.time+1e-9]
    if digest_json(native)!=digest_json(a.events):raise ValueError('Public encoder replay must preserve native physical events')
    return rows


def compile(core):
    paths=[FULL,FAILED,z.ROOT/'learned-1.json.gz',z.ROOT/'learned-2.json.gz',
           f.ROOT/'held-empty.json.gz',f.ROOT/'held-cold.json.gz',A,BODY,ef.board.MAP,Path(__file__)]
    pins={str(x):_hash(x) for x in paths}
    if MODEL.exists():
        old=_read(MODEL)
        if old['pins']!=pins:raise ValueError('Motor effect source changed')
        return old
    m=ef.board.BodyMap();all_=[];cases=[]
    def add(label,leg,start,old,new,aa,bb):
        t=check_pay(old,new,leg);i=dict(label=label,leg=leg,fingerprint=t)
        w=public_windows(aa,bb,start,label,m)
        if not w:raise ValueError(f'No actual measured 4-clock effects for {label}')
        all_.extend(w);cases.append(dict(**i,n=len(w),early_camera=w[0]['camera'],early_q=w[0]['q']))
        print('TT442 paid source',label,leg,len(w),flush=True)
    # TT438 evidence is reused as development, not a second independent holdout.
    a,b=(_read(f.ROOT/f'held-{r}.json.gz')['rows'] for r in ('empty','cold'))
    for u,v in zip(a,b,strict=True):
        if not u['paid'] and v['paid'] and v['power']:
            k=u['invitation']['trial'];start=u['choices'][0]['tick']
            add(f'438-invitation-{k}',f.LEG,start,u,v,to_rows(u['sensor']),to_rows(v['sensor']))
    for d in _read(A)['rows']:
        a=d['baseline']
        for r in d['receipts']:
            if not r['received'] or r['lesson']['grades'][0]['paid']:continue
            v=next((b for b in r['alternatives'].values() if b['paid'] and b['power']),None)
            if v is not None:add(f"441-release-{a['id']}",r['leg'],r['tick'],a,v,to_rows(a['controls']),to_rows(v['sensor']))
    T.world_init([core],Value('i',0));world=T.WORLD
    prev=_read(FAILED)['rows'][0];c=_read(FAILED)['cards'][0];shot=prev['shot']
    old=_read(FULL)['history']
    for i in (1,2):
        d=_read(z.ROOT/f'learned-{i}.json.gz');s=old[i-1];start=s['cue_tick']
        p=actual_reobserve(world,c,shot,prev,start);q=actual_reobserve(world,c,shot,d,start)
        add(f'437-lesson-{i}',s['leg'],start,prev,d,p,q);prev=d
    B=[]
    for r in _read(BODY)['cases']:
        for x in r['history']:
            l,h=x['pair']
            D=.5*(np.array(l['issued_mean'])-h['issued_mean'])
            Y=.5*(np.array(l['endpoint'])-h['endpoint'])
            B.append([x['key'],D.tolist(),Y.tolist()])
    out=dict(pins=pins,confirmed_paid_effects=cases,windows=all_,paired_encoder=B,
             note='Actual learned-minus-failed pose increment and tail-rate differences over four observed controls. '
                  'Pose uses optical marker-calibrated BodyMap applied to real encoders. Native referee decides reward, not targets. '
                  'No raw workspace or actuator hidden state enters runtime.')
    ROOT.mkdir(exist_ok=True,parents=True);_write(MODEL,out);return out


class Motion:
    def __init__(self,d):
        self.mapper=ef.board.BodyMap()
        w=d['windows'];self.k=np.asarray([r['key'] for r in w]);self.goal=np.asarray([r['goal'] for r in w])
        self.u=np.asarray([r['copied_signed_rate'] for r in w]);self.q=np.asarray([r['early_q'] for r in d['confirmed_paid_effects']])
        self.src=np.asarray([r['identity'] for r in w]);self.body,self.du,self.y=map(np.asarray,zip(*d['paired_encoder'],strict=True))

    def effects(self,x,q):
        a=public(x,q,self.mapper);d=np.linalg.norm(self.k-a,axis=1)
        n=float(min(d));order=np.argsort(d)[:9];idx=self.src[order]
        _,i,c=np.unique(idx,return_inverse=True,return_counts=True)
        w=np.exp(-.40*d[order]**2)/np.sqrt(c[i])
        strength=float(ef.smooth((2.30-n)/.90))
        if not strength or w.sum()<=1e-10:return np.zeros(5),np.zeros(10),n,strength,None
        w/=w.sum()
        return w@self.u[order]*strength,w@self.goal[order]*strength,n,strength,str(idx[0])

    def convert(self,q,prior,ref,h,u,desired,copy,lo,hi):
        rate=np.zeros(6) if prior is None else (q-prior)/DT
        k=ef.state_key(h,q,rate,ref);mix=np.exp(-.20*np.sum((self.body-k)**2,axis=1))
        Q=np.linalg.solve(self.du.T@(mix[:,None]*self.du)+.024*np.eye(5),self.du.T@(mix[:,None]*self.y))
        J=ef.blade_jacobian(self.mapper,q);J0=np.zeros((10,10));J0[:5,:5]=J;J0[5:,5:]=J
        M=(J0@Q.T)/SCALES[:,None];target=desired/SCALES
        K=M.T@M+.072*np.eye(5);bb=M.T@target+.036*copy
        a=np.clip(np.linalg.solve(K,bb),lo,hi)
        eta=1./max(1e-8,np.linalg.norm(K,ord='fro'))
        for _ in range(2):a=np.clip(a+eta*(bb-K@a),lo,hi)
        return a


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--core',type=int,default=2)
    compile(a.parse_args().core)

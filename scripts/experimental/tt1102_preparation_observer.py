"""Track the effect of an early command edit on the later correction's input."""
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

import numpy as np

from . import tt1101_shared_preparation as T
from .tt4_transfer_trial import _hash, _read, _write

E,Y,V,R = T.E,T.Y,T.V,T.R
ROOT = Path('artifacts/tt1102_preparation_observer')
PLAN = ROOT/'protocol.json'
POLICY = ROOT/'movement.json'
OUT = ROOT/'fits.npz'
Body = R.A.Body


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(__file__),Path(T.__file__),T.PLAN,T.OUT,T.ROOT/'summary.json',Path(R.K.H.__file__),
             Path(Body.__file__),T.C.PLAN,E.ROOT/'summary.json',Path(E.__file__),Path(Y.__file__)]
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        method='The best TT1101 edit won five when +10 correction saw original body '
        'inputs but three on actual refreshed body inputs. Test the same 45 training '
        'programs with (1) a differential observer tracking the expected effect of '
        'the executed early edit on body measurements, and (2) just the +10 optical '
        'prior without the body-dependent correction. Actual encoder feedback at '
        'every tick is unchanged. Only observed camera, body, public movement and '
        'the learned TT689 motor filter enter the live correction. No candidate '
        'scores in the player. Test three leading programs per mechanism with '
        'four paired perturbations and compare the sign reversal. Use TT969 only. '
        'Programs with zero optical gain have unchanged corrections too.',
        gate='Verify original awards everywhere. Require at least three saved '
        'including two stable across at least six perturbations, no losses and '
        'better than reversed before native confirmation.'))


def update(m,delta,state,raw,change):
    """One-step motion contrast for the executed prefix. No lookahead."""
    pair = np.stack([state+delta,state])
    rate = np.clip(np.stack([raw,raw+change])-pair@m.actor.gain.T,-.8,.8)
    stride,lo,hi = [v[:5] for v in m.limits]
    ref = pair[:,:5]+pair[:,10:]
    step = np.clip(ref+stride*rate,lo,hi)-ref
    predicted = R.K.H.step(pair,step,m.motor)
    return predicted[0]-predicted[1]


def undo(delta,q,prev,ref):
    z = Body.body(q,prev,ref)+delta
    return np.r_[z[:5],q[5]],np.r_[z[:5]-z[5:10],prev[5]],np.r_[z[:5]+z[10:],ref[5]]


def read(m,kind,delta,mem,x,q,prev,ref,d,base):
    if kind==0:
        return base(mem,x,*undo(delta,q,prev,ref),d)
    assert kind==1
    return d,{}


class Select(Y.Select):
    def step(self,j,x,q,prev,ref,limits):
        policy = self.m.preparation
        if j==10 and self.preparation is not None:
            base = self.m.readout
            def observe(*args):
                return read(self.m,policy['kind'],self.delta,*args,base)
            with patch.object(self.m,'readout',observe):
                return super().step(j,x,q,prev,ref,limits)
        u = super().step(j,x,q,prev,ref,limits)
        if j==6:
            self.delta = np.zeros(15)
        u = T.act(self,j,x,q,prev,ref,limits,u,policy)
        if 6<=j<10 and self.preparation is not None and policy['kind']==0:
            s = Body.body(q,prev,ref)
            self.delta = update(self.m,self.delta,s,self.d[j],self.preparation[j-6])
        return u


def tail(m,kind,p,args,trace,edit):
    if not np.any(edit):
        return p['raw'][4:14]
    m.policy.active = p['active']
    _,q,prev,ref,_ = args
    delta = np.zeros(15)
    for j in range(4):
        state = Body.body(q,prev,ref)
        if kind==0:
            delta = update(m,delta,state,p['raw'][j],edit[j])
        q,prev,ref = np.r_[trace[j+1,6:11],q[5]],q,np.r_[trace[j,11:16],ref[5]]
    return read(m,kind,delta,p['mem'],p['x'],q,prev,ref,p['initial'].copy(),m.readout)[0]


def evaluate(a,m,sim,cases,programs,scale,kinds):
    votes = []
    for k,c in enumerate(cases):
        edits = programs*scale[:,k,None,None]
        c['cut'].restore(a)
        args,p = c['cut'].args,c['p']
        d = np.repeat(p['raw'][None],len(edits),axis=0)
        d[:,:4] += edits
        with V.referee(c['touching']):
            trial = E.traced(sim,args,d)
            assert np.isfinite(trial['trace'][:,4,6]).all()
            d[:,4:14] = [tail(m,kind,p,args,trace,edit)
                        for kind,trace,edit in zip(kinds,trial['trace'],edits,strict=True)]
            y = R.T.measure(sim,args,d)['legal']
            assert np.all(y[~np.any(edits,axis=(1,2))]==c['paid'])
            votes.append(y)
    return np.stack(votes,axis=1)


def run():
    assert all(_hash(Path(k))==v for k,v in _read(PLAN)['pins'].items())
    begin = process_time()
    with np.load(T.OUT) as data:
        programs = np.tile(data['programs'].reshape(-1,4,5),(2,1,1))
        modes = np.tile(np.repeat(np.arange(3),15),2)
        scale = data['scale'][modes]
        kinds = np.repeat(np.arange(2),45)
        paid,idx = data['paid'],data['index']
    a,m = E.X.F._world(0),Y.motor('early')
    rng = np.random.default_rng(1102)
    with Y.course(a),Y.G.S.C.NEAR.local.partner.enabled([]):
        sim = E.X.F._env(a).engine.predict
        cases = T.select_cases(m,a,sim)
        y = evaluate(a,m,sim,cases,programs,scale,kinds)
        rank = 20*y[:,paid].all(1)+y.sum(1)-.05*np.linalg.norm(programs,axis=(1,2))
        ids = np.concatenate([q[np.argsort(-rank[q])[:3]]
                              for q in (np.flatnonzero(kinds==0),np.flatnonzero(kinds==1))])
        noise = rng.normal(0.,.025,(4,4,5))
        aug = np.concatenate([np.zeros((1,4,5)),noise,-noise])
        z = programs[ids,None]+aug
        test = evaluate(a,m,sim,cases,z.reshape(-1,4,5),scale[np.repeat(ids,9)],kinds[np.repeat(ids,9)])
        test = test.reshape(len(ids),9,len(cases))
        np.testing.assert_array_equal(test[:,0],y[ids])
        choices = []
        for h,j in enumerate(ids):
            robust = (test[h,1:].sum(0)>=6)&y[j]
            quality = (bool(robust[paid].all()),int(robust[~paid].sum()),int(y[j].sum()),
                       float(test[h].mean()),-float(np.linalg.norm(programs[j])))
            choices.append((quality,h,int(j)))
            print(j,quality,flush=True)
        quality,h,j = max(choices)
        reverse = evaluate(a,m,sim,cases,-programs[[j]],scale[[j]],kinds[[j]])[0]
    keep,stable,wins,_,_ = quality
    ok = keep and stable>=2 and wins>=5 and reverse.sum()<wins
    np.savez_compressed(OUT,kinds=kinds,modes=modes,programs=programs,legal=y,ids=ids,index=idx,paid=paid,
                        scale=scale,validation=test,noise=noise,reversed=reverse)
    _write(POLICY,dict(protocol=_hash(PLAN),kind=int(kinds[j]),mode=int(modes[j]),program=programs[j].tolist()))
    s = dict(protocol=_hash(PLAN),policy=_hash(POLICY),data=_hash(OUT),candidate=j,finalist=h,
             kind=int(kinds[j]),mode=int(modes[j]),wins=wins,stable=stable,kept=keep,
             saved=idx[y[j]&~paid].tolist(),reversed=int(reverse.sum()),
             advance=bool(ok),cpu=process_time()-begin)
    print(s)
    _write(ROOT/'summary.json',s)


if __name__=='__main__':
    for mode in sys.argv[1:]:
        globals()[mode]()

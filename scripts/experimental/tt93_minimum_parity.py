"""An exact alternative that only computes the global CAD minimum consumed by the referee receipt."""

import argparse
from pathlib import Path
from time import process_time

import mujoco
import numpy as np

from . import tt93_clearance_parity as bounds
from . import tt93_live_course as live
from .tt37_opponent_audit import CourtClearance
from .tt4_transfer_trial import _hash, _read, _write


OUT=live.ROOT/'minimum-cad-parity.json'


def signature():
    return [_hash(Path(__file__)),bounds.signature()]


class NearestCourt(bounds.BoxCourt):
    """Supply only the exact minimum for TT29's explicitly min-only consumer."""
    def __init__(self,model,*,articulated=True):
        super().__init__(model,articulated=articulated)
        self.hint=None

    def distances(self,state,*,horizon):
        mujoco.mj_kinematics(self.model,state)
        inc=np.ones(len(self.first),dtype=bool)
        if self.n:
            f,s=self.first[:self.n],self.second[:self.n]
            d=state.geom_xpos[f]-state.geom_xpos[s]
            inc[:self.n]=np.einsum('ij,ij->i',d,d)<=(self.arm.radii+horizon)**2
        indices=np.flatnonzero(inc);self.unpruned+=len(indices)
        if not len(indices):return
        f,s=self.first[indices],self.second[indices]
        model,state0=self.model,state
        R=state.geom_xmat.reshape(-1,3,3); box=self.box
        center=state.geom_xpos+np.einsum('nij,nj->ni',R,box.c)
        sep=center[s]-center[f]
        m=R[f].transpose(0,2,1)@R[s]; a,b=box.h[f],box.h[s]
        va=np.einsum('pji,pj->pi',R[f],sep)
        vb=np.einsum('pji,pj->pi',R[s],sep)
        ga=abs(va)-a-np.einsum('pij,pj->pi',abs(m),b)
        gb=abs(vb)-b-np.einsum('pji,pj->pi',abs(m),a)
        # A positive separating projection bounds distance, but an
        # overlapping OBB must stay eligible even for negative minima.
        lower=np.maximum(ga.max(axis=1),gb.max(axis=1))-2.e-8*(1.+np.linalg.norm(sep,axis=1)+a.max(axis=1)+b.max(axis=1))
        lower=np.where((lower>0)&box.valid[f]&box.valid[s],lower,-np.inf)
        best=float(horizon);winner=None

        def test(j):
            nonlocal best,winner
            self.tested+=1
            v=mujoco.mj_geomDistance(model,state0,self.first[j],self.second[j],horizon,None)
            if v<best or (v==best and winner is not None and j<winner):
                best=v;winner=j

        h=self.hint
        at=np.flatnonzero(indices==h) if h is not None else []
        if len(at) and lower[at[0]]<=horizon:test(h)
        for ix in np.argsort(lower,kind='stable'):
            if lower[ix]>best:break
            j=int(indices[ix])
            if j!=h:test(j)
        self.hint=winner
        if winner is not None:
            tags=self.arm.labels if winner<self.n else self.a_names
            yield tags[self.first[winner]],tags[self.second[winner]],best


class ReplayParityMismatch(ValueError):
    pass


class Compare:
    def __init__(self,model):
        self.model=model;self.tolerance=0.
        self.old=CourtClearance(model,articulated=True)
        self.fast=NearestCourt(model)
        self.n=0;self.legacy_cpu=0.;self.new_cpu=0.

    def distances(self,shadow,*,horizon):
        t=process_time()
        a=min(self.old.distances(shadow,horizon=horizon),key=lambda r:r[2],default=None)
        self.legacy_cpu+=process_time()-t;t=process_time()
        b=next(self.fast.distances(shadow,horizon=horizon),None)
        self.new_cpu+=process_time()-t;self.n+=1
        if a!=b:raise ReplayParityMismatch('The exact narrow CAD minimum changed')
        if b is not None:yield b


def run(sample=False):
    p=live.design();_,mounting=live.optical.guaranteed()
    original=_read(live.RESTORE)
    if original["protocol"]!=_hash(live.PLAN):raise ValueError('Changed verified starting boundary')
    inputs=[]
    for name in live.MODES:
        v=_read(live.filename(name))
        inputs.extend((name,i,v["rows"][i]) for i in range(original["arms"][name]["rows"]))
    if sample:inputs=[max(inputs,key=lambda x:len(x[2]["actions"]))]
    seen=[]
    with live.mount.builder(mounting),live.mpc.centered(p["home"]),live.school.enabled(cameras=False):
        a=live.mpc.arena(width=64,height=48); cad=live.mpc.arena(width=64,height=48,detail='cad')
        g=Compare(cad.model)
        try:
            for tag,i,row in inputs:
                got=live.proof_summary(a,g,p["cards"][i],row,False)
                if got!=row["cad"]:raise ValueError('Optimized exact-min replay changed full receipt')
                seen.append(dict(tag=tag,id=row["id"],samples=got["global_cad"]["samples"]))
                print('TT93 minimum proof parity',tag,row["id"],got["global_cad"]["samples"],flush=True)
        finally:a.close();cad.close()
    if g.n!=sum(q["samples"] for q in seen):raise ValueError('The minimum comparison missed solver states')
    out=dict(protocol=_hash(live.PLAN),fixture=_hash(live.mount.MODEL),source=signature(),full=not sample,
             comparisons=seen,checked_samples=g.n,legacy_cpu_s=g.legacy_cpu,new_cpu_s=g.new_cpu,
             original_narrow_calls=g.fast.unpruned,new_narrow_calls=g.fast.tested)
    _write(OUT.with_name('minimum-cad-scout.json') if sample else OUT,out)
    print(out,flush=True)


if __name__=='__main__':
    q=argparse.ArgumentParser(description=__doc__);q.add_argument('--sample',action='store_true')
    run(q.parse_args().sample)

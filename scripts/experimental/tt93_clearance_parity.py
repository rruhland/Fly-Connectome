"""Conservative broad-phase acceleration for independent TT93 tape replay."""

from pathlib import Path
from time import process_time
from unittest.mock import patch

import mujoco
import numpy as np

from . import tt93_open_wrist_fixture as mount
from . import tt93_wrist_games as game
from .tt37_opponent_audit import CourtClearance
from .tt4_transfer_trial import _hash, _read, _write


OUT=mount.ROOT/'live'/'cad-parity.json'
ORIGINAL_MODULE=mount.Clear


class Boxes:
    """Expanded local geometry envelopes; no pruning of undefined solids."""
    def __init__(self,model):
        self.c=np.zeros((model.ngeom,3));self.h=np.zeros_like(self.c)
        self.valid=np.zeros(model.ngeom,dtype=bool)
        geom=mujoco.mjtGeom
        kind={name:int(getattr(geom,'mjGEOM_'+name)) for name in ('MESH','SPHERE','CAPSULE','CYLINDER','BOX','ELLIPSOID')}
        for i,raw in enumerate(model.geom_type):
            v=int(raw)
            x,y,z=model.geom_size[i]
            if v==kind['MESH']:
                c,h=model.geom_aabb[i,:3],model.geom_aabb[i,3:]
                self.c[i]=c;self.h[i]=h+4.*np.finfo(np.float32).eps*(1.+abs(c)+h)
            elif v==kind['SPHERE']:self.h[i]=x,x,x
            elif v==kind['CAPSULE']:self.h[i]=x,x,x+y
            elif v==kind['CYLINDER']:self.h[i]=x,x,y
            elif v in (kind['BOX'],kind['ELLIPSOID']):self.h[i]=x,y,z
            else:continue
            self.valid[i]=np.all(np.isfinite(self.c[i])) and np.all(np.isfinite(self.h[i])) and np.min(self.h[i])>=0.

    def plausible(self,data,f,s,horizon):
        R=data.geom_xmat.reshape(-1,3,3)
        center=data.geom_xpos+np.einsum('nij,nj->ni',R,self.c)
        half=np.einsum('nij,nj->ni',abs(R),self.h)
        half+=1.e-9*(1.+abs(center)+half)
        gap=abs(center[f]-center[s])-half[f]-half[s]
        return ~((gap>horizon).any(axis=1)&self.valid[f]&self.valid[s])


class BoxCourt(CourtClearance):
    def __init__(self,model,*,articulated=True):
        super().__init__(model,articulated=articulated)
        self.box=Boxes(model)
        n=len(self.arm.first) if self.arm is not None else 0
        far_i=np.repeat(self.moving,len(self.surfaces))
        far_j=np.tile(self.surfaces,len(self.moving))
        self.first=np.r_[self.arm.first,far_i] if n else far_i
        self.second=np.r_[self.arm.second,far_j] if n else far_j
        self.n=n
        self.a_names=[model.geom(i).name for i in range(model.ngeom)]
        self.tested=0;self.unpruned=0

    def distances(self,shadow,*,horizon):
        mujoco.mj_kinematics(self.model,shadow)
        inc=np.ones(len(self.first),dtype=bool)
        if self.n:
            f,s=self.first[:self.n],self.second[:self.n]
            d=shadow.geom_xpos[f]-shadow.geom_xpos[s]
            inc[:self.n]=np.einsum('ij,ij->i',d,d)<=(self.arm.radii+horizon)**2
        f,s=self.first[inc],self.second[inc]
        allowed=self.box.plausible(shadow,f,s,horizon)
        self.tested+=int(allowed.sum());self.unpruned+=len(f)
        for i in np.flatnonzero(inc)[allowed]:
            k,j=self.first[i],self.second[i]
            d=mujoco.mj_geomDistance(self.model,shadow,k,j,horizon,None)
            if d<horizon:
                names=self.arm.labels if i<self.n else self.a_names
                yield names[k],names[j],d


class BoxModule(ORIGINAL_MODULE):
    def __init__(self,a):
        super().__init__(a)
        self.box=Boxes(self.m)
        self.tested=0;self.unpruned=0

    def at(self,q):
        a=self.a;m=self.m
        a.data.qpos[a._arm_ids[1][0]]=q
        mujoco.mj_kinematics(m,a.data);mujoco.mj_camlight(m,a.data)
        delta=a.data.geom_xpos[self.f]-a.data.geom_xpos[self.s]
        test=np.einsum('ij,ij->i',delta,delta)<(self.radii+.003)**2
        f,s=self.f[test],self.s[test]
        # The module code only reports actual penetrations past a negative
        # threshold. Skip strictly separated expanded boxes, not close pairs.
        active=self.box.plausible(a.data,f,s,0.)
        self.tested+=int(active.sum());self.unpruned+=len(f)
        failures=[]
        for i,j in zip(f[active],s[active],strict=True):
            d=self.dist(i,j)
            allowed=-.00402 if i==self.foot and j==self.original_foot_seat else -.00035
            if d<allowed:
                failures.append((d,m.geom(i).name or f'geom#{i}',m.geom(j).name or f'geom#{j}'))
        return sorted(failures)


class ParityCourt:
    def __init__(self,model):
        self.model=model;self.tolerance=0.
        self.old=CourtClearance(model,articulated=True);self.new=BoxCourt(model)
        self.orig=0.;self.fast=0.;self.states=0

    def distances(self,shadow,*,horizon):
        t=process_time(); a=list(self.old.distances(shadow,horizon=horizon));self.orig+=process_time()-t
        t=process_time(); b=list(self.new.distances(shadow,horizon=horizon));self.fast+=process_time()-t
        self.states+=1
        if a!=b:raise ValueError('Expanded AABB changed actual global signed narrow distances')
        return b


class ParityModule:
    def __init__(self, a):
        self.old=ORIGINAL_MODULE(a);self.new=BoxModule(a)
        self.orig=0.;self.fast=0.;self.states=0

    def at(self,q):
        t=process_time(); a=self.old.at(q);self.orig+=process_time()-t
        t=process_time(); b=self.new.at(q);self.fast+=process_time()-t
        self.states+=1
        if a!=b:raise ValueError('Expanded AABB changed permitted local foot/module distances')
        return b


def signature():
    return _hash(Path(__file__))


def run():
    # Import here so the unchanged legacy replay may also use these classes.
    from . import tt93_live_course as live
    p=live.design(); _,mounted=live.optical.guaranteed()
    old={k:live._read(live.filename(k)) for k in live.MODES}
    proofs=[]; rec=[]
    with mount.builder(mounted),live.mpc.centered(p['home']),live.school.enabled(cameras=False):
        a=live.mpc.arena(width=64,height=48); cad=live.mpc.arena(width=64,height=48,detail='cad')
        strict=ParityCourt(cad.model)
        try:
            def local(venue):
                x=ParityModule(venue);proofs.append(x);return x
            with patch.object(mount,'Clear',local):
                for tag in live.MODES:
                    for i,r in enumerate(old[tag]['rows']):
                        if 'cad' not in r:continue
                        item=p['cards'][i]
                        assert r['assignment']==i and r['id']==item['card']['id']
                        check=live.proof_summary(a,strict,item,r,False)
                        if check!=r['cad']:raise ValueError('The old pinned complete replay did not reproduce')
                        rec.append(dict(id=r['id'],tag=tag,score=r['score']['learner'],global_states=check['global_cad']['samples'],
                                        local_states=check['local_module_samples'],same_full_receipt=True))
                        print('TT93 exact accelerated CAD parity',tag,r['id'],check['global_cad']['samples'],flush=True)
        finally:a.close();cad.close()
    if not rec or sum(r['global_states'] for r in rec)!=strict.states:
        raise ValueError('The strict parities missed archived solver samples')
    out=dict(protocol=_hash(live.PLAN),fixture=_hash(mount.MODEL),accelerator=signature(),comparisons=rec,
             global_check=dict(states=strict.states,old_cpu_s=strict.orig,new_cpu_s=strict.fast,
                               original_narrow=strict.new.unpruned,new_narrow=strict.new.tested),
             local_check=dict(states=sum(p.states for p in proofs),old_cpu_s=sum(p.orig for p in proofs),
                              new_cpu_s=sum(p.fast for p in proofs),original_narrow=sum(p.new.unpruned for p in proofs),
                              new_narrow=sum(p.new.tested for p in proofs)),
             rule='Full unchanged tape physics and CAD sample density. Expanded local geometry and world boxes only exclude distances that cannot enter the untouched narrow signed-distance horizon.')
    _write(OUT,out)
    print(out,flush=True)


if __name__=='__main__':run()

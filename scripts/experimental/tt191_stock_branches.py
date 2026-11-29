"""Screen alternative stock SO-101 branches with a loaded patch-velocity interval."""
from argparse import ArgumentParser
from collections import Counter
from functools import lru_cache
from pathlib import Path
from time import process_time

import mujoco
import numpy as np
from scipy.optimize import least_squares, linprog
from scipy.spatial import cKDTree
from scipy.stats import qmc

from . import tt72_retarget_trajectory as stock
from .tt84_installation_system import dataset
from .tt4_transfer_trial import _hash,_read,_write
from .tt29_rally_physics import NOMINAL_NO_LOAD
from .tt37_bodycoach_windows import Reach
from .tt88_inverse_body import Body

ROOT=Path('artifacts/tt191_stock_branches')
PLAN,OUT=(ROOT / p for p in ('protocol.json','screen.json.gz'))
ARCH=Path('artifacts/tt84_installation_system/protocol.json')
COURSE=Path('artifacts/tt111_fresh_continuation/live-192.json.gz')
MP=stock.mpc
FAMILIES=('folded +','folded -','unlocked +','unlocked -')
LIMIT=-1.10
DURATION=.140
DEPTH=(-1.27,-1.43,-1.59)
PACE=(3.15,3.8)


def kind(q,sign):
    return ('folded ' if q[2]<=LIMIT else 'unlocked ')+('+' if sign>0 else '-')


def windows(o):
    p=np.array(o['p']);v=np.array(o['velocity'])
    for dep in DEPTH:
        eta=(p[1]-dep)/max(1.,-.97*v[1]);b=p+v*eta-np.array([0.,0.,4.905*eta**2]);b[1]=dep
        vi=v-np.array([0.,0.,9.81*eta]); lead=o['air_s']+.065+eta
        if not (.804<=b[2]<=1.28 and eta>=0):continue
        for u in PACE:
            dt=(.58-dep)/(.91*u); net=-dep/(.945*u)
            out=np.array([-.83*b[0]/dt,u,max((.783-b[2])/dt+4.905*dt,(.978-b[2])/net+4.905*net)])
            vec=out-vi; n=vec/np.linalg.norm(vec)
            up=np.array([0.,0.,1.])-n[2]*n;up/=np.linalg.norm(up)
            vn=max(.08,float((out@n+.78*(vi@n))/1.78)); vu=.22+.10*max(0.,out[2])
            yield (b,n,up,np.array([vn,vu]),lead,u)


def strata(row):
    p=np.array(row['p']);v=np.array(row['velocity']);t=(-1.53-p[1])/v[1];x=p[0]+t*v[0]
    if row['height']<1.01 and abs(x)<=.115 and not row['stock_landed']:return 'low-center miss'
    if row['height']<1.033 and .115<abs(x)<.33:return 'low-wing'
    if row['height']>=1.048 and row['stock_landed']:return 'routine paid'
    return None


def seal():
    d=_read(COURSE);natural=list(dataset(d));rng=np.random.default_rng(191039);roster=[];seen=set()
    for k,n in [('low-center miss',12),('low-wing',10),('routine paid',14)]:
        rows=[r for r in natural if strata(r)==k]; kept=0
        for ix in rng.permutation(len(rows)):
            r=rows[ix]
            if r['id'] in seen:continue
            roster.append(dict(r,role=k));seen.add(r['id']);kept+=1
            if kept==n: break
        if kept<min(6,n):raise ValueError(f'Need natural examples in {k}')
    sources=[ARCH,COURSE,Path(__file__),Path('scripts/experimental/tt88_inverse_body.py')]
    book=dict(schema='tt191-stock-branch-torque-1',pins={str(p):_hash(p) for p in sources},ready=d['ready'],offers=roster,
         stance='Stock geometry only. No altered jaws, seats, angle or mount. Branch means signed disc face plus elbow above/below -1.10 rad, not a new actuated degree or a claim that actors never use the alternate sign.',
         stages='Use release-distinct real continuously randomized archived receives, approximately propagated from the same y=-1.10 measured postbounce line at three ordinary contact depths. Match interior face and signed impulse with global atlas starts across both sides of the native elbow range and both blade signs. Exact collision geometry screens poses and finite routes from the normal stock ready. A welded loaded mass model gives an interval of coupled upward and normal patch speed, conditioned on .140s local acceleration, physical power and servo limits. This is neither exact trajectory availability nor a global impossibility proof.',
         geometry=dict(depth=DEPTH,pace=PACE,hard_radius=.058,atlas=2**15,face_error_deg=9,alpha_s=DURATION,
                       interval='All directional torque and servo inequalities are binding within one jointly optimized five-axis velocity. Compare no-load joint-rate box on the same geometry.'),
         gate='Open a native practice comparison only if at least three load-screen qualified low-center cases have a new unlocked elbow route unavailable to folded approaches, with routine loaded support retaining >=90% of baseline folded support. CAD-clean physical paid and ordinarily answered low-center stronger than historical rim play before wider training.')
    if PLAN.exists():raise FileExistsError('Already sealed')
    ROOT.mkdir(exist_ok=True,parents=True);_write(PLAN,book)


class Loaded:
    """Instantaneous rigid-grasp reduction of the original full arm inertia."""
    def __init__(self,a):
        self.body=Body(a);self.m=self.body.m;self.d=self.body.d
        self.jp=self.m.joint('learner_paddle_free');self.gf=self.m.geom('learner_racket').id
        self.grip=int(self.m.eq_obj1id[self.m.equality('tt19_grasp').id]);self.pad=int(self.m.eq_obj2id[self.m.equality('tt19_grasp').id]);
        self.weld=self.m.eq_data[self.m.equality('tt19_grasp').id,3:10].copy()
        self.E=self.body.v[:5];self.F=np.arange(self.jp.dofadr[0],self.jp.dofadr[0]+6)
        self.M=np.empty((self.m.nv,self.m.nv));self.Jp=np.empty((3,self.m.nv));self.Jr=np.empty_like(self.Jp)
        self.blo=self.m.actuator_forcerange[:5,0].copy();self.bhi=self.m.actuator_forcerange[:5,1].copy()

    def items(self,q):
        d,m=self.d,self.m;d.qpos[self.body.p[:5]]=q;d.qvel[:]=0.
        mujoco.mj_kinematics(m,d); j=int(self.jp.qposadr[0]);g=self.grip
        r=d.xpos[g]+d.xmat[g].reshape(3,3)@self.weld[:3]
        d.qpos[j:j+3]=r
        mujoco.mju_mulQuat(d.qpos[j+3:j+7],d.xquat[g],self.weld[3:])
        mujoco.mj_forward(m,d)
        mujoco.mj_fullM(m,d,self.M)
        mujoco.mj_jac(m,d,self.Jp,self.Jr,r,g); hand=np.vstack((self.Jp[:,self.E],self.Jr[:,self.E]))
        mujoco.mj_jac(m,d,self.Jp,self.Jr,r,self.pad);obj=np.vstack((self.Jp[:,self.F],self.Jr[:,self.F]))
        E=np.zeros((m.nv,5));E[self.E]=np.eye(5);E[self.F]=np.linalg.solve(obj,hand)
        M=E.T@self.M@E; bias=E.T@(d.qfrc_bias-d.qfrc_passive)
        damp=E.T@(m.dof_damping[:,None]*E)
        return M,bias,damp


def constraints(M,bias,damp,q,low,high,kp,kv,force_lo,force_hi,span):
    """Exact signed native motor polytope for the stated local dynamics proxy."""
    # Constant local inertia and gravity, accelerating from rest for span.
    # Including physical joint damping is separate from the servo's velocity term.
    A=M/span+damp; d=-force_lo; g=force_hi; D=np.eye(5)
    torque=np.vstack((A,A+np.diag(g/NOMINAL_NO_LOAD),-A,-A-np.diag(d/NOMINAL_NO_LOAD)))
    rhs=np.r_[g-bias,g-bias,d+bias,d+bias]
    ref=(A+np.diag(kv))/kp[:,None]
    bias_ref=q+bias/kp
    torque=np.vstack((torque,ref,-ref));rhs=np.r_[rhs,high-bias_ref,bias_ref-low]
    # Try to arrive from rest with a half-interval joint displacement, within
    # both pose travel and reference history. These nominal limits do not
    # generalize to an earlier, already moving, approach.
    lower=np.maximum(-4.16,2.*(q-high)/span); upper=np.minimum(4.16,2.*(q-low)/span)
    return torque,rhs,list(zip(lower,upper,strict=True))


def interval(loaded,q,J,point,req,low,high,span=DURATION,*,no_load=False):
    mat,base,damp=loaded.items(q)
    A,b,bound=constraints(mat,base,damp,q,low,high,loaded.body.kp,loaded.body.kv,loaded.blo,loaded.bhi,span)
    if no_load:
        A=np.empty((0,5));b=np.empty(0)
    A=np.vstack((np.c_[A,np.zeros(len(b))],np.c_[-J,np.ones(2)]));b=np.r_[b,-req]
    res=linprog([0,0,0,0,0,-1.],A_ub=A,b_ub=b,bounds=[*bound,(-3.,3.)],method='highs')
    if not res.success:return None
    v=res.x[:5];return dict(margin=float(res.x[5]),q_velocity=v.tolist(),patch_mps=(J@v).tolist(),
       demand_nm=((mat/span+damp)@v+base).tolist(),local_prepose=(q-.5*span*v).tolist())


def fit(ik,pt,n,sign,start,family):
    qlo,qhi=ik.low.copy(),ik.high.copy()
    if family.startswith('folded'):qhi[2]=LIMIT
    else:qlo[2]=LIMIT
    cached=None
    def state(q):
        nonlocal cached
        if cached is None or not np.array_equal(q,cached[0]):
            p,R,J,W=ik.frame(q,True);normal=sign*R[:,2];dn=np.cross(W.T,normal).T
            v=pt-p;ax=v@normal;gap=normal@(-J)+v@dn;s=v-ax*normal;r=np.linalg.norm(s)
            dr= (s @ (-J-ax*dn))/(r+1.e-12)
            cached=(q.copy(),ax,r,normal,np.vstack([gap,dr if r>.046 else np.zeros(5),.11*dn,.0015*np.eye(5)]))
        return cached
    def error(q):
        _,ax,r,u,_=state(q)
        return np.r_[ax-.025,max(0.,r-.046),.11*(u-n),.0015*(q-start)]
    res=least_squares(error,np.clip(start,qlo+1.e-8,qhi-1.e-8),jac=lambda q:state(q)[-1],bounds=(qlo,qhi),
                      max_nfev=29,ftol=3.e-4,gtol=1.5e-5)
    _,ax,r,u,_=state(res.x)
    return res.x,float(ax),float(r),float(u@n),float(np.linalg.norm(res.fun))


class Atlas:
    def __init__(self,ik,ready):
        q=qmc.scale(qmc.Sobol(5,scramble=True,seed=191722).random_base2(15),ik.low,ik.high)
        self.maps={}
        for key in ('folded','unlocked'):
            use=(q[:,2]<=LIMIT) if key=='folded' else (q[:,2]>LIMIT)
            pool=q[use];frames=[ik.frame(z) for z in pool]
            p=np.array([v[0] for v in frames]);n=np.array([v[1][:,2] for v in frames]);self.maps[key]={}
            for sign in (-1,1):
                X=np.c_[p+.024*sign*n,.14*sign*n]
                self.maps[key][sign]=(cKDTree(X),pool)
    def prior(self,f,sign,p,n):
        t,x=self.maps[f.split()[0]][sign];_,j=t.query(np.r_[p,.14*n],k=22)
        seeds=[]
        for y in x[j]:
            if all(np.max(abs(y-q))>.27 for q in seeds):seeds.append(y)
            if len(seeds)>=3:break
        return seeds


def check_offer(r,ik,atlas,guard,loaded,ready):
    emp={k:[] for k in FAMILIES};seeds=Counter();window_n=0
    for b,n,up,req,lead,pace in windows(r):
        window_n+=1
        for fam in FAMILIES:
            s=1 if fam.endswith('+') else -1;seen=[]
            for start in atlas.prior(fam,s,b,n):
                q,ax,radius,dot,cost=fit(ik,b,n,s,start,fam)
                if any(np.linalg.norm(q-v)<.08 for v in seen):continue
                seen.append(q);seeds[fam]+=1
                if not (.015<ax<.034 and radius<=.058 and dot>=np.cos(np.deg2rad(9))):continue
                center,R,J,W=ik.frame(q,True)
                off=b-center-s*R[:,2]*(ax-.006);jp=J+np.cross(W.T,off).T
                a=np.stack((n@jp,up@jp))
                raw=interval(loaded,q,a,b,req,ik.low,ik.high,no_load=True)
                dynamic=interval(loaded,q,a,b,req,ik.low,ik.high)
                stand=dynamic['local_prepose'] if dynamic else q
                legal_route=guard.route(ready,q,steps=10) and guard.route(stand,q,steps=5)
                ref_time=float(np.max(abs(q-ready)))/4.16
                natural=bool(ref_time+.085<=lead)
                emp[fam].append(dict(q=q.tolist(),depth=float(b[1]),pace=pace,lead_s=lead,route_clear=legal_route,
                      reference_travel_s=ref_time,after_far_reachable=natural,radial_m=radius,axial_m=ax,
                      face_error_deg=float(np.rad2deg(np.arccos(np.clip(dot,-1.,1.)))),
                      conditional_raw=raw,conditional_loaded=dynamic,patch_requirement_mps=req.tolist(),
                      geometry_cost=cost))
    return dict(offer=r,windows=window_n,distinct_geometric_fits=dict(seeds),families=emp)


def good(row,variant,field='conditional_loaded'):
    return any(v['route_clear'] and v['after_far_reachable'] and v.get(field) and v[field]['margin']>=0.
               for f,rs in row['families'].items() if variant is None or f.startswith(variant) for v in rs)


def measure():
    p=_read(PLAN)
    if any(_hash(Path(k))!=x for k,x in p['pins'].items()):raise ValueError('Archived cases or implementation changed')
    ready=np.asarray(p['ready']); start=process_time(); rows=[]
    with MP.centered(ready):
        a=MP.arena(width=64,height=48,detail='cad')
        try:
            ik=stock.FullPose(a); load=Loaded(a); reach=Reach(a,ready,ready); atlas=Atlas(ik,ready)
            for r in p['offers']:
                row=check_offer(r,ik,atlas,reach,load,ready[:5]);rows.append(row)
                print('TT191',r['id'],r['role'],'geometry',[len(row['families'][f]) for f in FAMILIES],
                      'routed loaded',[good(row,k) for k in ('folded','unlocked')],flush=True)
        finally:a.close()
    summary={}
    for role in dict.fromkeys(r['offer']['role'] for r in rows):
        x=[r for r in rows if r['offer']['role']==role]
        summary[role]=dict(n=len(x),geometry={k:sum(any(r['families'][f] for f in FAMILIES if f.startswith(k)) for r in x) for k in ('folded','unlocked')},
             routed_geometry={k:sum(any(v['route_clear'] and v['after_far_reachable'] for f in FAMILIES if f.startswith(k) for v in r['families'][f]) for r in x) for k in ('folded','unlocked')},
             loaded={k:sum(good(r,k) for r in x) for k in ('folded','unlocked')},
             raw={k:sum(good(r,k,'conditional_raw') for r in x) for k in ('folded','unlocked')},
             new_unlocked=[r['offer']['id'] for r in x if good(r,'unlocked') and not good(r,'folded')])
    g=summary['low-center miss']; s=summary['routine paid']['loaded'];passed=len(g['new_unlocked'])>=3 and s['unlocked']>=.9*s['folded'] and s['unlocked']>0
    _write(OUT,dict(protocol=_hash(PLAN),rows=rows,summary=summary,opens_native=bool(passed),cpu_s=process_time()-start))
    print(summary,'opens native',passed,flush=True)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('stage',choices=('seal','measure'));globals()[p.parse_args().stage]()

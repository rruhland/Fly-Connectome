"""CL565. Native three-flight fitting, exclusively for offline teaching."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import os
import sys
import numpy as np
from . import shift_support as lab, repeat_contact_score as geometry
from .shift_support import engine,worker,cuts,digest
from .impact_contrast import dot,norm,GAIN

ROOT = Path('artifacts/cl565_edge_teacher')
ROLES = ('disk','nominal','plane')
TARGETS = (9978,11008,3081,9131)
DEPTHS = (0.,-.001,.001)
CHECKS = (0.,-.001,.001,-.0005,.0005)
D = 10
ROUNDS = 6


def movements(u,clock,stride,x):
    # Two controls per joint. Early reference displacement, then a change
    # in reference speed around contact with no net change at the cue horizon.
    t = np.arange(len(u))
    w = np.exp(-.5*((t-.40*clock)/(.27*clock))**2)
    w /= w.sum()
    v = np.exp(-.5*((t-clock+2)/2.3)**2)
    v -= w*v[t<clock].sum()/w[t<clock].sum()
    offset = .14*w[None,:,None]*x[:,None,:5]+.017*v[None,:,None]*x[:,None,5:]
    return np.clip(u+offset/stride,-.8,.8)


def residual(r,n,incoming,spin,center,pos,plane):
    # For the plane ablation the material point can be outside the blade.
    n = n*np.where(dot(r,n)<0,-1.,1.)
    tangent = r-dot(r,n)*n
    if plane:
        point,normal = tangent+.006*n,n
    else:
        point,normal = geometry.disk(r,n)
    relative = center+np.cross(spin,point)-incoming
    depart = incoming+GAIN*normal*dot(relative,normal)
    # Each contact can use a different feasible flight duration. Rank velocity
    # against a family of ballistic departures to the middle of the other half.
    time = np.linspace(.42,1.13,32)[:,None]
    choices = (np.array([0.,.70,.78])-pos[:,None,:])/(.91*time)
    choices[:,:,2] += 5.24*time[:,0]
    distance = norm(choices-depart[:,None,:])
    best = choices[np.arange(len(r)),np.argmin(distance,axis=1)]
    return np.column_stack((tangent/.055,(depart-best)/1.1))


def observe(out,pre,plane):
    ap = out['approach']
    hit = ap[:,18]==1
    y = out['legal'].astype(bool)
    assert not (y&~hit).any()
    distance = np.nan_to_num(norm(ap[:,1:4]-ap[:,4:7]),nan=.5)
    err = np.zeros((len(y),6))
    i = np.flatnonzero(hit)
    p = pre[i]
    r = p[:,:3]-ap[i,4:7]
    err[i] = residual(r,ap[i,7:10],p[:,3:6],p[:,9:12],p[:,12:15],p[:,:3],plane)
    assert np.isfinite(err).all()
    cost = np.where(hit,np.minimum(norm(err),15.),20.+distance*5.)
    return err,hit,y,cost


def propose(x,e,h,y,c,scale):
    # All control axes change in paired native probes. Use regularized
    # least squares to learn the local map, ignoring unreadable effects.
    score = (~y).sum(axis=1)*30+c.max(1)+.1*c.mean(1)
    best = int(np.argmin(score))
    base = x[best]
    mats,rhs = [],[]
    for k in range(e.shape[1]):
        mask = h[:,k]
        if not mask[best] or mask.sum()<4:
            continue
        z = x[mask]-base
        effects = e[mask,k]-e[best,k]
        coefs = np.linalg.solve(z.T@z+.12*scale**2*np.eye(D),z.T@effects)
        weight = 1. if not y[best,k] else .65
        mats.append(weight*coefs.T)
        rhs.append(-weight*e[best,k])
    if not mats:
        return base
    a,b = np.vstack(mats),np.concatenate(rhs)
    step = np.linalg.solve(a.T@a+.12*len(mats)*np.eye(D),a.T@b)
    return np.clip(base+step/max(1.,norm(step)/1.65),-3.,3.)


def search(branch,u,clock,stride,role):
    center = np.zeros(D)
    rounds = []
    candidates = []
    for k in range(ROUNDS):
        scale = (.92,.78,.60,.47,.32,.19)[k]
        x = center+np.vstack((np.zeros(D),np.eye(D),-np.eye(D)))*scale
        tape = movements(u,clock,stride,x)
        result = [observe(*branch(tape,dz),role=='plane') for dz in DEPTHS]
        e,h,y,c = [np.stack(v,axis=1) for v in zip(*result,strict=True)]
        rounds.append(dict(x=x.tolist(),error=e.tolist(),hit=h.tolist(),legal=y.tolist(),cost=c.tolist()))
        for i in np.flatnonzero(y.all(axis=1)):
            candidates.append((float(c[i].max()),k,int(i)))
        active = 1 if role=='nominal' else 3
        center = propose(x,e[:,:active],h[:,:active],y[:,:active],c[:,:active],scale)
    ret = dict(rounds=rounds,stable=len(candidates))
    if candidates:
        _,k,i = min(candidates)
        x = np.array(rounds[k]['x'])[i:i+1]
        winner = movements(u,clock,stride,x)
        confirm = [bool(branch(winner,dz)[0]['legal'][0]) for dz in CHECKS]
        assert all(confirm[:3])
        ret.update(pick=[k,i],confirm=confirm,commands=winner[0].tolist())
    return ret


def run(slot):
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0,{core})
    start = process_time()
    advance = engine.native.advance
    files = {ROOT/'PROTOCOL.md',Path(__file__),long.C.L.F.CPP}
    files.update(Path(o.__file__) for o in (geometry,geometry.impact,lab,engine,worker,cuts,cuts.recorder,
        cuts.revise,cuts.live,engine.access,engine.access.stand,engine.native,advance,advance.a,
        t,t.A,long,long.C,long.C.B,long.C.L.F,long.P.cache,long.P.E))
    train = worker.training(files)
    a,hand,sim,stock,guard = engine.access.setup(t,core,np.zeros(3))
    rows = []
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a),patch.object(advance,'LEAD',14):
            for s,p,tick,j,r,h in cuts.cases(slot,files):
                uid = p['card']['id']
                if uid not in TARGETS or j!=p['offers']-1:
                    continue
                assert abs(r['choice']['f'][0])>.25 and r['choice']['f'][2]<.35
                engine.access.relocate(a,s,hand,long,np.zeros(3))
                assert not guard.violations(a.data,update=False) and not s['received'] and not s['latch']
                u = cuts.command(train,p,tick,r)
                args = (np.zeros_like(hand.actor.gain),s['q'],s['prev'],s['ref'],hand.limits[0])
                cut = long.P.cache._Cut(s['state'],False,args)
                def branch(batch,dz):
                    case = cut if not dz else t.A.shifted(a,cut,dz)
                    return advance.extended(a,sim,case,False,batch)
                with engine.native.source.surface(a,sim,engine.LEVELS['regular']):
                    row = dict(id=uid,leg=j,clock=r['clock'],stride=hand.limits[0,:5].tolist())
                    for role in ROLES:
                        row[role] = search(branch,u,r['clock'],hand.limits[0,:5],role)
                        print(slot,uid,role,row[role]['stable'],row[role].get('confirm'),flush=True)
                    rows.append(row)
    finally:
        a.close()
        stock.close()
    assert len(rows)==1
    worker._write(ROOT/f'case-{slot}.json.gz',dict(rows=rows,cpu=process_time()-start,
        pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))

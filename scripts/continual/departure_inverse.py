"""CL366. Local departure sensitivity measured by paired native experiments."""
import os
import sys
from pathlib import Path
from time import process_time
import numpy as np
from . import local_effects as old
from .local_effects import motor,source,access,native,LEVELS,digest,_read,_write

ROOT = Path('artifacts/cl366_departure_inverse')
AXES = np.linalg.qr(np.random.default_rng(366).normal(size=(10,10)))[0]
PROBES = np.vstack([AXES,-AXES])
ROLES = ['base']+[f'probe{i}' for i in range(20)]+['point','corridor']


def apply(u,ref,limits,clock,weights):
    """Bounded pursuit of a perturbed sequence of references."""
    times = np.arange(len(u))+1-clock
    basis = np.stack([np.interp(times,[-14,-7,-2,3],h) for h in ([0,1,0,0],[0,0,1,0])])
    offset = .075*np.einsum('nkj,kt->ntj',np.asarray(weights).reshape(-1,2,5),basis)
    stride,lo,hi = limits[:,:5]
    nominal = np.array(ref[:5])
    actual = np.broadcast_to(nominal,(len(offset),5))
    cmds = np.zeros_like(offset)
    for i,cmd in enumerate(u):
        desired = nominal+stride*cmd
        cmds[:,i] = np.clip((desired+offset[:,i]-actual)/stride,-.8,.8)
        actual = np.clip(actual+stride*cmds[:,i],lo,hi)
        nominal = np.clip(desired,lo,hi)
    return cmds


def goals(x,velocity,sign):
    # Closed-form linear-drag flight to an interior landing. No spin model.
    horizon = np.r_[.65,np.repeat(np.linspace(.40,1.,16),3)]
    depth = np.r_[.68,np.tile([.35,.70,1.05],16)]
    travel = -2.*np.expm1(-.5*horizon)
    lateral = np.clip(x[0]+travel*velocity[0],-.5,.5)
    lateral[0] = .32*sign
    launch = np.column_stack((lateral-x[0],depth-x[1],.78-x[2]+19.62*(horizon-travel)))/travel[:,None]
    net_travel = -x[1]/launch[:,1]
    net_time = -2.*np.log1p(-.5*net_travel)
    net_height = x[2]+net_travel*launch[:,2]-19.62*(net_time-net_travel)
    return launch[0:1],launch[1:][net_height[1:]>=1.07]


def inverse(values,sign):
    base = values[0]
    vel = np.asarray(base['exit'])
    pairs = [(i,(np.subtract(a['exit'],b['exit']))/2)
             for i,(a,b) in enumerate(zip(values[1:11],values[11:21],strict=True))
             if a['hit'] and b['hit']]
    effect = np.zeros((10,3))
    for i,change in pairs:
        effect[i] = change
    jac = AXES.T@effect
    mapping = np.linalg.solve(jac.T@jac+np.eye(3)*.15**2,jac.T)
    options = []
    for targets in goals(base['position'],vel,sign):
        assert len(targets)
        want = targets-vel
        z = want@mapping
        z *= np.minimum(1.,2./np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1.e-12))
        pred = z@jac
        loss = np.sum((pred-want)**2,axis=1)+.15**2*np.sum(z*z,axis=1)
        k = np.argmin(loss)
        options.append(dict(z=z[k].tolist(),want=want[k].tolist(),pred=pred[k].tolist(),pairs=len(pairs)))
    return options


def run(slot):
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long,tt1065_rotary_transfer as body
    from scripts.experimental import tt2161_face_audit as face
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0,{core})
    start = process_time()
    prior = old.ROOT/f'case-{slot}.json.gz'
    files = {ROOT/'PROTOCOL.md',Path(__file__),motor.BANK,body.MODEL,prior,
             Path('scripts/experimental/tt29_rally_rollout.cpp')}
    files.update(Path(o.__file__) for o in (source,old,motor,native,native.source,native.old,native.advance,
                 native.advance.a,old.half_table,access,access.stand,t,t.A,long,body,face))
    saved = _read(prior)
    assert all(digest(k)==v for k,v in saved['pins'].items())
    cases = list(source.cases(slot,files))
    model = motor.Motor(False)
    a,hand,sim,stock,guard = access.setup(t,core,np.zeros(3))
    rows = []
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
            for case,ref in zip(cases,saved['rows'],strict=True):
                s,p,cue,j,r,h = case
                access.relocate(a,s,hand,long,np.zeros(3))
                assert not guard.violations(a.data,update=False)
                assert (p['card']['id'],j,r['clock'])==(ref['id'],ref['leg'],ref['clock'])
                u = np.array(ref['u'][0])
                def evaluate(commands):
                    assert np.abs(commands).max()<=.8
                    with native.source.surface(a,sim,LEVELS['regular']):
                        out = native.branch(t,long,a,sim,hand,s,14,np.ascontiguousarray(commands))
                    return old.measure(out,face)
                hit = ref['outcomes'][0]['hit']
                def issue(z):
                    return apply(u,h['ref'],model.limits,r['clock'],z)
                original = u[None]
                values = evaluate(np.concatenate((original,issue(PROBES))) if hit else original)
                assert values[0]==ref['outcomes'][0]
                if hit:
                    options = inverse(values,r['sign'])
                    values.extend(evaluate(issue([k['z'] for k in options])))
                    branches = len(values)+2*sum(bool(v['side']) for v in values)
                else:
                    options,branches = [],1
                    values *= len(ROLES)
                short = not values[0]['side'] and p['terminal']['reason']=='own_half'
                rows.append(dict(id=ref['id'],leg=j,panel=slot//2,sign=r['sign'],short=short,
                                 outcomes=values,options=options,branches=branches))
                print(slot,len(rows),branches,flush=True)
    finally:
        a.close()
        stock.close()
    _write(ROOT/f'case-{slot}.json.gz',dict(cpu=process_time()-start,rows=rows,
            pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))

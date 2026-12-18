"""CL559. Earlier pan with counter-rotation from measured travel speed."""
from pathlib import Path
import os
import sys
from time import process_time
from unittest.mock import patch
import numpy as np
from . import pan_prefix as prefix,feedback_forks as trial,impact_readout as optical
from .pan_prefix import ROOT,LEAD,cuts
from .feedback_forks import worker,digest,engine

H = trial.H+LEAD
ROLES = ('rolling','coordinated','pan','delayed','reverse')


def signal(x):
    if x is None or x[4]>=-.85:
        return 0
    y = x[0]+x[3]*(1.45+x[1])/(-x[4])
    return -int(np.sign(y)) if abs(y)>.245 else 0


def gain(arm):
    # Learn an average ratio between the two joint axes from earlier
    # observed configurations. Horizontal yaw is the response to preserve.
    with np.load(optical.DATA) as z:
        q = z['q'][(z['a']<=2)&z['won']&np.isfinite(z['q']).all(1)]
    n = arm.pose(q)[:,3:]
    jac = np.array([arm.tangent(x)[3:,[0,4]] for x in q])
    pan,roll = (n[:,1,None]*jac[:,0]-n[:,0,None]*jac[:,1]).T
    return -(pan@roll)/(roll@roll)


def control(role,side,tape,limits,ratio):
    if role=='rolling' or not side:
        return lambda i,q,ref:tape[i]
    stride,lo,hi = limits[:,:5]
    start = LEAD if role=='delayed' else 0
    direction = -side if role=='reverse' else side
    samples = []
    target = None
    def step(i,q,ref):
        nonlocal target
        if target is None:
            target = ref.copy()
        target = np.clip(target+stride*tape[i],lo,hi)
        samples.append(q[0])
        if i<start:
            return tape[i]
        # Pan has reached about .045 rad per tick by the fast encounters.
        # Estimate the angular head start at the wrist using the last four
        # measured increments. Wrist rotation is revised every cycle.
        advance = direction*.18
        observed = direction*np.clip(direction*(samples[-1]-samples[max(0,i-LEAD)]),0.,.21)
        offset = np.array([advance,0.,0.,0.,ratio*observed if role!='pan' else 0.])
        u = tape[i].copy()
        for k in (0,4):
            u[k] = np.clip((target[k]+offset[k]-ref[k])/stride[k],-.8,.8)
        return u
    return step


def inputs(p,t,r,train):
    u = cuts.command(train,p,t+LEAD,r)
    tape = np.vstack([np.array(p['actions'][t:t+LEAD])[:,:5],u])
    assert tape.shape==(H,5)
    return tape


def run(slot):
    sys.setrecursionlimit(6000)
    from scripts.experimental import tt1432_long_cut as long, tt2310_rapid_practice as t
    from scripts.experimental import tt1065_rotary_transfer as body, tt2160_deep_contact as view
    core = sorted(os.sched_getaffinity(0))[slot]
    os.sched_setaffinity(0,{core})
    start = process_time()
    files = {Path(__file__),ROOT/'PROTOCOL.md',body.MODEL,long.C.L.F.CPP,optical.DATA}
    files.update(Path(o.__file__) for o in (prefix,cuts,cuts.recorder,trial,worker,cuts.revise,cuts.live,
        engine,engine.access,engine.access.stand,engine.motor,engine.motor.cam,engine.motor.path,engine.native,
        engine.native.advance,engine.native.advance.a,engine.half_table,body,t,t.A,long,long.C,long.C.B,
        long.C.L.F,long.P.cache,long.P.E,view))
    train = worker.training(files)
    ratio = gain(body.Arm())
    arena,hand,sim,stock,guard = engine.access.setup(t,core,np.zeros(3))
    rows = []
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(arena),patch.object(trial,'H',H):
            for s,p,tick,j,r,h in prefix.cases(slot,files):
                side = signal(h['x'])
                info = dict(id=p['card']['id'],game=int(s['index'][0]),leg=j,signal=side)
                if not side:
                    rows.append(info)
                    continue
                assert not s['received'] and not s['latch'],info
                args = (np.zeros_like(hand.actor.gain),s['q'],s['prev'],s['ref'],hand.limits[0])
                cut = long.P.cache._Cut(s['state'],False,args)
                tape = inputs(p,tick,r,train)
                assert not tape[:LEAD].any()
                def actors():
                    return [control(k,side,tape,hand.limits,ratio) for k in ROLES]
                result,u,q,steps = trial.evaluate(long,sim,arena,cut,actors())
                n = min(steps[0],len(p['obs'])-tick,r.get('recovery',tick+H)-tick)
                np.testing.assert_allclose(q[0,:n],np.array([v[2] for v in p['obs'][tick:tick+n]]),
                                           atol=1.e-10,rtol=0.)
                lateral = engine.half_table.outcome(result['legal'],result['landing'])
                hit = result['approach'][:,18]==1
                engine.check(p,j,dict(side=int(lateral[0]),hit=bool(hit[0])))
                a = np.zeros((len(ROLES),3),bool)
                a[:,0] = result['legal']
                ids = np.flatnonzero(a[:,0])
                if len(ids):
                    for k,dz in enumerate((-.001,.001),1):
                        changed = t.A.shifted(arena,cut,dz)
                        policies = actors()
                        alt,*_ = trial.evaluate(long,sim,arena,changed,[policies[i] for i in ids])
                        a[ids,k] = alt['legal']
                rows.append(dict(info,steps=steps,awards=a.tolist(),hit=hit.tolist(),u=u.tolist(),
                                 q=q.tolist(),checked=n))
                print(slot,j,info['id'],a[:,0].astype(int),flush=True)
    finally:
        arena.close()
        stock.close()
    worker._write(ROOT/f'case-{slot}.json.gz',dict(rows=rows,ratio=float(ratio),cpu=process_time()-start,
        pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files}))


if __name__=='__main__':
    run(int(sys.argv[1]))

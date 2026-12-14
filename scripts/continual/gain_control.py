"""CL021. Causal actuator compensation on replayed motor intentions."""
from functools import lru_cache
from itertools import product
import json
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

import numpy as np
from . import early_recovery as source

ROOT = Path('artifacts/cl021_gain_control')
PLAN = ROOT/'PROTOCOL.md'
OPTIONS = np.array([(0.,0.), *product((.1,.2,3/7),(0.,1.,2.))])
BODIES = (1.,.7)


def step(intent, q, prev, actual, stride, fraction, lead):
    return np.clip((intent + fraction*(intent-q-lead*(q-prev))-actual)/stride,-.8,.8)


@lru_cache(maxsize=2)
def compiled(latch):
    from scripts.experimental import tt1432_long_cut as long
    f = long.C.L.F
    anchor = 'low[motor],high[motor]);'
    assert f.FEEDBACK.count(anchor)==1
    # TT1432 records the nominal issued rate before updating the internal reference.
    # Replace only that rate. Keep the intention separate from the altered reference.
    feedback = f.FEEDBACK.replace(anchor, anchor+"""
                        if (params[95] != 0.) {
                            const double predicted = obs[j] + params[96]*obs[5+j];
                            const double goal = reference[j]+params[95]*(reference[j]-predicted);
                            issued[j] = std::clamp((goal-d->ctrl[motor])/params[15+j],-.8,.8);
                        }""")
    with patch.object(f,'FEEDBACK',feedback):
        return long.compiled.__wrapped__(latch)


def measure(long, sim, cut, latch, tape):
    count = len(OPTIONS)
    trace = np.full((count,120,17),np.nan)
    native = sim.trajectories
    def call(buf,*args,**kwargs):
        params = buf.reshape(count,-1)[:,240:]
        assert not params[:,20:].any()
        params[:,95:97] = OPTIONS
        return native(buf,*args,traces=trace,**kwargs)
    op = compiled(bool(latch))
    with patch.object(sim,'trajectories',call), patch.object(long,'compiled',lambda *_:op):
        result = long.measure(sim.arena,sim,cut,latch,np.repeat(tape[None],count,axis=0))
    return result, trace[:,:40,6:16]


def check(trace, rates, tape, args, limits):
    _, q, prev, ref, stride = args
    hist = trace[:,:,:5]
    valid = np.isfinite(hist).all(2)
    assert valid[:,:12].all() and not np.any(np.diff(valid.astype(int),axis=1)>0)
    np.testing.assert_allclose(hist[:,0],np.tile(q[:5],(len(trace),1)),atol=1e-10)
    intent = ref[:5].copy()
    stride = stride[:5]
    before = []
    for cmd in tape:
        intent = np.clip(intent+stride*np.clip(cmd,-.8,.8),limits[1,:5],limits[2,:5])
        before.append(intent)
    tmp = np.tile(ref[:5],(len(trace),1,1))
    actual = np.concatenate([tmp,trace[:,:-1,5:]],axis=1)
    previous = np.concatenate([np.tile(prev[:5],(len(trace),1,1)),hist[:,:-1]],axis=1)
    issued = step(np.array(before), hist, previous, actual, stride,
                  OPTIONS[:,0,None,None],OPTIONS[:,1,None,None])
    issued[0] = np.clip(tape,-.8,.8)
    diff = abs(issued[valid]-rates[valid]).max()
    assert diff < 1.e-9, diff
    assert np.max(np.abs(rates[valid])) <= .8
    return float(diff), int(valid.sum())


def run():
    start = process_time()
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt1432_long_cut as long, tt2310_rapid_practice as train
    from scripts.experimental.tt4_transfer_trial import _read
    rows, legal, _, _ = source.load()
    a,motor,sim = train.L.setup(0)
    # The isolated rollout copies the model to disable the far racket.
    np.testing.assert_array_equal(sim.model.actuator_gainprm, a.model.actuator_gainprm)
    model, axes = sim.model, sim.axes
    gain, bias = model.actuator_gainprm[axes,0].copy(), model.actuator_biasprm[axes,1:3].copy()
    a.max_steps = 1000000
    data = []
    p = long.P
    with (np.load(source.ROOT/'records.npz') as f, p.T.course(a), train.X.Z.enabled(a),
          p.S.C.NEAR.local.partner.enabled([])):
        for i,r in enumerate(rows):
            pt = _read(Path(r['file']))['points'][r['point']]
            w = pt['windows'][r['leg']]
            args = train.D.args(w,motor,-8)
            cut = p.cache._Cut(f['state'][i], f['received'][i], args)
            start_tick = w['t']-8
            tape = np.pad(np.array(pt['actions'][start_tick:start_tick+40])[:,:5],
                          ((0,r['padded']),(0,0)))
            cases = []
            for g in BODIES:
                model.actuator_gainprm[axes,0] = gain*g
                model.actuator_biasprm[axes,1:3] = bias*g
                result, trace = measure(long,sim,cut,f['latch'][i],tape)
                diff, n = check(trace,result['rates'],tape,args,np.asarray(motor.limits))
                if g == 1.:
                    assert legal[i,0]==result['legal'][0]
                    np.testing.assert_allclose(result['approach'][0],f['approach'][i,0],rtol=0,atol=1e-8)
                    nominal = trace[0,:12,:5]
                delta = abs(trace[:,:12,:5]-nominal).mean((1,2))*1000
                cases.append(dict(won=result['legal'].astype(bool).tolist(),mae_mrad=delta.tolist(),
                                  commands=n,max_error=diff))
            data.append(dict(prefix=r['prefix'],panel=r['panel'],launch=r['launch'],leg=r['leg'],
                             fast=w['ticks'][0]['x'][4]<=-4,bodies=cases))
            if i%10==0:
                print(i,round(process_time()-start,2),flush=True)
        model.actuator_gainprm[axes,0],model.actuator_biasprm[axes,1:3] = gain,bias
    receipt = dict(rows=data, options=OPTIONS.tolist(), bodies=BODIES, code=source.digest(__file__),
                   protocol=source.digest(PLAN), source=source.digest(source.ROOT/'cases.json'),
                   cpu=process_time()-start)
    (ROOT/'native.json').write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n')


if __name__ == '__main__':
    run()

"""CL1814. Fit after-action feedback on old camera trajectories using population rewards."""
import json
from pathlib import Path

import numpy as np

from . import rate_message as motor, cycle_feedback_fit as cycle
from . import landing_play as player, strike_revision as common
from .cycle_feedback_data import cpu, engine, pins, fit

ROOT = Path('artifacts/cl1814_rate_message')
FIT = ROOT/'fit.json'


def inputs():
    modules = (motor,motor.sight,cycle,engine,fit,player,player.fit,common,common.study,common.base.motion)
    return {ROOT/'PROTOCOL.md',Path(__file__),player.FIT,
            *(Path(m.__file__) for m in modules),*common.inputs()}


def prepare(files):
    w = np.array(json.loads(player.FIT.read_bytes())['w'])[None]
    src = []
    for (e,read,old),(panel,f,r) in zip(common.episodes(src),common.study.streams(src),strict=True):
        assert f['seed']==read['seed']==old['seed']==r['seed']
        initial = engine.run.start(1)[0]
        initial[:24] = read['initial'][0]
        msg = motor.summarize(r['trace'],r['detections'])
        x = fit.baseline(e)
        b = player.fit.basis(e)
        side = player.fit.projection(e['frames'])
        current = player.fit.apply(e,x,b,side,w)[0]
        e.update(state=initial,x=x,ordinary=np.array(old['active']['pitch'][0]),message=msg,
                 basis=motor.basis(e['frames']),landing=current,
                 times=[fit.timing.desynchronize(e['p'][0],k) for k in (0,-6,6)])
        yield e
    files.update(src)


def verify(batch,play):
    for e in batch:
        u,_ = play(e['p'][0],e,e['x'][None],e['state'][None].copy())
        np.testing.assert_array_equal(u[0,:,1:4],e['ordinary'])
        common.validate(e,u)


def score(batch,weights,play,sim):
    values = []
    hits = []
    for e in batch:
        residual = weights@e['message']
        a = motor.apply(e['landing'],e['basis'],residual)
        u,q = play(e['p'][0],e,a,np.repeat(e['state'][None],len(a),axis=0))
        common.validate(e,u)
        h = np.stack([sim(p,u,e['setup']) for p in e['times']])
        delta,n = cycle.reward(h,e['deadline'])
        cost = common.base.motion.motion(e,q,u)[0]
        values.append(delta-.53*(cost-cost[0]))
        hits.append(n)
    return np.mean(values,axis=0)-.0005*(weights**2).mean((1,2)),np.sum(hits,axis=0)


def main():
    files = inputs()
    batch = list(prepare(files))
    assert len(batch)==160
    selected = [e for e in batch if e['message'].any()]
    mean = best = np.zeros(motor.SHAPE)
    sigma = np.full(motor.SHAPE,2.25)
    rng = np.random.default_rng(1814001)
    log = []
    with engine.runtime() as (play,sim):
        verify(batch,play)
        for i in range(22):
            z = rng.normal(size=(18,*motor.SHAPE))
            w = np.concatenate(([np.zeros_like(best),best,mean],mean+z*sigma,mean-z*sigma)).clip(-7,7)
            y,n = score(selected,w,play,sim)
            order = np.argsort(-y,kind='stable')
            idx = order[0]
            best = w[idx]
            elite = w[order[:7]]
            mean = .30*mean+.70*elite.mean(0)
            sigma = np.maximum(.08,.4*sigma+.6*elite.std(0))
            row = dict(i=i,base=int(n[0]),best=int(n[idx]),value=float(y[idx]),cpu=cpu())
            log.append(row)
            print(row,flush=True)
    messages = np.array([e['message'] for e in selected])
    fit_data = dict(w=best,mean=messages.mean(0),n=len(selected),samples=messages,history=log,
                    pins=pins(files),cpu=cpu())
    with FIT.open('x') as fp:
        fp.write(json.dumps(fit_data,allow_nan=False,default=lambda a:a.tolist())+'\n')


if __name__=='__main__':
    main()

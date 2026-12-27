"""CL1698. Evaluate shared early motor choices across opposite spin."""
import gzip
import json
from pathlib import Path

import numpy as np

from . import branch_rates as fit, retained_effect_film as film
from .branch_rates import motor, ref, run, src, timing, prior

ROOT = Path('artifacts/cl1698_spin_options')
SPINS = (-8.,8.)
TIMES = (0,-6,6)
EARLY = np.vstack((np.zeros((1,3)),np.concatenate(
    [s*np.vstack([np.ones(3),np.eye(3)]) for s in (-12.,-6.,6.,12.)])))
LATE = [0.,3.,6.,9.,12.]


def options():
    rng = np.random.default_rng(169800)
    shared = rng.normal(size=(32,5,1))
    separate = rng.normal(size=(32,5,3))
    d = (shared+.55*separate)*rng.uniform(2.,8.,size=(32,1,1))
    d[:6] = np.array([[s]+[0]*(5-1) for s in (-4.,-8.,-12.,-16.,-20.,-24.)])[:,:,None]
    return np.vstack((np.zeros((1,5,3)),d,-d)).clip(-20,20)


def branch(e):
    i,_ = fit.evidence(e['frames'])
    start = e['r']['start']
    x = fit.baseline(e)
    offsets = options()
    a,b = len(EARLY),len(offsets)
    xx = np.broadcast_to(x,(a,b,*x.shape)).copy()
    xx[:,:,:i,2::11] += EARLY[:,None,None,:]
    z = prior.basis(range(len(x)-i),LATE)
    xx[:,:,i:,2::11] += z@offsets
    return i,xx.reshape(a*b,*x.shape)


def evaluate(play,sim,e,bank):
    p = e['p'][0]
    seed = e['r']['seed']
    out = dict(seed=seed,level=p[109],start=e['r']['start'])
    if not e['frames']:
        assert out['start'] is None
        return out
    i,x = branch(e)
    m = np.repeat(bank,len(x),axis=0)
    u,q = play(p,e,x,m)
    motor.check_commands(e,u)
    np.testing.assert_array_equal(e['tape'],u[0])
    h = sim(p,u[:1],e['setup'])[0]
    np.testing.assert_allclose(h[h[:,3]>0,:5],np.array(e['r']['expected']).reshape(-1,5),rtol=0,atol=1.e-7)
    bank[:] = m[:1]
    a,b = len(EARLY),len(options())
    tape = u.reshape(a,b,-1,5)
    assert np.all(tape[:,:,:i+out['start']]==tape[:,:1,:i+out['start']])
    ids = []
    for moves in tape:
        ids.append(sorted(np.unique(moves.reshape(b,-1),axis=0,return_index=True)[1].tolist()))
    counts = []
    for spin in SPINS:
        for t in TIMES:
            pp = timing.desynchronize(p,t)
            pp[138] = spin
            y = sim(pp,u,e['setup'])
            counts.append([run.fit.prev.count(y,e['deadline'],mm) for mm in (45,50)])
    v = np.array(counts).reshape(2,3,2,a,b)
    out.update(at=i,distinct=ids,counts=v.tolist(),
               measured=fit.turns(q[:,out['start']:e['stop']+1]).reshape(a,b).tolist())
    return out


def maxima(v):
    """v[spin, opening, continuation], already minimized over timing."""
    both = v.sum(0)
    worst = v.min(0)
    later = v.max(-1)
    single = v.max((1,2))
    def pair(s,t):
        return int(np.max(s)),int(np.max(t))
    return dict(original=pair(both[0,0],worst[0,0]),
                same_late=pair(both[0],worst[0]),
                split_late=pair(later[:,0].sum(),later[:,0].min()),
                common=pair(both,worst),
                split=pair(later.sum(0),later.min(0)),
                independent=pair(single.sum(),single.min()))


def summary(rows,mm,robust):
    result = {}
    for name,flag in [('weak',False),('lively',True)]:
        b = [r for r in rows if (r['level']>.7)==flag]
        j = int(mm==50)
        values = []
        room = []
        for r in b:
            if r['start'] is None:
                values.append(maxima(np.zeros((2,1,1),int)))
                continue
            n = np.array(r['counts'])[:,:,j]
            v = n.min(1) if robust else n[:,0]
            values.append(maxima(v))
            # Best opening's smaller number of distinct viable continuations
            # under the two signs, compared with the original opening.
            caps = []
            for i,idx in enumerate(r['distinct']):
                t = v[:,i,idx]
                caps.append([min((t>=k).sum(1)) for k in (1,2,3)])
            room.append([caps[0],np.max(caps,axis=0)])
        result[name] = dict(n=len(b),active=len(room),room=np.sum(room,axis=0).tolist(),
                **{k:np.sum([r[k] for r in values],axis=0).tolist() for k in values[0]})
    return result


def main():
    files = [Path(__file__),ROOT/'PROTOCOL.md',fit.FIT,Path(fit.__file__),Path(motor.__file__),
             Path(prior.__file__),Path(timing.__file__),*run.sources()]
    rows = []
    with fit.runtime() as (play,sim):
        for panel in film.PANELS:
            for history in film.histories(files,panel):
                bank = run.start(1)
                for e in history:
                    rows.append(evaluate(play,sim,e,bank))
                print(panel,len(rows),ref.job.cpu(),flush=True)
    stats = {str(mm)+suffix:summary(rows,mm,flag) for mm in (45,50)
             for suffix,flag in (('floor',True),('nominal',False))}
    print(stats['45floor'])
    with (ROOT/'results.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(dict(stats=stats,rows=rows,early=EARLY.tolist(),
                late=options().tolist(),pins=src.pins(files),cpu=ref.job.cpu()),allow_nan=False).encode(),mtime=0))


if __name__=='__main__':
    main()

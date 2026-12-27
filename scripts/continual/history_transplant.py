"""CL1682. Chronological response transplants between paired installations."""
import gzip
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import recourse_factor as probe, opening_tree_play as active
from . import contact_span_screen as span, drop_timing as time
from .contact_span import run,law,fork,motor,prior,src,ref

ROOT = Path('artifacts/cl1682_history_transplant')
NAMES = ('own','same','other1','other3','swap','reset','snapshot','fixed')


def memories(bank):
    assert bank.shape==(4,600)
    states = np.stack([bank[0],bank[2],bank[1],bank[3],bank[0],run.start(1)[0]])
    span.swap(states[4])
    return states


def clips(files):
    w = np.array(json.loads(run.BASE.read_bytes())['models']['free']['w'])
    for g in range(4):
        path = active.path(g,'tree')
        files.extend((path,active.ROOT/f'cost-tree-{g}.json',active.ROOT/f'check-{g}.json'))
        rows = json.loads(gzip.decompress(path.read_bytes()))[:-1]
        with patch.object(time,'play',active):
            material = time.capture(g,'tree')
        history = []
        for r,z in zip(material,rows,strict=True):
            assert r['seed']==z['seed']
            e = run.example(r,z,'fresh',True,w)
            p = np.array(r['params'])
            e.update(p=p,setup=law.calibration('constant',p[109],2.,0.))
            history.append(e)
        yield history


def commands(play,fit,e,incoming):
    p,r = e['p'],e['r']
    state = memories(incoming)
    if e['frames']:
        leaf = active.fit.decide(fit['tree'],[np.mean(e['origin']),e['frames'][0]['choice']['originalH']])
        a,b = leaf['a'],leaf['b'][int(e['cut']<e['stop'] and e['ratio']>fit['threshold'])]
        k = e['cut']-r['start']
    else:
        a,b,k = 0,0,0
    early,late = prior.repertoire()
    x = prior.rates(e,early[[a]],late[[b]])
    u,_ = play(p,e,np.repeat(x,len(state),axis=0),state)
    snapshot,_ = play(p,e,x,incoming[:1].copy(),learning='snapshot')
    base = run.start(1)
    fixed,_ = play(p,e,x,base.copy(),learning='fixed')
    masks = probe.masks(len(e['frames']),k)
    args = probe.intervene(x[0],probe.body(base[0]),masks)
    v,_ = play(p,e,args,np.repeat(incoming[:1],len(masks),axis=0))
    np.testing.assert_array_equal(u[0],e['tape'])
    np.testing.assert_array_equal(u[0],v[0])
    np.testing.assert_array_equal(fixed[0],v[-1])
    tapes = np.concatenate((u,snapshot,fixed,v))
    motor.check_commands(e,tapes)
    return tapes,state[0]


def trial(play,sim,fit,e,bank):
    u,next_state = commands(play,fit,e,bank)
    r,p = e['r'],e['p']
    def count(y,mm=45):
        return run.fit.prev.count(y,e['deadline'],mm)
    y = sim(p,u,e['setup'])
    target = np.array(r['expected']).reshape(-1,5)
    np.testing.assert_allclose(y[0,y[0,:,3]>0,:5],target,atol=1.e-7,rtol=0)
    score = count(y)
    shifted = [count(sim(time.desynchronize(p,k),u,e['setup'])) for k in (-6,6)]
    table = dict(seed=r['seed'],group=r['group'],offer=r['offer'],level=p[109],
                hits=score.tolist(),floor=np.minimum(score,np.minimum(*shifted)).tolist(),
                lo=count(y,40).tolist(),hi=count(y,50).tolist(),
                changed=(u!=u[0]).any(axis=(1,2)).tolist(),
                second=y[:,1,:5].tolist(),body=[probe.body(x).tolist() for x in bank])
    return table,next_state


def summary(rows):
    n = np.array([r['hits'] for r in rows])
    d = n-n[:,:1]
    return dict(hits=n.sum(0).tolist(),first=(n>0).sum(0).tolist(),
            gained=d.clip(min=0).sum(0).tolist(),lost=(-d).clip(min=0).sum(0).tolist(),
            **{k:np.array([r[k] for r in rows]).sum(0).tolist() for k in ('lo','hi','floor','changed')})


def main():
    files = [Path(__file__),ROOT/'PROTOCOL.md',active.ROOT/'fit.json',run.BASE,
             time.sim.CPP,time.sim.FIT,time.sim.CPP.with_suffix('.cjs'),fork.CONTACT,
             *(Path(m.__file__) for m in (time,time.ref,time.sim,active,active.fit,probe,prior,span,motor,law,fork)),
             *run.sources()]
    fit = json.loads((active.ROOT/'fit.json').read_bytes())
    cases = list(clips(files))
    memory = run.start(4)
    rows = []
    with run.runtime() as play,law.runtime(fork) as sim:
        for j in range(6):
            nxt = memory.copy()
            for g,batch in enumerate(cases):
                assert batch[j]['r']['offer']==j
                entry,nxt[g] = trial(play,sim,fit,batch[j],memory[g^np.arange(4)])
                rows.append(entry)
            memory = nxt
    stats = summary(rows)
    assert len(rows)==24 and stats['hits'][0]==31
    print({k:v[:8] for k,v in stats.items()})
    out = dict(names=NAMES,stats=stats,rows=rows,cpu=ref.job.cpu(),pins=src.pins(files))
    with (ROOT/'results.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(out,allow_nan=False).encode(),mtime=0))


if __name__=='__main__':
    main()

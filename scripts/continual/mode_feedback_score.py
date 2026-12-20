"""CL659. Verify every branch and run single-label prequential comparisons."""
from pathlib import Path
import sys
from time import process_time
import numpy as np
from . import bridge_score as audit,mode_feedback as job,mode_value as value
from .mode_feedback import ROOT,panel,model
from .bridge_score import check,engine,pins,worker,digest


def verify(files):
    path = model.ROOT/'results.json'
    files.add(path)
    d = worker._read(path)
    assert d['passed'] and all(digest(k)==v for k,v in d['pins'].items())
    train,limits = worker.training(files),engine.motor.Motor(False).limits[:,:5]
    bank = job.Readout(files,limits)
    rows,cpu = [[],[]],0.
    seen = bank.train|{r['id'] for r in d['rows']}
    for slot in range(4):
        src = ROOT/f'case-{slot}.json.gz'
        files.add(src)
        run = worker._read(src)
        assert all(digest(k)==v for k,v in run['pins'].items())
        cpu += run['cpu']
        for r,case in zip(run['rows'],panel.cases(slot,files),strict=True):
            assert r['slot']==slot and r['id'] not in seen
            rows[slot//2].append(check(r,case,train,limits,bank))
    assert sum(map(len,rows))==188
    assert {r['id'] for r in rows[0]}.isdisjoint({r['id'] for r in rows[1]})
    for group in rows:
        group.sort(key=lambda r:(r['game'],r['leg']))
        assert set(r['game'] for r in group)==set(range(24))
        assert len({(r['game'],r['leg']) for r in group})==len(group)
    return d['rows'],rows,cpu


def arrays(design,rows):
    x = np.stack([design(r['key']) for r in rows])
    g = np.array([r['game'] for r in rows])
    a = np.array([r['awards'][1:] for r in rows])
    return x,g,a


def compare(a,b):
    z = np.r_[tuple(np.subtract(r['scores'],s['scores']) for r,s in zip(a,b,strict=True))]
    gains = [r['legal']-s['legal'] for r,s in zip(a,b,strict=True)]
    delta = int(z.sum())
    after = delta-int(max(0,z.max()))
    stable = sum(r['stable']-s['stable'] for r,s in zip(a,b,strict=True))
    return dict(delta=delta,stable=stable,panels=gains,without_best=after,
                passed=delta>=3 and min(gains)>0 and after>0 and stable>=0)


def test(prior,data,mode):
    x,g,a = data
    _,trace = value.stream(prior,x,g,lambda j,i:a[j,i,0],mode)
    idx = np.array([r[0] for r in trace])
    picked = a[np.arange(len(a)),idx]
    y = picked[:,0]
    np.testing.assert_array_equal(y,[r[-1] for r in trace])
    return dict(trace=trace,legal=int(y.sum()),stable=int(picked.all(1).sum()),
        blocks=[int(y[(g//6)==i].sum()) for i in range(4)],changed=int((idx!=0).sum()),
        scores=np.bincount(g,weights=y).astype(int).tolist(),saved=int((y&~a[:,0,0]).sum()),
        lost=int((~y&a[:,0,0]).sum()),counts=np.bincount(idx,minlength=len(value.ACTIONS)).tolist())


def stochastic(prior,panels):
    scores = {}
    for rule in ('greedy','square','uniform'):
        results = []
        for i,(x,g,a) in enumerate(panels):
            other,_,held = panels[1-i]
            observations = []
            for seed in range(1 if rule=='greedy' else 64):
                draws = np.random.default_rng([659,i,seed]).random(len(x))
                final,trace = value.stream(prior,x,g,lambda j,k:a[j,k,0],'online',rule=rule,draws=draws)
                policy = final.read(other).argmax(1)
                observations.append([sum(r[-1] for r in trace),int(held[np.arange(len(held)),policy,0].sum())])
            results.append(dict(n=len(observations),mean=np.mean(observations,0).tolist(),
                                sd=np.std(observations,0).tolist(),scores=observations))
        scores[rule] = results
    return scores


def analyze(train,rows):
    design = value.Design(np.array([r['key'] for r in train]))
    x,_,a = arrays(design,train)
    y = a[:,:,0].astype(float)
    rng = np.random.default_rng(659)
    practice = value.Regression(x,y)
    cold = value.Regression(x[:0],y[:0])
    scramble = value.Regression(x,np.stack([rng.permutation(v) for v in y]))
    panels = [arrays(design,r) for r in rows]
    records = {}
    for name,prior,mode in (('online',practice,'online'),('center',practice,'center'),('reset',practice,'reset'),
            ('frozen',practice,'frozen'),('cold',cold,'online'),('permuted',scramble,'online'),
            ('shuffled',scramble,'frozen')):
        records[name] = [test(prior,data,mode) for data in panels]
        print(name,[(v['legal'],v['stable'],v['changed']) for v in records[name]],flush=True)
    c = {k:compare(records['online'],records[k]) for k in ('center','frozen','reset','cold','permuted')}
    learned = (all(c[k]['delta']>0 for k in c) and c['center']['passed'] and c['frozen']['passed'])
    acq = compare(records['frozen'],records['center'])
    acquired = acq['passed'] and compare(records['frozen'],records['shuffled'])['delta']>0
    print(learned,acquired,c,acq)
    variants = stochastic(practice,panels)
    print({k:[s['mean'] for s in v] for k,v in variants.items()})
    return dict(records=records,comparisons=c,acquisition=acq,learned=learned,acquired=acquired,variants=variants)


def report():
    sys.setrecursionlimit(6000)
    start = process_time()
    files = {Path(m.__file__) for m in (audit,job,value,model,panel)}|{Path(__file__),engine.motor.BANK}
    train,rows,cpu = verify(files)
    out = analyze(train,rows)
    worker._write(ROOT/'results.json',dict(panels=rows,**out,cpu=cpu+process_time()-start,pins=pins(files)))


if __name__=='__main__':
    report()

"""CL632. Check public command reconstruction and count usable directional evidence."""
from pathlib import Path
import sys
from time import process_time
import numpy as np
from . import braking_credit as job
from .braking_credit import ROOT,engine,worker,cuts,digest


def check(row,case,train,limits,coef):
    s,p,tick,j,r,h = case
    key = np.r_[r['choice']['f'],r['choice']['key']]
    assert (row['id'],row['leg'],row['key'],row['game'])==(p['card']['id'],j,key.tolist(),int(s['index'][0]))
    engine.check(p,j,dict(side=row['side'][0],hit=row['hit'][0]))
    tape = cuts.command(train,p,tick,r)
    np.testing.assert_array_equal(coef,row['coef'])
    np.testing.assert_array_equal(np.asarray(row['awards'])[:,0],np.asarray(row['side'])!=0)
    stride,lo,hi = limits
    for b,n,u,q in zip(coef,row['steps'],row['u'],row['q'],strict=True):
        ref = s['ref'][:5].copy()
        np.testing.assert_array_equal(q[0],h['q'])
        act = job.Actor(tape,b,limits)
        for k in range(n):
            command = act(k,np.asarray(q[k]),ref)
            if not np.array_equal(command,u[k]):
                raise ValueError((row['id'],j,k,command,u[k]))
            ref = np.clip(ref+stride*command,lo,hi)
        assert not np.any(u[n:])
    return {k:v for k,v in row.items() if k not in ('coef','q','u')}


def stats(rows):
    a = np.array([r['awards'] for r in rows],bool)
    y = a[:,:,0]
    base = y[:,0]
    assert not a[base,:,1:].any()
    plus,minus = np.split(y[:,1:],2,axis=1)
    diff = plus!=minus
    stable = a.all(2).any(1)
    return dict(n=len(rows),base=int(base.sum()),saves=int((~base&y.any(1)).sum()),
                stable=int(stable.sum()),any_harm=int((base&~y.all(1)).sum()),
                directional_saves=int(diff[~base].sum()),directional_losses=int(diff[base].sum()),
                both_harm=int((~plus[base]&~minus[base]).sum()),
                branches=int(y.size+2*y[~base].sum()))


def support(rows):
    groups = [stats(group) for group in (rows,[v for v in rows if v['game']<12],
                                        [v for v in rows if v['game']>=12])]
    return groups,groups[0]['stable']>=5 and all(d['stable'] for d in groups)


def initialize(files):
    files.update([Path(__file__),Path(job.__file__),engine.motor.BANK])
    return worker.training(files),engine.motor.Motor(False).limits[:,:5]


def load(path,files):
    files.add(path)
    d = worker._read(path)
    assert all(digest(k)==v for k,v in d['pins'].items())
    return d


def report():
    sys.setrecursionlimit(6000)
    start = process_time()
    files = set()
    train,limits = initialize(files)
    rows,cpu = [],0.
    for slot in range(4):
        d = load(ROOT/f'training-{slot}.json.gz',files)
        cpu += d['cpu']
        for row,case in zip(d['rows'],cuts.cases(slot,files),strict=True):
            assert row['slot']==slot
            rows.append(check(row,case,train,limits,job.population()))
    groups,passed = support(rows)
    assert len(rows)==93 and groups[0]['base']==69
    print(groups,passed)
    worker._write(ROOT/'support.json',dict(rows=rows,groups=groups,passed=passed,
        cycles=sum(sum(r['steps']) for r in rows),cpu=cpu+process_time()-start,
        pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files}))


if __name__=='__main__':
    report()

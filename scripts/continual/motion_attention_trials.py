"""CL404. Test joint actions on the same earned opportunities as CL400."""
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch
import sys
import numpy as np
from . import motion_attention as model,motion_attention_fit as fit
from .motion_attention_fit import ROOT,trial,cuts,job,digest,_read,_write
from .motion_attention import ROLES


def issue(train,k):
    ids,keys,values = train
    u = []
    start = perf_counter_ns()
    for role in ROLES[1:]:
        a,b = (keys[::16],values[::16]) if role=='small' else (keys,values)
        u.append(model.recall(a,b,k,role))
        if role=='affine':
            latency = perf_counter_ns()-start
    return u,latency


def run(slot):
    source = trial.ROOT/f'case-{slot}.json.gz'
    files = {Path(__file__),Path(model.__file__),Path(fit.__file__),Path(trial.__file__),source}
    train = fit.load(files)
    train_ids = set(train[0][:,0])
    original = _read(source)
    assert all(digest(k)==v for k,v in original['pins'].items())
    rows = iter(original['rows'])
    meta = []
    def inputs(player,arm,shift,h,r):
        return r
    def commands(player,h,r):
        row = next(rows)
        assert row['id'] not in train_ids and row['sign']==r['sign']
        k = np.r_[trial.forecast(player,h,r),r['sign']]
        u,latency = issue(train,k)
        meta.append((k.tolist(),latency))
        return np.stack([row['u'][0],*u])
    def save(path,d):
        assert next(rows,None) is None
        for r,prior,(k,latency) in zip(d['rows'],original['rows'],meta,strict=True):
            assert (r['id'],r['leg'])==(prior['id'],prior['leg'])
            assert r['outcomes'][0]==prior['outcomes'][0]
            r.update(query=k,ns=latency)
        for f in files:
            d['pins'][str(f.resolve().relative_to(Path.cwd()))] = digest(f)
        _write(path,d)
    with patch.multiple(job,ROOT=ROOT,source=cuts,requests=inputs,commands=commands,_write=save):
        job.run(slot)


if __name__=='__main__':
    run(int(sys.argv[1]))

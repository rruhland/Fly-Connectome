"""CL406. Interleaved native trials on public input histories with matched change points."""
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch
import sys
import numpy as np
from . import motion_attention_trials as base,velocity_stream as model
from .motion_attention_trials import fit,cuts,job,digest,_read,_write
from .velocity_stream import ROLES

ROOT = Path('artifacts/cl406_velocity_stream')


def schedule(panel,files):
    stream = sorted(r for i in range(2*panel,2*panel+2) for r in cuts.points(i,files))
    assert [i for i,p,req in stream]==list(range(24))
    prior = model.START
    rows = {}
    for i,p,req in stream:
        delta = (1-2*panel)*(.1,-.1,0.,.1)[i//6]
        for t,(j,r) in req.items():
            packets = []
            for _,x,_,_ in p['obs'][t:t+11]:
                v = None
                if x is not None:
                    v = np.array(x,dtype=float)
                    v[3:] *= 1.+delta
                packets.append(v)
            assert packets[0] is not None and len(packets)==11
            log,prior = model.history(prior,packets)
            rows[p['card']['id'],j] = dict(log=log.tolist(),first=packets[0].tolist(),i=i,factor=1.+delta)
    return rows


def inputs(files,slot):
    files.update(Path(m.__file__) for m in (base,fit,model,model.motor,model.cam))
    files.add(Path(__file__))
    source = base.ROOT/f'case-{slot}.json.gz'
    files.add(source)
    orig = _read(source)
    assert all(digest(k)==v for k,v in orig['pins'].items())
    schedules = schedule(slot//2,files)
    ids,keys,values = fit.load(files)
    train = keys[::16],values[::16]
    for ref,(_,p,t,j,r,h) in zip(orig['rows'],cuts.cases(slot,files),strict=True):
        uid = p['card']['id']
        assert (ref['id'],ref['leg'])==(uid,j) and uid not in ids[:,0]
        yield ref,schedules[uid,j],train,h,r


def run(slot):
    files = set()
    src = list(inputs(files,slot))
    meta = iter(src)
    def fetch(player,arm,shift,h,r):
        return r
    def issue(player,h,r):
        ref,v,train,obs,req = next(meta)
        assert h['x']==obs['x'] and r==req
        log = np.array(v['log'])
        first = np.array(v['first'])
        start = perf_counter_ns()
        u = model.commands(player.observer,train,np.array(h['x']),r['sign'],first,log)
        v['ns'] = perf_counter_ns()-start
        if slot>=2:
            np.testing.assert_array_equal(u[0],ref['u'][base.ROLES.index('small')])
        return u
    def check(p,j,o):
        pass
    def save(path,d):
        assert next(meta,None) is None
        for r,(ref,v,*_) in zip(d['rows'],src,strict=True):
            assert (r['id'],r['leg'])==(ref['id'],ref['leg'])
            if slot>=2:
                assert ref['outcomes'][base.ROLES.index('small')]==r['outcomes'][0]
            r.update(v)
        for f in files:
            d['pins'][str(f.resolve().relative_to(Path.cwd()))] = digest(f)
        _write(path,d)
    with patch.multiple(job,ROOT=ROOT,source=cuts,requests=fetch,commands=issue,check=check,_write=save):
        job.run(slot)


if __name__=='__main__':
    run(int(sys.argv[1]))

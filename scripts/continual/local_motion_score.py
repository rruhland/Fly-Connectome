"""CL211. Evaluate behavior of a local response model under intervention."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np
from . import motion_effect as effect,local_motion as memory,interval_limit as measured
from .motion_effect import practice,digest,_read,_write

ROOT = Path('artifacts/cl211_local_motion')


def passes(r,key):
    for g in r['archives']:
        for t in ('actual','common'):
            m = g[t][key]
            if m['local']['mean']>=min(.8*m['zero']['mean'],m['varied']['mean'],
                                     m['nearest']['mean'],m['global']['mean']):
                return False
    return r['probes'][0]['local']['auc']>=.8


def report():
    prior = effect.ROOT/'results.json'
    secant = measured.ROOT/'results.json'
    ref = _read(prior)
    assert all(digest(k)==v for s in (ref,_read(secant)) for k,v in s['pins'].items())
    _,_,q,_,r,_,_,files = practice.prior.samples()
    ids = np.array(ref['train'])
    start = process_time()
    models = {mode:memory.Memory(mode) for mode in ('nearest','global','local')}
    for m in models.values():
        for i in ids:
            m.update(q[i,i%9],r[i,i%9])
    times = {key:0. for key in models}
    run = effect.rollout

    def evaluate(base,*args):
        values = run(base,*args)
        for k,v in models.items():
            begin = process_time()
            values.update(run({k:v},*args))
            times[k] += process_time()-begin
        return values

    with patch.object(effect,'rollout',evaluate):
        result = effect.report()
    assert result['train']==ref['train']
    for a,b in zip(result['archives'],ref['archives'],strict=True):
        assert a['n']==b['n']
        for k in ('center','face','speed'):
            np.testing.assert_allclose(a['actual'][k]['varied']['mean'],b['actual'][k]['varied']['mean'])
    result['passed'] = [key for key in ('center','face','speed') if passes(result,key)]
    result.update(cpu=process_time()-start,prediction_cpu=times)
    files.update([prior,secant,Path(__file__),ROOT/'PROTOCOL.md',Path(memory.__file__)])
    result['pins'].update({str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})
    return result


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['passed'],r['cpu'],r['prediction_cpu'])
    for p in r['probes']:
        print(p['n'],[p[k]['auc'] for k in ('nearest','global','varied','local')])
    for g in r['archives']:
        for clock in ('actual','common'):
            for k,v in g[clock].items():
                print(clock,k,np.round([v[m]['mean'] for m in ('zero','nearest','global','varied','local')],5))

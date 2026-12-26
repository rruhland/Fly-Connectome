"""CL1591. Stress the delivered movement with resampled Desk actuator responses."""
from hashlib import sha256
import gzip
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import step_scale as scale, position_play as active, flight_exchange as archive
from . import wrist_rounding as wrist
from .step_scale import ref
from .position_play import job, fit

ROOT = Path('artifacts/cl1591_arm_tolerance')
N = 64
SIGNS = (-1,0,1)


def responses():
    raw = ref.arm.logs.recorded()
    source = json.loads((ref.ROOT/'results.json').read_bytes())
    assert sha256(raw.encode()).hexdigest()==source['digest']
    original = np.array(source['fits']['original'])
    elbow = np.array(source['fits']['elbow'])
    data = list(ref.records(raw))
    assert [int(d[0]) for d in data]==list(range(41,59))
    rng = np.random.default_rng(159100)
    samples = rng.integers(0,10,(N,10))
    shapes = []
    for sample in [np.arange(10),*samples]:
        model = scale.Fit(original,False)
        for j in sample:
            _,u,q,*_ = data[j]
            model.learn(u,q)
        w = original.copy()
        w[:,:8] += model.coefficients()
        shapes.append(w)
    base = json.loads((scale.ROOT/'results.json').read_bytes())['coefficients']['linear']
    np.testing.assert_allclose(shapes[0][:,:8]-original[:,:8],base,rtol=0,atol=1.e-10)
    errors = []
    for k,u,q,*_ in data[10:]:
        x = ref.basis(u)
        predicted = np.diff(np.array([ref.predict(x,w) for w in [elbow,*shapes]]),axis=1)
        center,linear = predicted[:2]
        means = np.diff(q,axis=0)
        lo,hi = np.quantile(predicted[2:],[.05,.95],axis=0)
        within = (means>=lo)&(means<=hi)
        errors.append((k,scale.masks(u),within,abs(center-means),abs(linear-means),hi-lo))
    report = {}
    for name in ('all','held','turn','early'):
        a,b,c,d = [np.concatenate([v[j][v[1][name]] for v in errors]) for j in range(2,6)]
        report[name] = dict(n=len(a),covered=int(a.sum()),elbow=float(b.mean()),
                           linear=float(c.mean()),width=float(d.mean()))
    return np.array(shapes),samples,report,source['digest']


def capture(g,path):
    def condition(g,*args):
        return job.condition(g,'uniform','instant',[])
    with (active.config('mixed'),patch.multiple(archive.active,path=lambda *args:path,condition=condition)):
        return archive.capture(g,'mixed','base')


def rows(files):
    for g in range(4):
        for mode in ('base','carry','always'):
            if mode=='always' and g!=2:
                continue
            p = active.path(g,'mixed',mode) if mode!='always' else active.varied.path(g,mode)
            files.append(p)
            archive_rows = capture(g,p)
            if mode!='always':
                for r in archive_rows:
                    yield mode,r
            if g==2 and mode!='carry':
                # Same complete mechanical history through read 1 of offer 1.
                for source in ('actual','changed'):
                    slot = int(mode=='always')
                    path = wrist.FILES[slot] if source=='actual' else wrist.ROOT/f'branch-{slot}.json.gz'
                    files.append(path)
                    earlier,z = wrist.read(path)[:2]
                    pre,row = wrist.read(p)[:2]
                    assert pre==earlier
                    assert all(z[key]==row[key] for key in ('warm','idle','prefix'))
                    assert z['trace'][:17]==row['trace'][:17]
                    steps = z['trace'][16:]
                    tape = np.array([t['issued'] for t in steps])/archive.sim.STEP
                    r = dict(archive_rows[1],tape=tape.astype(int).tolist(),
                          stop=next((i for i,t in enumerate(steps) if t['stopped']),len(steps)),
                          expected=archive.sim.values(z['contacts']))
                    motion = archive.body.measured(np.asarray(r['params']),tape)[:-1]
                    err = float(abs(motion-np.array([t['measured'] for t in steps])).max())
                    assert err<1.e-8 and np.array_equal(tape,np.rint(tape))
                    r['measured'] = err
                    yield f'{mode}_{source}',r


def change(p,tape,weights,sign):
    """Rebase the filter's constant term. Leave the held arm and all increments fixed."""
    q = p.copy()
    q[31:58] = weights.ravel()
    q[106] = sign
    old = p[31:58].reshape(3,9)
    q[111:114] *= old[:,-1]/weights[:,-1]
    u = tape.copy()
    u[:,1:4] += q[111:114]-p[111:114]
    return q,u


def replay(sim,mode,r,weights):
    p = np.array(r['params'],float)
    a = np.array(r['tape'],float)
    deadline = (p[107]+r['stop'])/30
    actual = sim(p,a[None])
    obs = actual[0,actual[0,:,3]>0]
    np.testing.assert_allclose(obs,np.array(r['expected']).reshape(-1,5),rtol=0,atol=1.e-7)
    baseline = int(fit.prev.count(actual,deadline)[0])
    scores = []
    for w in weights:
        ratios = []
        for sign in SIGNS:
            config,u = change(p,a,w,sign)
            h = sim(config,u[None])
            ratios.append(int(fit.prev.count(h,deadline)[0]))
        scores.append(ratios)
    return dict(mode=mode,seed=r['seed'],group=r['group'],offer=r['offer'],active=r['start'] is not None,
                original=baseline,measured=r['measured'],contacts=len(obs),scores=scores)


def summary(results):
    table = {}
    dist = {}
    for mode in ('base','carry','base_actual','base_changed','always_actual','always_changed'):
        rows = [r for r in results if r['mode']==mode]
        scores = np.array([r['scores'] for r in rows])
        net = scores.sum(0)
        orig = np.array([r['original'] for r in rows])
        dist[mode] = scores[:,1:]
        table[mode] = dict(original=int(orig.sum()),fit=net[0].tolist(),
                 percentiles=np.quantile(net[1:],[0,.1,.5,.9,1],axis=0).tolist(),
                 means=net[1:].mean(0).tolist(),preserved=int((scores[:,1:].min((1,2))>=orig).sum()),
                 groups=[float(scores[[r['group']==j for r in rows],1:].mean((1,2)).sum())
                         for j in sorted(set(r['group'] for r in rows))],
                 reached=int((scores[:,1:]>=5).sum()))
    delta = dist['carry']-dist['base']
    table['delta'] = dict(gained=float(np.maximum(delta,0).sum(0).mean()),
                          lost=float(np.maximum(-delta,0).sum(0).mean()),
                          wins=int((delta.sum(0)>0).sum()),ties=int((delta.sum(0)==0).sum()))
    return table


def main():
    files = [Path(__file__),ROOT/'PROTOCOL.md',ref.ROOT/'results.json',scale.ROOT/'results.json',
             archive.sim.CPP,archive.sim.CPP.with_suffix('.cjs'),archive.sim.base.SCRIPT,archive.fork.CONTACT,
             *[Path(m.__file__) for m in (ref,scale,active,active.varied,archive,archive.active,
               archive.body,archive.sim,archive.sim.reach,archive.sim.base,archive.fork,fit,fit.prev,
               job,job.base,ref.arm,ref.arm.logs,wrist)]]
    weights,samples,coverage,digest = responses()
    print(coverage,flush=True)
    results = []
    with archive.fork.runtime() as sim:
        for mode,r in rows(files):
            results.append(replay(sim,mode,r,weights))
            if r['offer']==1:
                print(mode,r['seed'],results[-1]['original'],job.base.cpu(),flush=True)
    assert len(results)==52
    stats = summary(results)
    pins = fit.src.pins(files)
    pins[ref.arm.logs.SOURCE] = digest
    data = dict(pins=pins,coverage=coverage,weights=weights.tolist(),samples=samples.tolist(),
                rows=results,stats=stats,cpu=job.base.cpu())
    with (ROOT/'results.json.gz').open('xb') as f:
        f.write(gzip.compress(json.dumps(data,allow_nan=False).encode(),mtime=0))


if __name__=='__main__':
    main()

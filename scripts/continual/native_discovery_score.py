"""CL178. Reconstruct all proposals; nominal-only selection precedes robustness grading."""
from pathlib import Path
import numpy as np
from . import native_discovery as job
from .native_discovery import ROOT,ROLES,trial,digest,_read,_write


def load():
    d,b,_,_,files = trial.archives()
    bank,ix = job.initial(d,b)
    shards = []
    cpu = 0.
    for slot in range(4):
        meta = ROOT/f'trial-{slot}.json'
        info = _read(meta)
        assert all(digest(k)==v for k,v in info['pins'].items())
        files.update([meta,meta.with_suffix('.npz')])
        cpu += info['cpu']
        with np.load(meta.with_suffix('.npz')) as f:
            z = dict(f)
        stride = z.pop('stride')
        np.testing.assert_array_equal(z['i'],ix[slot::4])
        shards.append(z)
    r = {k:np.concatenate([a[k] for a in shards]) for k in shards[0]}
    order = np.argsort(r['i'])
    r = {k:v[order] for k,v in r.items()}
    np.testing.assert_array_equal(r['i'],ix)
    assert r['legal'].shape==(23,2,81)
    for row,i in enumerate(ix):
        opening = job.quality(bank['outcome'][i,:,0],bank['approach'][i],bank['exit'][i])
        seed = int(np.argmax(opening))
        assert r['seed'][row]==seed
        assert np.all(r['scores'][row,:,0]==opening[seed])
        assert np.all(r['legal'][row,:,0]==bank['outcome'][i,seed,0])
        assert np.all(r['legal'][row]==(r['scores'][row]>1.))
        noise = np.random.default_rng(178000+int(i)).normal(size=(job.STEPS,job.BATCH,10))
        for method in range(2):
            codes = r['x'][row,method]
            scores = r['scores'][row,method]
            for j,sample in enumerate(noise):
                n = j*job.BATCH+1
                np.testing.assert_array_equal(job.proposal(sample,codes[:n],scores[:n],method==1),
                                              codes[n:n+job.BATCH])
            best = np.argsort(-scores,kind='stable')[:4]
            np.testing.assert_array_equal(best,r['top'][row,method])
            expected = job.moves(bank['u'][i,seed],60*b['onset'][i,2],stride,codes[best])
            np.testing.assert_array_equal(expected,r['u'][row,method])
    return d,b,bank,r,cpu,files


def evaluate(r,mask):
    y = r['legal'][mask]
    best = np.take_along_axis(y,r['top'][mask],axis=2)
    stable = best&r['signed'][mask].all(3)
    legal = y.any(2)
    paired = stable.any(2)
    def diff(z):
        return dict(count=z.sum(0).tolist(),gain=int((z[:,1]&~z[:,0]).sum()),
                    loss=int((z[:,0]&~z[:,1]).sum()),either=int(z.any(1).sum()))
    return dict(n=len(y),original=int(y[:,0,0].sum()),legal=diff(legal),stable=diff(paired),
                first=diff(stable[:,:,0]),stable_trials=stable.sum((0,2)).tolist(),
                curve=[y[:,:,:n+1].any(2).sum(0).tolist() for n in range(0,81,16)],
                stable_ids=[r['i'][mask][paired[:,k]].tolist() for k in range(2)])


def report():
    d,b,bank,r,cpu,files = load()
    files.update([Path(__file__),Path(job.__file__)])
    idx = r['i']
    panels = []
    for g in (0,1):
        m = d['panel'][idx]==g
        unstable = r['legal'][:,0,0]
        panels.append(dict(all=evaluate(r,m),unpaid=evaluate(r,m&~unstable),
                           fragile=evaluate(r,m&unstable)))
    passed = {k:all(p['all']['stable']['count'][j]>=4-2*g for g,p in enumerate(panels))
              for j,k in enumerate(ROLES)}
    return dict(cpu=cpu,passed=passed,panels=panels,all=evaluate(r,np.ones(len(idx),bool)),
              pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['passed'],r['cpu'])
    for g in r['panels']:
        print(g['all'])
        for k in ('unpaid','fragile'):
            print(k,g[k]['n'],g[k]['stable'])

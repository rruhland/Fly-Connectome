"""CL159. Grade optical feedback against independent native records."""
from pathlib import Path
import numpy as np
from .signed_gap import ROOT,DATA,_read,_write,digest,archive


def load():
    meta = ROOT/'checks.json'
    r = _read(meta)
    for v in (r,_read(archive.ROOT/'results.json')):
        assert all(digest(k)==h for k,h in v['pins'].items())
    with np.load(DATA) as f:
        s = dict(f)
    data = archive.load()[:2]
    for j,d in enumerate(data):
        ix = s['panel']==j
        for k in ('index','launch'):
            np.testing.assert_array_equal(s[k][ix],d[k])
        d['observation'] = s['observation'][ix]
    return data,r['cpu'],[meta,DATA,Path(__file__)]


def stats(a,x):
    if not len(x):
        return None
    error = 1000*(x-a)
    def accuracy(i):
        use = abs(a[:,i])>=.025
        return [int((a[use,i]*x[use,i]>0).sum()),int(use.sum())]
    return dict(n=len(x),mm=np.percentile(np.linalg.norm(error,axis=1),[50,90]).tolist(),
                bias=np.median(error,axis=0).tolist(),x=accuracy(0),z=accuracy(1))


def opportunity(d,ix):
    y = d['outcome'][ix]
    j = d['fixed'][ix]
    u = np.arange(len(j))
    def counts(v):
        return [int(x.sum()) for x in (v[u,j],v.reshape(-1,3,3)[u,j//3].any(1),v.any(1))]
    return dict(n=len(j),legal=counts(y[:,:,0]),stable=counts(y.all(2)))


def score(d):
    a = d['approach'][:,0]
    truth = a[:,[1,3]]-a[:,[4,6]]
    model = d['observation']
    hit = a[:,18]==1
    won = d['outcome'][:,0,0]
    valid = np.isfinite(model).all(1)
    assert np.all(hit[won]) and np.isfinite(truth).all()
    def group(mask):
        use = valid&mask
        return dict(n=int(mask.sum()),entered=int((use&(model[:,4]==1)).sum()),
                    gap=stats(truth[use],model[use][:,[1,3]]),raw=stats(truth[use],model[use][:,[6,8]]))
    above = model[:,3]>0
    g = {k:group(m) for k,m in dict(missed=~hit,fault=hit&~won,legal=won).items()}
    h = g['missed']['gap']
    g['passed'] = bool(h and h['n']>=.9*g['missed']['n'] and h['mm'][0]<=15 and
                       h['z'][1]>0 and h['z'][0]>=.9*h['z'][1])
    g['options'] = {k:opportunity(d,m&~hit) for k,m in dict(above=valid&above,below=valid&~above,
                    total=np.ones_like(hit)).items()}
    return g


def report():
    data,cpu,files = load()
    panels = list(map(score,data))
    return dict(cpu=cpu,panels=panels,passed=all(p['passed'] for p in panels),
                pins={str(k.resolve().relative_to(Path.cwd())):digest(k) for k in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    for p in r['panels']:
        for k in ('missed','fault','legal'):
            x = p[k]
            print(k,x['n'],x['entered'],x['gap'],x['raw']['mm'])
        print(p['passed'],p['options'])
    print(r['cpu'])

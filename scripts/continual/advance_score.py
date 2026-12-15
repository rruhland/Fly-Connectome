"""CL104. Compare per-arrival opportunities and matched-target timing."""
from pathlib import Path
import numpy as np
from . import advance as job, switched_access_score as prior
from .advance import ROOT,cap,_read,_write,digest


def load(folder=ROOT):
    rows = []
    cpu = 0.
    files = set()
    for p in range(2):
        for s in range(4):
            path = folder/f'trial-{p}-{s}.json'
            files.add(path)
            meta = _read(path)
            assert all(digest(k)==h for k,h in meta['pins'].items())
            cpu += meta['cpu']
            with np.load(path.with_suffix('.npz')) as f:
                rows.append(dict(f))
    return {k:np.concatenate([z[k] for z in rows]) for k in rows[0]},cpu,files


def available(index,win,size):
    have = np.zeros(size,bool)
    np.logical_or.at(have,index,win)
    return have


def delta(a,b,mask):
    return dict(gain=np.flatnonzero(~a&b&mask).tolist(),loss=np.flatnonzero(a&~b&mask).tolist())


def score(d,certs):
    orig = d['role']==0
    ordinary,early = [d['role']==k for k in (1,2)]
    idx = np.cumsum(orig)-1
    np.testing.assert_array_equal(d['index'][orig][idx],d['index'])
    assert orig.sum()==len(set(map(tuple,d['index'])))==45
    for key in ('target','rate','index'):
        np.testing.assert_array_equal(d[key][ordinary],d[key][early])
    assert (d['counts'][:,5:]<=16).all()
    panel = d['index'][orig,0]
    shallow = d['depth'][orig]<1.10
    fixture = d['fixture'][orig]
    outcomes = prior.measures(d)
    for key in ('index','launch','depth','touch','paid'):
        value = outcomes['contact' if key=='touch' else 'legal'] if key in ('touch','paid') else d[key]
        np.testing.assert_array_equal(value[orig],[r[key] for r in certs])
    bands = dict(all=panel>=0,shallow=shallow,deep=~shallow,
                 first=shallow&(panel==0),second=shallow&(panel==1),
                 high=shallow&(d['forecast'][orig,1]>1.04),low=shallow&(d['forecast'][orig,1]<=1.04),
                 misses=~fixture&~outcomes['contact'][orig],fixture=fixture,
                 failed_contact=outcomes['contact'][orig]&~outcomes['legal'][orig])
    counts = d['counts'][orig]
    def summarize(mask):
        cases = mask[idx]
        stats = dict(n=int(mask.sum()),trials=int((ordinary&cases).sum()),stages=(counts[mask,:5]>0).sum(0).tolist(),
                     proposed=int((counts[mask,5:].sum(1)>0).sum()))
        for key,y in outcomes.items():
            source = y[orig]
            x,z = [available(idx[t],y[t],len(mask)) for t in (ordinary,early)]
            pairs = mask[idx[ordinary]]
            same,later = y[ordinary],y[early]
            stats[key] = dict(coverage=[int(v[mask].sum()) for v in (source,x,z,x|z,source|x|z)],
                         original_to_normal=delta(source,x,mask),original_to_early=delta(source,z,mask),
                         normal_to_early=delta(x,z,mask),outside=np.flatnonzero(mask&source&~(x|z)).tolist(),
                         paired=[int((p&pairs).sum()) for p in (same,later,~same&later,same&~later)])
        return stats
    stats = {k:summarize(v) for k,v in bands.items()}
    additions = [len(stats[k]['all_nine']['normal_to_early']['gain']) for k in ('first','second')]
    return dict(stats=stats,advance=bool(min(additions)>=1 and sum(additions)>=3),
                calls=int(d['tested'].sum()),unique=len(d['role']))


def report():
    d,cpu,files = load()
    files.update([Path(__file__),Path(prior.__file__),cap.ROOT/'results.json'])
    src = _read(cap.ROOT/'results.json')
    assert all(digest(k)==v for k,v in src['pins'].items())
    return dict(**score(d,src['rows']),cpu=cpu,pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files})


if __name__=='__main__':
    out = report()
    _write(ROOT/'results.json',out)
    print(out['cpu'],out['calls'],out['unique'],out['advance'])
    for k,p in out['stats'].items():
        print(k,p['n'],p['stages'],p['proposed'],p['contact']['coverage'],p['legal']['coverage'],
              p['all_nine']['coverage'],p['all_nine']['normal_to_early'])

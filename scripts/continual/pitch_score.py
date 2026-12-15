"""Practice a context-dependent or constant command change and check coverage."""
import json
from pathlib import Path
import numpy as np

from .pitch import ROOT, BASE, GRID, read, digest, reach
from .stand_score import masks


def choose(keys,awards,query):
    """Nine practice outcomes per training row. No outcome at the new key."""
    distance = np.square(query[:,None]-keys[None,:]).sum(-1)
    group = np.argsort(distance,kind='stable')[:,:12]
    return dict(fixed=np.full(len(query),awards.sum(0).argmax()),
                local=awards[group].sum(1).argmax(1))


def compare(ids,old,now):
    return dict(n=int(now.sum()),gain=ids[now&~old].tolist(),lost=ids[old&~now].tolist())


def bank(d,ids):
    ix = d['index']
    rapid = ix<61
    flags = masks(d,ids)
    picks = choose(d['key'][~rapid],flags['legal'][~rapid],d['key'][rapid])
    def summary(group,pick=None):
        def tally(values):
            v = values[group]
            now = v.any(axis=1) if pick is None else v[np.arange(len(v)),pick]
            return compare(ix[group],v[:,0],now)
        return {k:tally(y) for k,y in flags.items()}
    out = {}
    for name,group in [('rapid',rapid),('practice',~rapid)]:
        out[name] = dict(any=summary(group),rows=[summary(group,j) for j in range(len(ids))])
    for name,pick in picks.items():
        out[name] = dict(pick=pick.tolist(),**summary(rapid,pick))
    return out


def elevation(d,j):
    row = d['approach'][:,j]
    return np.rad2deg(np.arcsin(np.clip(row[:,9]*np.sign(row[:,8]),-1.,1.)))


def angle_test(d):
    with np.load(reach.DATA) as prior:
        reach_rows = dict(approach=prior['approach'][d['index']])
    common = ((d['approach'][:,[0,3,4,5],18]>0).all(1)&(reach_rows['approach'][:,0,18]>0))
    assert common.any()
    a = elevation(d,0)[common]
    def error(y):
        delta = y[common]-a
        return dict(median_deg=float(np.median(delta)),mae_deg=float(np.mean(abs(delta))))
    return dict(n=int(common.sum()),cl030=error(elevation(reach_rows,0)),
                matched=[error(elevation(d,j)) for j in [3,4,5]])


def displacement(d):
    """Exploratory comparison at each action's own contact or nearest approach."""
    a = d['approach']
    dz = (a[:,:9,6]-a[:,:1,6])*1000.
    dt = (a[:,:9,0]-a[:,:1,0])*60.
    out = {}
    for key,group in [('rapid',d['index']<61),('practice',d['index']>=61)]:
        for name,hit in [('hit',True),('miss',False)]:
            mask = group&((a[:,0,18]>0)==hit)
            out[key+'_'+name] = dict(n=int(mask.sum()),height_mm=np.median(dz[mask],axis=0).tolist(),
                                      time_ticks=np.median(dt[mask],axis=0).tolist())
    return out


def report():
    info = read(ROOT/'cases.json')
    assert all(digest(k)==v for k,v in info['pins'].items())
    with np.load(ROOT/'trial.npz') as data:
        d = dict(data)
    rows = read(BASE.ROOT/'cases.json')['rows']
    ids = d['index']
    np.testing.assert_array_equal(ids,[i for i,r in enumerate(rows) if not r['low']])
    assert len(ids)==110 and (ids<61).sum()==27
    for field in ['prefix','launch']:
        assert not {r[field] for r in rows[:61]}&{r[field] for r in rows[61:]}
    with np.load(BASE.DATA) as old:
        for key in ['win','stress']:
            np.testing.assert_array_equal(old[key][ids,1,-1],d[key][:,0])
    norm = np.linalg.norm(d['delta'],axis=-1)
    np.testing.assert_allclose(norm[:,1:9],norm[:,9:],atol=1.e-12)
    assert abs(d['delta']).max()<=.60000000001
    target = bank(d,np.arange(9))
    random = bank(d,np.r_[0,9:17])
    coverage = target['rapid']['any']['paired']
    prior = target['rapid']['rows'][0]
    def pays(method):
        return (target[method]['paired']['n']>=prior['paired']['n']+2
                and target[method]['legal']['n']>=prior['legal']['n'])
    advance = (len(coverage['gain'])>=5 and len(target['practice']['any']['paired']['gain'])>=10
               and coverage['n']>random['rapid']['any']['paired']['n']
               and (pays('fixed') or pays('local')))
    return dict(target=target,random=random,exploratory=displacement(d),advance=advance,angles=angle_test(d),
                grid=GRID.tolist(),cpu=info['cpu'],scoring=digest(Path(__file__)),
                trials=int(d['win'].size+2*d['win'].sum()))


if __name__=='__main__':
    out = report()
    (ROOT/'results.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print(out['cpu'],out['trials'],out['advance'],out['angles'])
    def counts(row):
        return tuple(row[k]['n'] for k in ('legal','paired','face','paired_face'))
    for label in ('target','random'):
        z = out[label]
        for name in ('rapid','practice'):
            print(label,name,counts(z[name]['any']),[counts(row) for row in z[name]['rows']])
        for key in ('fixed','local'):
            print(key,counts(z[key]),z[key]['paired'],z[key]['pick'])

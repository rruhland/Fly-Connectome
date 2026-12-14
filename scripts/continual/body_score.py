"""Audit transfer across all heights, separating body effects and practice effects."""
import json
import numpy as np
from .body_transfer import ROOT,DATA,read,digest,stand,latency_transfer

LABELS = ('initial','average','permuted','learned')


def comparison(x,idx):
    y = x[idx]
    old,new = y[:,:,-1].T
    return dict(clamp=dict(zip(LABELS,y[:,0].sum(0).tolist())),
                stand=dict(zip(LABELS,y[:,1].sum(0).tolist())),
                gained=idx[new&~old].tolist(),lost=idx[old&~new].tolist(),
                delta=int(new.sum()-old.sum()),beats_all=bool(new.sum()>y[:,1,:-1].sum(0).max()))


def report():
    meta = read(ROOT/'cases.json')
    assert all(digest(k)==v for k,v in meta['pins'].items())
    rows = meta['rows']
    prefix = [r['prefix'] for r in rows]
    assert prefix[:61]==[r['prefix'] for r in read(latency_transfer.ROOT/'cases.json')['rows']]
    low = np.array([r['low'] for r in rows])
    assert low[:61].sum()==34 and len(rows)==203
    idx = np.arange(203)
    rapid = idx<61
    subset = dict(rapid=rapid,other=~rapid,rapid_low=rapid&low,rapid_upper=rapid&~low,
                  other_low=~rapid&low,other_upper=~rapid&~low)
    with np.load(DATA) as d:
        y = d['win']
        stable = d['stress'].all(3)
        assert y.shape==(203,2,4) and not (stable&~y).any()
        count = int(2*y.sum())
        fast = d['onset'][:,4]<=-4.
        subset['fast_rapid'] = rapid&fast
        # Exploratory split to check whether approach speed and height covary.
        for label,mask in list(subset.items())[2:6]:
            subset[label+'_fast'] = mask&fast
            subset[label+'_slower'] = mask&~fast
    with np.load(stand.DATA) as prior,np.load(stand.braking.DATA) as base:
        for k,ref in enumerate((base,prior)):
            np.testing.assert_array_equal(y[rapid&low,k,3],ref['win'][:,0])
            np.testing.assert_array_equal(stable[rapid&low,k,3],ref['stress'][:,0].all(1))
    bad = np.array([[bool(v) for v in r['violations']] for r in rows])
    assert not y[bad].any()
    data = {k:dict(n=int(mask.sum()),invalid=bad[mask].sum(0).tolist(),
                 legal=comparison(y,idx[mask]),paired=comparison(stable,idx[mask]))
            for k,mask in subset.items()}
    advance = (all(data[k]['legal']['delta']>=10 and data[k]['paired']['delta']>=8
                   for k in ('rapid','other')) and data['rapid_upper']['paired']['delta']>=-2)
    transfer = all(data[k][label]['beats_all'] for k in ('rapid','other') for label in ('legal','paired'))
    overlap = {k:sorted({r[k] for r in rows[:61]}&{r[k] for r in rows[61:]}) for k in ('prefix','launch')}
    return dict(data=data,advance=advance,transfer=transfer,overlap=overlap,cpu=meta['cpu'],
                trials=int(count+4*(~bad).sum()),height_split=meta['limit'])


if __name__=='__main__':
    out = report()
    (ROOT/'results.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print({k:v for k,v in out.items() if k!='data'})
    for k,r in out['data'].items():
        print(k,r['n'],r['invalid'])
        for j in ('legal','paired'):
            d = r[j]
            print(j,list(d['clamp'].values()),list(d['stand'].values()),len(d['gained']),len(d['lost']))

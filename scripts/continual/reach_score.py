"""Evaluate CL030 vertical motion and awards against timing-matched controls."""
import json
import numpy as np

from .reach import DATA,ROOT,read,digest,phase
from .contact_score import med, features


def relative(ref,y,ids):
    return dict(original=int(ref[ids].sum()),new=int(y[ids].sum()),
                gained=ids[(y&~ref)[ids]].tolist(),lost=ids[(ref&~y)[ids]].tolist())


def assess(old,new):
    o,n = features(old),features(new)
    def metrics(ids,j):
        both = ids[(o['hit']&n['hit'])[ids,j]]
        def delta(field):
            return med(n[field][both,j]-o[field][both,j])
        return dict(hits=relative(o['hit'][:,j],n['hit'][:,j],ids),
                    faces=relative(o['face'][:,j],n['face'][:,j],ids),common=len(both),
                    height_mm=med(1000*(new['approach'][both,j,6]-old['approach'][both,j,6])),
                    normal_delta_deg=delta('angle'),time_delta_ticks=delta('time'),
                    forward_delta=delta('forward'),
                    legal=relative(old['win'][:,j],new['win'][:,j],ids),
                    paired=relative(old['stress'][:,j].all(-1),new['stress'][:,j].all(-1),ids))
    return metrics


def report():
    meta = read(ROOT/'cases.json')
    assert all(digest(k)==v for k,v in meta['pins'].items())
    with np.load(DATA) as data,np.load(phase.DATA) as old:
        d = dict(data)
        base = {k:old[k][:,1,::2] for k in old.files}
    np.testing.assert_array_equal(base['times'],d['times'])
    np.testing.assert_allclose(d['pred'][:,3:],0.,atol=1e-10)
    assert np.max(abs(d['adjust']))<=.32000001
    assert not (d['stress']&~d['win'][:,:,None]).any()
    low = np.array([r['low'] for r in read(phase.base.ROOT/'cases.json')['rows']])
    rapid = np.arange(203)<61
    groups = dict(rapid_upper=rapid&~low,other_upper=~rapid&~low,upper=~low,
                  rapid_low=rapid&low,other_low=~rapid&low)
    metric = assess(base,d)
    stats = {g:[metric(np.flatnonzero(mask),j) for j in (0,1)] for g,mask in groups.items()}
    keep = []
    for j in (0,1):
        better = all(rows[j]['paired']['new']>max(r['paired']['original'] for r in rows)
                     for rows in (stats['rapid_upper'],stats['other_upper']))
        row = stats['upper'][j]
        if (better and row['height_mm']>=25 and
            row['paired']['new']>=stats['upper'][0]['paired']['original']+5):
            keep.append(j)
    return dict(groups=stats,advance=keep,cpu=meta['cpu'],trials=int(d['win'].size+2*d['win'].sum()),
                median_expected_mm=med(1000*d['pred'][:,2]))


if __name__=='__main__':
    result = report()
    (ROOT/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(result['advance'],result['median_expected_mm'],result['trials'],result['cpu'])
    for g,rows in result['groups'].items():
        for r in rows:
            print(g,[(r[k]['original'],r[k]['new']) for k in ('hits','faces','legal','paired')],
                  r['common'],[round(r[k],2) for k in ('height_mm','normal_delta_deg','time_delta_ticks','forward_delta')])

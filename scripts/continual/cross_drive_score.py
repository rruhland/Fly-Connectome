"""CL077. Separate attainable rewards from single public choices."""
from pathlib import Path
import numpy as np
from .cross_drive import a,ROOT,DATA,w,_read,_write,digest


def counts(mask,y,before):
    return dict(n=int(mask.sum()),original=int(before[mask].sum()),wins=int(y[mask].sum()),
                gained=np.flatnonzero(mask&y&~before).tolist(),lost=np.flatnonzero(mask&before&~y).tolist())


def report():
    meta = _read(ROOT/'checks.json')
    assert all(digest(k)==v for k,v in meta['pins'].items())
    with np.load(DATA) as f,np.load(a.b.DATA) as g,np.load(a.DATA) as h:
        d,old,t = dict(f),dict(g),dict(h)
    panel = old['index'][:,0]
    i,j = d['index'],d['donor']
    cross = i!=j
    assert not (d['stress']&~d['win'][:,:,None]).any()
    assert d['stress'][~cross].all()
    assert np.all(panel[i[cross]]!=panel[j[cross]])
    assert np.all(old['launch'][i[cross]]!=old['launch'][j[cross]])
    assert np.all(t['index'][d['sample']]==j)
    assert np.all(t['window'][d['sample']]==0) and t['stress'][d['sample']].all()
    earlier = np.unique(t['index'][(t['window']==0)&t['stress'].all(1)])
    np.testing.assert_array_equal(np.sort(i[~cross]),earlier)
    f = np.stack([w.key(x) for x in old['forecast']])
    np.testing.assert_allclose(d['distance'],np.linalg.norm(f[i]-f[j],axis=1))
    nearest = []
    for k in range(len(panel)):
        r = np.flatnonzero(cross&(i==k))
        np.testing.assert_array_equal(j[r],earlier[panel[earlier]!=panel[k]])
        nearest.append(r[d['distance'][r].argmin()])
    shallow = -old['bounce'][:,1]<1.1
    high = old['forecast'][:,1]>1.04
    masks = dict(all=panel>=0,shallow=shallow,deep=~shallow,higher=high,
                 short0=shallow&(panel==0),short1=shallow&(panel==1))
    added = shallow&~old['stress'][:,0].all(1)&np.isin(np.arange(len(panel)),earlier)
    assert added.sum()==8
    out = {}
    for kind,y,original in (('stable',d['stress'].all(2),old['stress'][:,0].all(1)),
                            ('legal',d['win'],old['win'][:,0])):
        out[kind] = {}
        for col,name in enumerate(('raw','adjusted')):
            n = np.bincount(i[cross&y[:,col]],minlength=len(panel))
            chosen = y[nearest,col]
            best = n>0
            saved = best&added
            group = dict(successful_pairs=int(n.sum()),donors=n.tolist(),shared=np.flatnonzero(saved).tolist(),
                         pool=bool(saved.sum()>=4 and len(set(panel[saved]))==2),methods={})
            for label,v in (('any',best),('nearest',chosen),('higher',np.where(high,chosen,original))):
                g = {k:counts(mask,v,original) for k,mask in masks.items()}
                advance = (g['shallow']['wins']>=g['shallow']['original']+3 and len(g['all']['lost'])<=1 and
                           all(g[k]['gained'] for k in ('short0','short1')))
                group['methods'][label] = dict(groups=g,advance=advance if label!='any' else None)
            out[kind][name] = group
    return dict(outcomes=out,nearest=j[nearest].tolist(),paired=int(cross.sum()),controls=int((~cross).sum()),
                trials=int(d['win'].size+2*d['win'].sum()),cpu=meta['cpu'],
                pins={str(p.resolve().relative_to(Path.cwd())):digest(p) for p in (ROOT/'checks.json',Path(__file__))})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print(d['cpu'],d['trials'])
    for kind,v in d['outcomes'].items():
        for name,r in v.items():
            print(kind,name,r['shared'],r['pool'])
            for mode,c in r['methods'].items():
                print(mode,c['groups']['all'],c['groups']['shallow'],c['advance'])

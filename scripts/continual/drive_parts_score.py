"""CL078. Measure stability after exchanging stroke parts in both directions."""
from pathlib import Path
import numpy as np
from .drive_parts import a,c,DATA,ROOT,ROLES,_read,_write,digest


def verdict(all_counts,added):
    out = {}
    for k,zero in ((1,None),(2,8),(4,9)):
        hurt = int(all_counts[0]-all_counts[k])
        help_all = int(all_counts[7-k]-all_counts[7])
        help_short = int(added[7-k]-added[7])
        portable = bool(all_counts[k]>=19 and added[k]>=6)
        vs_zero = None if zero is None else int(all_counts[k]-all_counts[zero])
        out[ROLES[k]] = dict(harm=hurt,benefit=help_all,shallow_benefit=help_short,
                             portable=portable,vs_zero=vs_zero,
                             credit=bool(portable and vs_zero is not None and vs_zero>=3),
                             acquire=bool(hurt>=6 and help_all>=4 and help_short>=2))
    return out


def report():
    meta = _read(ROOT/'checks.json')
    assert all(digest(k)==v for k,v in meta['pins'].items())
    with np.load(DATA) as f,np.load(a.b.DATA) as g,np.load(c.DATA) as h:
        d,old,prev = dict(f),dict(g),dict(h)
    i = d['index']
    np.testing.assert_array_equal(i,prev['index'][prev['index']==prev['donor']])
    np.testing.assert_array_equal(d['donor'],np.array(_read(c.ROOT/'results.json')['nearest'])[i])
    assert not np.any(d['stress']&~d['win'][:,:,None])
    stable = d['stress'].all(2)
    assert stable.shape==(24,10) and stable[:,0].all()
    panel = old['index'][i,0]
    high = old['forecast'][i,1]>1.04
    added = (-old['bounce'][i,1]<1.1)&~old['stress'][i,0].all(1)
    assert high.sum()==7 and added.sum()==8
    masks = dict(all=panel>=0,cl048=panel==0,cl064=panel==1,new_shallow=added,higher=high)
    groups = {k:dict(legal=d['win'][m].sum(0).tolist(),stable=stable[m].sum(0).tolist()) for k,m in masks.items()}
    return dict(groups=groups,roles=list(ROLES),trials=int(d['win'].size+2*d['win'].sum()),cpu=meta['cpu'],
                decision=verdict(groups['all']['stable'],groups['new_shallow']['stable']),
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in (ROOT/'checks.json',Path(__file__))})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['cpu'],r['trials'],r['roles'])
    print(r['decision'])
    for k,v in r['groups'].items():
        print(k,v)

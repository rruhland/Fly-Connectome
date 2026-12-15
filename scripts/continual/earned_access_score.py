"""CL076. Separate the original from opportunities under candidate selection in hindsight."""
from pathlib import Path
import numpy as np
from . import earned_access as a
from .earned_access import _read,_write,digest,ROOT


def count(index,window,y):
    hits = np.zeros((41,3),bool)
    np.logical_or.at(hits,(index,window),y)
    return np.column_stack([hits,hits.any(1)])


def compare(mask,any_win,original):
    gained = mask[:,None]&any_win&~original[:,None]
    lost = mask[:,None]&~any_win&original[:,None]
    return dict(original=int(original[mask].sum()),teacher=any_win[mask].sum(0).tolist(),
                added=gained.sum(0).tolist(),lost=lost.sum(0).tolist(),
                both=(any_win[mask]&original[mask,None]).sum(0).tolist(),
                added_indices=np.flatnonzero(gained[:,-1]).tolist(),lost_indices=np.flatnonzero(lost[:,-1]).tolist(),
                exclusive=np.flatnonzero(gained[:,-1]&~any_win[:,0]).tolist())


def report():
    meta = _read(ROOT/'checks.json')
    assert all(digest(k)==h for k,h in meta['pins'].items())
    with np.load(a.DATA) as f,np.load(a.b.DATA) as old:
        d,source = dict(f),dict(old)
    t = d['target'][:,0]
    i,w = d['index'],d['window']
    np.testing.assert_array_equal(w,a.window(60*(t-source['approach'][i,0,0])))
    np.testing.assert_array_equal(d['counts'][:,3:],np.bincount(i*3+w,minlength=123).reshape(41,3))
    assert (d['counts'][:,3:]<=16).all() and np.all((t*60>=3)&(t*60<=32))
    assert not np.any(d['stress']&~d['win'][:,None])
    win = count(i,w,d['win'])
    stable = count(i,w,d['stress'].all(1))
    panel = source['index'][:,0]
    shallow = -source['bounce'][:,1]<1.10
    high = source['forecast'][:,1]>1.04
    masks = dict(all=panel>=0,cl048=panel==0,cl064=panel==1,shallow=shallow,deep=~shallow,
                 higher=high,lower=~high,shallow_high=shallow&high,shallow_low=shallow&~high,
                 cl048_shallow=(panel==0)&shallow,cl064_shallow=(panel==1)&shallow)
    groups = {}
    for k,mask in masks.items():
        n = d['counts'][mask,3:]
        groups[k] = dict(n=int(mask.sum()),options=n.sum(0).tolist(),
                         available=(n>0).sum(0).tolist(),absent=int((n.sum(1)==0).sum()),
                         legal=compare(mask,win,source['win'][:,0]),
                         stable=compare(mask,stable,source['stress'][:,0].all(1)))
    short = groups['shallow']['stable']
    good = short['added'][-1]>=6 and all(groups[k]['stable']['added'][-1]>=2 for k in
                                         ('cl048_shallow','cl064_shallow'))
    paths = [ROOT/'checks.json',Path(__file__)]
    return dict(groups=groups,advance=good,extended=len(short['exclusive'])>=3,
                windows=[*a.WINDOWS,'any'],trials=int(len(i)+2*d['win'].sum()),cpu=meta['cpu'],
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in paths})


if __name__=='__main__':
    d = report()
    _write(ROOT/'results.json',d)
    print(d['advance'],d['extended'],d['trials'],d['cpu'])
    for key,group in d['groups'].items():
        s = group['stable']
        print(key,group['n'],group['absent'],s['original'],s['teacher'],s['added'],s['lost'],s['exclusive'])

"""CL238. Locate sampling losses on native positive controls and uncovered shots."""
from pathlib import Path
from time import process_time
import numpy as np
from . import mount_access as trial
from .mount_access import ROOT,native,history,digest,_read,_write,prior


def load(files):
    z,_ = history.load(files)
    parts = []
    cpu = 0.
    for k,move in enumerate(trial.MOVES):
        path = ROOT/f'trial-{k}.npz'
        d = native.checked(path,files)
        np.testing.assert_array_equal(d['index'],np.arange(62))
        np.testing.assert_array_equal(d['move'],move)
        ok = np.isfinite(d['targets'][...,0])
        np.testing.assert_array_equal(ok.sum(2),d['counts'][...,3])
        assert np.all(np.diff(d['counts'],axis=2)<=0)
        assert np.all(d['counts'][:,1,:3]>=d['counts'][:,0,:3])
        m = _read(path.with_suffix('.json'))
        cpu += m['cpu']
        d['gap'] = m['shoulder']
        parts.append(d)
    return z,parts,cpu


def summary(z,parts):
    known = z['outcome'][:,:4,0].any(1)
    low = prior.selected(z['forecast'])
    assert (known.sum(),low.sum(),sum(low&~known))==(44,14,9)
    baseline = parts[0]['counts'][:,1,-1]>0
    accurate = np.mean(baseline[known])>=.90
    groups = dict(all=np.ones_like(low),positive=known,miss=~known,low=low,
                  low_miss=low&~known,high=z['forecast'][:,1]>=1.15,wide=abs(z['forecast'][:,0])>=.25)
    ids = lambda x:np.flatnonzero(x).tolist()
    scores = []
    for k,p in enumerate(parts):
        stages = p['counts']>0
        avail = stages[:,1,-1]
        new = low&avail&~baseline
        lost = known&baseline&~avail
        clean = p['gap']>0 and not np.any(p['faults'])
        scores.append(dict(move=p['move'].tolist(),gap=p['gap'],invalid=ids(p['faults']>0),
              observed={key:stages[mask].sum(0).tolist() for key,mask in groups.items()},
              added=ids(avail&~baseline),low_added=ids(new),lost=ids(baseline&~avail),
              lost_winners=ids(lost),missing=ids(~avail),missed_winners=ids(known&~avail),
              candidate=bool(k and clean and accurate and new.sum()>=3 and lost.sum()<=1)))
    candidates = [k for k,r in enumerate(scores) if r['candidate']]
    chosen = min(candidates,key=lambda k:(len(scores[k]['missing']),np.linalg.norm(parts[k]['move'])),default=None)
    return dict(counts={k:int(v.sum()) for k,v in groups.items()},scores=scores,accurate=bool(accurate),chosen=chosen)


def report():
    files = {Path(__file__),ROOT/'PROTOCOL.md'}
    files.update(Path(o.__file__) for o in (trial,prior,native,history,history.trial))
    start = process_time()
    z,parts,cpu = load(files)
    return dict(**summary(z,parts),cpu=cpu+process_time()-start,
                pins={str(f.resolve().relative_to(Path.cwd())):digest(f) for f in files})


if __name__=='__main__':
    r = report()
    _write(ROOT/'results.json',r)
    print(r['counts'],r['accurate'],r['chosen'],r['cpu'])
    for p in r['scores']:
        print(p['move'],p['gap'],p['invalid'],p['low_added'],p['lost'],p['missed_winners'])
        print(p['observed'])

"""CL1678. Jointly fit shared openings and observational follow-up rules."""
import gzip
import json
from pathlib import Path

import numpy as np

from . import shared_drift as drift, gentle_film as film
from .shared_drift import old,prior,src,ref,run

ROOT = Path('artifacts/cl1678_opening_tree')
EXPERIENCE = ROOT.parent/'cl1674_action_evidence/room.json.gz'
FEATURES = ('trim','lead','speed','drift','spread')
RATIO = .71


def features(origin,h,speed,memory):
    return np.array([np.mean(origin),h,speed,np.mean(memory) if memory else 0.,
                     np.std(memory) if len(memory)>=2 else 0.])


def samples(files):
    files.extend([Path(drift.__file__),Path(old.__file__),Path(prior.__file__),EXPERIENCE,prior.motor.GFILE])
    records = json.loads(gzip.decompress(EXPERIENCE.read_bytes()))['rows']
    rows = {r['seed']:r for r in records}
    out = []
    for load in (old.switch,film.histories):
        for hist in load(files):
            past = []
            for e in hist:
                if not e['frames']:
                    continue
                f = e['frames'][0]
                o = f['opening']
                x = features(e['origin'],f['choice']['originalH'],o['rise']/o['ratio'],past)
                record = rows[e['r']['seed']]
                # Even if no revision arrives, each continuation has identical
                # movement, so its band is immaterial.
                late = e['cut']<e['stop'] and e['ratio']>RATIO
                out.append((x,late,np.array(record['grid'])))
                y = drift.slope(e)
                if y is not None:
                    past.append(y)
    assert len(out)==len(rows)==45
    return tuple(map(np.stack,zip(*out,strict=True)))


def utility(n):
    v = n+1.6*(n>0)
    return .65*v.min((1,2))+.35*v.mean((1,2))


def fit(x,late,z,cols=range(len(FEATURES))):
    a,b = prior.repertoire()
    regularizer = .0005*(np.mean(a*a,axis=1)[:,None]+np.mean(b*b,axis=1))
    def leaf(indices):
        values = np.stack([z[indices[late[indices]==level]].sum(0) for level in (False,True)])
        visits = np.array([sum(late[indices]==level) for level in (False,True)])
        values -= (visits+.01)[:,None,None]*regularizer
        pay = values.max(2).sum(0)
        i = int(pay.argmax())
        return dict(n=len(indices),value=float(pay[i]),a=i,b=values[:,i].argmax(1).tolist())
    def grow(idx,depth):
        current = leaf(idx)
        if depth==2:
            return current
        best = current['value']+1.2
        split = None
        for j in cols:
            f = np.unique(x[idx,j])
            for t in (f[1:]+f[:-1])*.5:
                mask = x[idx,j]<=t
                left,right = idx[mask],idx[~mask]
                if min(len(left),len(right))<6:
                    continue
                v = leaf(left)['value']+leaf(right)['value']
                if v>best+1.e-8:
                    best = v
                    split = j,t,left,right
        if split is None:
            return current
        j,t,left,right = split
        return dict(n=len(idx),column=j,feature=FEATURES[j],cut=float(t),gain=best-current['value'],
                    children=[grow(left,depth+1),grow(right,depth+1)])
    return grow(np.arange(len(x)),0)


def decide(tree,x):
    while 'children' in tree:
        tree = tree['children'][int(x[tree['column']]>tree['cut'])]
    return tree


def main():
    files = [ROOT/'PROTOCOL.md',Path(__file__)]
    x,late,n = samples(files)
    z = utility(n)
    t = fit(x,late,z)
    no = fit(x,late,z,range(3))
    print(t,no,flush=True)
    with (ROOT/'fit.json').open('x') as f:
        json.dump(dict(tree=t,no_memory=no,threshold=RATIO,cpu=ref.job.cpu(),pins=src.pins(files)),
                  f,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    main()

"""CL1495. Bound what a common preparation can recover on both rebound signs."""
from itertools import product
from pathlib import Path
import json

import numpy as np

from .common_opening import ROOT, load, support, fork, cue
from . import common_opening as source


# First two requested pitch increments, then one offset in the shoulder/wrist.
# Zero index copies the entire original opening.
STARTS = [None,*[(d,d,d) for d in (7,4,0,-4,-7)],
          *[v for v in product((-7,7),repeat=3) if len(set(v))>1]]
PRE = list(product(STARTS,(0,-18,18)))
# After a visible rebound, offsets in the joint basis, including mixed directions.
POST = [(0,0,0),*[x for x in product((0,-32,32),repeat=3) if any(x)]]
SIGNS = (1,-1)
VARIANTS = (0.,-1.,1.)


def splits(trace):
    fallen = False
    first = second = None
    for j,t in enumerate(trace):
        for pt in t['obs']['samples']:
            if pt is None:
                continue
            if pt['vz']<-.28:
                fallen = True
            if not (fallen and t['started'] and not t['stopped']):
                continue
            if first is None:
                if pt['vz']>.28:
                    first = j
            elif second is None:
                second = j
    return first,second


def family(r,split):
    u = np.asarray(r['commands'][0],int)
    o = np.asarray(r['params'][110:115],int)
    lo,hi = np.maximum(-34,o-34),np.minimum(34,o+34)
    lock,stop = r['lock'],r['length']
    assert 0<lock<lock+2<=split<stop
    n,m = len(PRE),len(POST)
    new = np.tile(u,(n,m,1,1))
    a = np.asarray([x or (0,0,0) for x,b in PRE])[:,None,:]
    take = np.asarray([x is not None for x,b in PRE])[:,None,None]
    bias = np.asarray([b for x,b in PRE])[:,None,None]*np.array([1,0,-1])
    post = np.array(POST)[None,:,:]
    v = np.zeros((n,m,3),int)
    for j in range(lock,stop):
        last = new[:,:,j-1,1:4]
        want = u[j,1:4] - last
        if j<lock+2:
            want = np.where(take,a,want)
        else:
            want = want + bias
            if j>=split:
                want = want + post
        # A bounded change in requested speed precedes the original hard stops.
        desired = np.clip(np.clip(want,v-7,v+7),-8,8)
        z = np.clip(last+desired,lo[1:4],hi[1:4])
        new[:,:,j,1:4] = z
        v = z-last
    new[:,:,stop:] = new[:,:,stop-1:stop]
    # Preserve exact unedited prefix even when the teacher's added constraint
    # clips a step the previous player was allowed to take.
    new[0,0] = u
    assert (new[:,:,:split]==new[:,:1,:split]).all()
    assert (new[:,:,:lock]==o).all()
    assert abs(np.diff(new,axis=2)).max()<=8 and abs(new-o).max()<=34 and abs(new).max()<=34
    assert (new[:,:,stop:]==new[:,:,stop-1:stop]).all()
    return new


def paired(values):
    # Shape [sign,common opening,post]. Margin from edge, with failed power
    # held outside the interval. Prefer the same post choice whenever possible.
    keep = values.min(axis=0)
    ordinary = values[:,0,0].min()
    common = keep.max()
    branch = values.max(axis=-1).min(axis=0)
    i = int(np.argmax(branch))
    j = [int(k) for k in values[:,i].argmax(axis=1)]
    return dict(baseline=float(ordinary),late=float(branch[0]),common=float(common),
                active=float(branch[i]),separate=float(values.max(axis=(1,2)).min()),
                opening=i,after=j,common_index=list(map(int,np.unravel_index(keep.argmax(),keep.shape))),
                factual=float(values[0,0,0]),flipped=float(values[1,0,0]))


def evaluate(r,raw,test):
    u = np.asarray(r['commands'][0],int)
    trace = raw['trace'][r['cut']:]
    assert r['seed']==raw['seed']
    np.testing.assert_array_equal(u*(360/4096),[t['issued'] for t in trace])
    first,second = splits(trace)
    result = dict(seed=r['seed'],offer=raw['offer'],lock=r['lock'],first=first,second=second,
                  spin=r['params'][-4],angle=raw['angle'],cases={})
    h = test(r['params'],u[None])[0]
    np.testing.assert_allclose(h[h[:,3]>0],r['checks'][0],rtol=0,atol=1.e-7)
    for key,cut in (('first',first),('second',second)):
        if cut is None:
            continue
        new = family(r,cut)
        actions,idx = np.unique(new.reshape(-1,*u.shape),axis=0,return_inverse=True)
        idx = idx.reshape(len(PRE),len(POST))
        # Permit the physical solver to stop after the third encounter.
        def values(s,delta,subset=None):
            p = np.asarray(r['params']).copy()
            p[-4] = s*p[-4]+delta
            cmd = actions if subset is None else actions[subset]
            out = test(p,cmd,limit=3)
            assert (out[:,0,3]>0).all()
            assert np.all(out[:,0,3]<(p[107]+cut)/30)
            v,z,radius = out[:,1,:3].T
            return np.where((v>.05)&(z>=.045),1000*(.076-radius),-1.)
        nominal,robust = [],[]
        for s in SIGNS:
            margin = values(s,0.)
            nominal.append(margin[idx])
            for dx in VARIANTS[1:]:
                active = margin>=0
                if active.any():
                    margin[active] = np.minimum(margin[active],values(s,dx,active))
            robust.append(margin[idx])
        still = values(0,0.)[idx]
        result['cases'][key] = dict(n=len(actions),nominal=paired(np.asarray(nominal)),
                                    robust=paired(np.asarray(robust)),still=float(still.max()),
                                    still_base=float(still[0,0]))
    return result


def stats(rows):
    out = {}
    for cut in ('first','second'):
        available = [r['cases'][cut] for r in rows if cut in r['cases']]
        group = dict(n=len(rows),available=len(available))
        for k in ('nominal','robust'):
            names = ('baseline','factual','flipped','late','common','active','separate')
            group[k] = {name:[sum(c[k][name]>=m for c in available) for m in (0,5)] for name in names}
        group.update({k:sum(c[k]>=0 for c in available) for k in ('still','still_base')})
        out[cut] = group
    return out


def inputs(panel,files):
    if panel=='table':
        f = ROOT/'prefix.json'
        files.add(f)
        rows = json.loads(f.read_text())['rows']
        for g in range(4):
            path = ROOT.parent/f'cl1490_same_handle/table-{g}.json.gz'
            files.update([path,ROOT.parent/f'cl1491_spin_pair/table-{g}.json.gz'])
            yield from zip(rows[g*2:g*2+2],load(path),strict=True)
    else:
        for g in range(4):
            path = support.SOURCE/panel/'vision'/f'local/part-{g}.json.gz'
            p = support.ROOT/f'{panel}_vision_{g}.json'
            files.update([p,path])
            yield from zip(json.loads(p.read_text())['rows'],load(path)[:8],strict=True)


def main(panel):
    files = {ROOT/'PROTOCOL.md',Path(__file__),fork.sim.CPP,fork.CONTACT,
             *[Path(m.__file__) for m in (source,support,fork,fork.sim,cue)]}
    with fork.runtime() as test:
        rows = [evaluate(r,raw,test) for r,raw in inputs(panel,files)]
    s = stats(rows)
    initial = stats([r for r in rows if r['offer']==0])
    print(panel,s,initial,round(support.cpu(),3),flush=True)
    doc = dict(panel=panel,stats=s,initial=initial,rows=rows,openings=PRE,posts=POST,
               pins=cue.pins(files),cpu=support.cpu())
    with (ROOT/f'{panel}.json').open('x') as f:
        json.dump(doc,f,allow_nan=False)
        f.write('\n')


if __name__=='__main__':
    import sys
    main(sys.argv[1])

"""Rebuild decisions, verify exact retention and evaluate one direct movement."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2370_neighbor_curriculum as C
from .tt4_transfer_trial import _hash,_read,_write

S,P = C.S,C.P
ROOT = Path('artifacts/tt2371_curriculum_exam')
PLAN = ROOT/'protocol.json'
DATA = ROOT/'exam.npz'


def design():
    ROOT.mkdir()
    files = [Path(__file__),Path(C.__file__),C.PLAN]
    files.extend(C.ROOT/f'{mode}.{ext}' for mode in C.MODES for ext in ('npz','json'))
    p = _read(C.PLAN)
    p['pins'].update(S.W.T.G.B.A.pins(files))
    _write(PLAN,dict(p,retention='Reissue the 13 verified movements after practice. '
        'Also compare against TT2051 on all 99 earlier low arrivals for '
        'interference. Report the later 28 separately. No updates on either '
        'exam or hidden trials in movement choice.'))


def restore(mode,d,models):
    f = C.ROOT/f'{mode}.npz'
    assert _read(f.with_suffix('.json'))==dict(plan=_hash(C.PLAN),data=_hash(f))
    with np.load(f) as pack:
        r = dict(pack)
    idx = r['k']
    np.testing.assert_array_equal(idx,d['mixed' if mode=='shuffle' else 'order'])
    np.testing.assert_array_equal(np.sort(idx),np.arange(14,77))
    key = np.repeat(r['x'],2,axis=0)
    eta = np.repeat(r['eta'],2)
    enc,ref = (r[k].reshape(-1,32,5) for k in ('enc','ref'))
    def grade(name):
        feat,ok = P.G.features(key,eta,enc,ref,name)
        return models[name].predict(feat),ok
    val,ok = grade('body')
    fallback,good = grade('command')
    assert good.all()
    val[~ok] = fallback[~ok]
    np.testing.assert_allclose(val.reshape(-1,2),r['grade'],atol=1.e-12,rtol=0.)
    mem = C.Memory(mode,d)
    for j,k in enumerate(idx):
        x,prior = d['x'][k],d['base'][k]
        first,source = mem.choose(x,prior)
        assert source==r['source'][j]
        def replay(z,grade):
            sl = slice(0,2) if grade else slice(2,None)
            np.testing.assert_array_equal(z,r['moves'][j,sl])
            return r['paid'][j,sl],r['grade'][j] if grade else None
        z,y,_ = C.lesson(k,first,prior,replay)
        mem.observe(k,x,z,y)
    for x,z,k in mem.good:
        chosen,j = mem.choose(x,d['base'][k])
        assert j==k and np.array_equal(chosen,z)
    dist = np.linalg.norm(d['x'][idx]-d['x'][r['source']],axis=1)
    donors = r['source']>=0
    overlap = donors&(d['launches'][idx]==d['launches'][r['source']])
    def summary(g):
        wins = r['paid'][g]
        return dict(first=int(wins[:,0].sum()),six=int(wins.any(1).sum()),
            paired=int(r['shifts'][g].all(1).sum()),
            reused=int(donors[g].sum()),repeat_launch=int(overlap[g].sum()),
            first_outside=int((wins[:,0]&~overlap[g]).sum()))
    return mem,dict(rapid=summary(idx<34),deep=summary(idx>=34),all=summary(idx>=14),
                    median_distance=float(np.median(dist[donors])) if donors.any() else None,
                    retained=len(mem.good))


def players():
    with np.load(C.INPUT) as pack:
        d = dict(pack)
    for k,v in C.make_input().items():
        np.testing.assert_array_equal(d[k],v)
    assert set(d['held_launches']).isdisjoint(d['launches'])
    train = P.B.load()
    models = {k:P.G.train(train,k) for k in ('body','command')}
    mem,summary = {},{}
    for mode in C.MODES:
        mem[mode],summary[mode] = restore(mode,d,models)
    return d,mem,summary


def run(slot):
    design()
    assert all(_hash(Path(f))==v for f,v in _read(PLAN)['pins'].items())
    d,mem,summary = players()
    _write(ROOT/'practice.json',summary)
    a,m,sim = S.L.setup(int(slot))
    cases = S.P.data(m)
    with np.load(S.P.ROOT/'carry.npz') as f:
        np.testing.assert_array_equal([r[2] for r in cases],f['prefix'])
        old = f['result'][:,0,0].astype(bool)
        x = f['x']
    prior = S.L.infer(x,S.P.F.Q.S.models()[0])
    selection = np.r_[d['test'],np.arange(99),158+d['anchor']]
    rows = []
    with S.L.P.T.course(a),S.L.P.S.C.NEAR.local.partner.enabled([]):
        for j,i in enumerate(selection):
            g,_,prefix,c,latch,ref,q,eta,key,_ = cases[i]
            if g==2:
                assert prefix==d['prefix'][i-158]
            np.testing.assert_array_equal(x[i],key)
            choices = [mem[k].choose(key,prior[i]) for k in C.MODES]
            z = np.array([r[0] for r in choices])
            src = np.array([r[1] for r in choices])
            if g==2:
                for k,mode in enumerate(C.MODES):
                    if mode not in ('cold','local'):
                        assert src[k]==i-158
            u = S.P.T.motion(ref,m.limits,q,eta,z)
            unique,ix = np.unique(u,axis=0,return_inverse=True)
            y = S.D.score(a,sim,c,latch,unique)['legal'].astype(bool)
            assert y[ix[-1]]==old[i]
            shifts = np.zeros((len(y),2),bool)
            if g and y.any():
                for h,dz in enumerate((-.001,.001)):
                    shifts[y,h] = S.D.score(a,sim,S.A.shifted(a,c,dz),latch,unique[y])['legal']
            rows.append(dict(i=i,g=g,prefix=prefix,z=z,source=src,paid=y[ix],paired=shifts[ix].all(1)))
    np.savez_compressed(DATA,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})


if __name__=='__main__':
    run(sys.argv[1])

"""Test five selected practice strokes and one unconditional stroke."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2353_shared_strokes as C
from .tt4_transfer_trial import _hash,_read,_write

S,P = C.S,C.P
ROOT = Path('artifacts/tt2354_stroke_transfer')
PLAN = ROOT/'protocol.json'
DATA = ROOT/'held.npz'


def run(slot):
    ROOT.mkdir()
    files = [Path(__file__),C.PLAN,C.BANK,C.BANK.with_suffix('.json')]
    files.extend(C.ROOT/f'part-{i}.{ext}' for i in range(3) for ext in ('npz','json'))
    files.extend(C.T.ROOT/f'part-{i}.{ext}' for i in range(3) for ext in ('npz','json'))
    p = _read(C.PLAN)
    p['pins'].update(S.W.T.G.B.A.pins(files))
    _write(PLAN,p)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    with np.load(C.BANK) as b:
        extra = b['z'][np.r_[b['chosen'],b['top']]]
    with np.load(C.D.DATA) as d:
        base,priors = d['start'],d['prefix']
    a,m,sim = S.L.setup(int(slot))
    rapid = S.cases(m)[S.N:]
    drill = P.U.sources(m)
    optics = P.U.D.Z.E.bank()[2]
    rows = []
    with S.L.P.T.course(a),S.L.P.S.C.NEAR.local.partner.enabled([]):
        for k in range(63):
            if k<20:
                r,c,latch,ref,q,eta,*_ = rapid[k]
            else:
                r,_,w,c,latch = drill[k-20]
                t = w['ticks'][0]
                ref = t['ref']
                q,eta = S.P.K.predict(t['x'],optics)
            assert priors[k]==r['prefix']
            z = np.vstack([base[k],extra])
            paid,shifts = C.evaluate(a,m,sim,c,latch,ref,q,eta,z)
            rows.append(dict(paid=paid,shifts=shifts,prefix=r['prefix']))
    np.savez_compressed(DATA,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})


def report():
    assert all(_hash(Path(f))==h for f,h in _read(PLAN)['pins'].items())
    src = C.combine()
    with np.load(C.BANK) as b:
        for k,v in src.items():
            np.testing.assert_array_equal(b[k],v)
    _,old,_ = C.H.load()
    with np.load(DATA) as f:
        y = f['paid']
        robust = y&f['shifts'].all(2)
        np.testing.assert_array_equal(f['prefix'],old['prefix'])
        np.testing.assert_array_equal(y[:,:6],old['win'][:,:6])
        np.testing.assert_array_equal(f['shifts'][:,:6],old['shifts'][:,:6])
    assert y.shape==(63,12)
    training = src['paid'][:,1:]&~src['own']
    train_pair = training&src['shifts'][:,1:].all(2)
    counts = [[int(j),int(training[:,j].sum()),int(train_pair[:,j].sum())]
              for j in [*src['chosen'],src['top']]]
    groups = {}
    for name,sl in [('rapid',slice(20)),('drill',slice(20,63))]:
        def score(cols):
            v = y[sl][:,cols]
            z = robust[sl][:,cols]
            picked = z[np.arange(len(z)),v.argmax(1)]
            return dict(n=int(v.any(1).sum()),paired=int(z.any(1).sum()),
                        selected=int(picked.sum()))
        groups[name] = dict(prior=score([0]),top=score([11]),old=score(list(range(6))),
                            new=score([0,6,7,8,9,10]))
    sets = list(groups.values())
    single = all(g['top'][m]>g['prior'][m] for g in sets for m in ['n','paired'])
    practice = (sum(g['new']['n']-g['old']['n'] for g in sets)>=3 and
                all(g['new'][m]>=g['old'][m] for g in sets for m in ['n','paired']))
    return dict(protocol=_hash(PLAN),data=_hash(DATA),bank=len(training.T),
        transfer=int(training.any(0).sum()),paired=int(train_pair.any(0).sum()),counts=counts,
        groups=groups,single=single,practice=practice)


if __name__=='__main__':
    run(sys.argv[1])
    s = report()
    _write(ROOT/'summary.json',s)
    print(s)

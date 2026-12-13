"""Measure how changing each joint affects an attempted low return in practice."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2270_low_transfer as P, tt2161_face_audit as B
from .tt4_transfer_trial import _read,_write,_hash

L,T,W,C = P.L,P.T,P.W,B.C
ROOT = Path('artifacts/tt2300_low_response')
PLAN = ROOT/'protocol.json'
DATA = ROOT/'probe.npz'
N = 99
STEP = .32


def design():
    ROOT.mkdir(exist_ok=True)
    assert not DATA.exists()
    files = [Path(__file__),Path(P.__file__),Path(B.__file__),Path(C.__file__),
             P.ROOT/'summary.json',P.ROOT/'carry.npz',C.PLAN,L.DATA]
    _write(PLAN,dict(pins={**_read(P.PLAN)['pins'],**W.T.G.B.A.pins(files)},
        step=STEP,n=N,method='Follow TT2270 splits and low projection criterion. '
        'Probe both signs of each of ten joint program coordinates at the earlier '
        '99 approaches only. Record precontact state of ball and paddle, including '
        'nearest approach on misses, native departure and legal award. Check all '
        'unchanged programs against TT2270. Earlier probes are training data for '
        'a public camera and body to joint correction. No probes or simulator '
        'signals at deployment. Historical development only.'))


def offsets():
    d = np.eye(10)*STEP
    return np.vstack([np.zeros(10),d,-d])


def run(slot):
    design()
    a,m,sim = L.setup(int(slot))
    items = P.data(m)
    x = np.stack([it[8] for it in items])
    with np.load(P.ROOT/'carry.npz') as f:
        np.testing.assert_array_equal(x,f['x'])
        np.testing.assert_array_equal([it[2] for it in items],f['prefix'])
        old = f['result'][:,0,0]
    base = L.infer(x,P.F.Q.S.models()[0])
    batch = []
    with L.P.T.course(a),L.P.S.C.NEAR.local.partner.enabled([]):
        for i,it in enumerate(items):
            g,idx,prefix,c,latch,ref,q,eta,key,height = it
            assert (g==0)==(i<N)
            z = base[i]+(offsets() if g==0 else offsets()[:1])
            u = T.motion(ref,m.limits,q,eta,z)
            s,motion = C.trial(a,sim,c,latch,u)
            assert s['legal'][0]==old[i]
            batch.append(dict(motion=motion,legal=s['legal'],approach=s['approach'],
                              exit=s['exit'],landing=s['landing']))
    data = {k:np.stack([r[k] for r in batch[:N]]) for k in batch[0]}
    data.update({'initial_'+k:np.stack([r[k][0] for r in batch]) for k in batch[0]})
    np.savez_compressed(DATA,**data,x=x,base=base,pose=[it[6] for it in items],
                        eta=[it[7] for it in items],ref=[it[5] for it in items])
    s = report()
    _write(ROOT/'summary.json',s)
    print(s['results'])


def report():
    with np.load(DATA) as f,np.load(P.ROOT/'carry.npz') as v:
        np.testing.assert_array_equal(v['x'],f['x'])
        np.testing.assert_array_equal(f['initial_legal'],v['result'][:,0,0])
        for k in ('legal','approach','motion','exit','landing'):
            np.testing.assert_allclose(f['initial_'+k][:N],f[k][:,0])
        g = v['groups']
        y = f['legal'].astype(bool)
        assert y.shape==(N,21)
        results = {}
        for j,name in enumerate(('train','later','challenge','probes')):
            a,m,w = [f[('initial_' if j<3 else '')+k] for k in ('approach','motion','legal')]
            stats = B.features(a,m)
            mask = g==j if j<3 else np.s_[:,1:]
            results[name] = {k:[int(w[mask][stats[k][mask]].sum()),int(stats[k][mask].sum())]
                             for k in ('face','rim','back','miss')}
    return dict(plan=_hash(PLAN),data=_hash(DATA),results=results,
                covered=int(y.any(1).sum()),rescued=int((y.any(1)&~y[:,0]).sum()))


if __name__=='__main__':
    run(sys.argv[1])

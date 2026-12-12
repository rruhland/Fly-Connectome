"""Reconstruct the direct predictions and reissue awarded contacts in the arena."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2163_inverse_contact as I, tt1785_depth_native as V
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path('artifacts/tt2164_contact_native')
L,R,K = I.L,I.R,I.K


def infer(t,limits,optics,fits):
    q,eta = K.predict(t['x'],optics)
    key = I.key(t,q,eta)
    z = np.stack([np.zeros(10)]+[I.predict(key,m) for m in fits])
    return I.P.motion(t,limits,q,eta,z,I.C.A.J)


def run():
    ROOT.mkdir()
    fits = I.models(I.C.load())
    optics = R.B.Z.E.bank()[2]
    a,m,_ = L.setup(2)
    a.max_steps = 1000000
    files = [Path(__file__),Path(I.__file__),Path(V.__file__),Path(V.W.__file__),
             I.PLAN,I.ROOT/'summary.json',K.DATA,I.ROOT/'effects.npz']
    with np.load(files[-1]) as f:
        expected = dict(f)
    _,test = R.B.packets(m)
    rows = []
    with L.P.T.course(a),L.P.S.C.NEAR.local.partner.enabled([]):
        for i,(r,pt,w,c,latch) in enumerate(test,I.N):
            files.append(Path(r['f']))
            u = infer(w['ticks'][0],m.limits,optics,fits)
            np.testing.assert_array_equal(u,expected['moves'][i])
            with (R.B.C.R if i<43 else R.B.Z.P.partner).enabled(a):
                for j in np.flatnonzero(expected['legal'][i]):
                    v = V.verify(a,pt,w,r['leg'],u[j],expected['exit'][i,j,2:5])
                    print(i,j,v['launch'],v['exit_error'],flush=True)
                    rows.append(dict(i=i,option=int(j),prefix=r['prefix'],**v))
    _write(ROOT/'summary.json',dict(pins=I.W.T.G.B.A.pins(files),rows=rows))


if __name__=='__main__':
    run()

"""Reissue camera-initialized deep practice in the full arena through award."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2090_depth_geometry as H, tt1785_depth_native as V
from .tt4_transfer_trial import _hash,_read,_write

ROOT = Path('artifacts/tt2091_deep_native')
Z,L,D = H.Z,H.L,H.D


def run():
    ROOT.mkdir()
    a,m,_ = L.setup(0)
    a.max_steps = 1000000
    src = H.ROOT/'summary.json'
    files = [Path(__file__),Path(H.__file__),Path(V.__file__),Path(V.W.__file__),src,Z.PLAN,Z.DATA,H.K.DATA]
    trials = _read(src)['rows'][15:]
    optics = Z.E.bank()[2]
    rows = []
    with Z.study(),L.P.T.course(a),Z.P.partner.enabled(a),L.P.S.C.NEAR.local.partner.enabled([]):
        data = list(D.load(m,0))
        for s in trials:
            r,pt,w,_,_ = data[s['i']]
            assert r['prefix']==s['prefix'] and s['optical']['paid']
            files.append(Path(r['f']))
            t = w['ticks'][0]
            q,eta = H.K.predict(t['x'],optics)
            u, = H.T.motion(t['ref'],m.limits,q,eta,s['optical']['z'])
            result = V.verify(a,pt,w,r['leg'],u,s['optical']['exit'])
            print(r['launch'],result['exit_error'],flush=True)
            rows.append(dict(prefix=r['prefix'],**result))
    _write(ROOT/'summary.json',dict(pins=H.W.T.G.B.A.pins(files),rows=rows))


if __name__=='__main__':
    run()

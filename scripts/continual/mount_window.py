"""CL025. A base-placement diagnosis using the measured rotary arm model."""
import json
from pathlib import Path
import sys
from time import process_time

import numpy as np

from . import braking
from .early_recovery import digest
from .response_screen import read

ROOT = Path('artifacts/cl025_mount_window')
PLAN = ROOT/'PROTOCOL.md'
DATA = ROOT/'windows.npz'
OFFSETS = dict(standard=[0.,0.,0.],down=[0.,0.,-.06],rear=[0.,-.11,0.],both=[0.,-.11,-.06])
FIELDS = ('geometry','travel','drive','speed','free')
BASE = Path('artifacts/tt2362_face_access/windows.npz')


def capture():
    start = process_time()
    sys.setrecursionlimit(5000)
    from scripts.experimental import tt2362_face_access as t
    l = t.L
    a,m,_ = t.S.L.setup(0)
    flight = l.B.H.native.NativeBallFlight(a)
    src = read(braking.ROOT/'cases.json')['rows']
    files = [Path(__file__),PLAN,DATA,BASE,braking.ROOT/'cases.json',braking.DATA,
             Path(l.__file__),Path(t.__file__),Path(l.S.__file__),l.S.body.MODEL]
    with np.load(BASE) as old:
        reference = old['result']
        np.testing.assert_array_equal(old['limits'],m.limits)
        np.testing.assert_array_equal(old['prefix'],[r['prefix'] for r in src[:14]])
    base_arm = l.S.body.Arm()
    bank = l.S.sample(base_arm,*m.limits[1:,:5])
    items = []
    for group,_,r,p,w in t.T.C.D.B.V.records():
        if group=='drill':
            break
        assert r['prefix']==src[len(items)]['prefix']
        files.append(Path(r['f']))
        trace = np.r_[np.zeros(6),w['ticks'][0]['q'][:5]][None]
        path = t.path(flight,r,p,w)
        items.append((trace,path))
    assert len(items)==34
    results = np.full((len(OFFSETS),len(items),5,21),np.nan)
    samples = np.zeros(results.shape[:2],int)
    for i,(name,delta) in enumerate(OFFSETS.items()):
        arm = l.S.body.Arm()
        # First three basis vectors are fixed world x, y and z.
        arm.coef[:3,0] += delta
        np.testing.assert_allclose(arm.pose(bank[0][:12])[:,:3],
                                   base_arm.pose(bank[0][:12])[:,:3]+delta,atol=1e-12)
        tree = l.cKDTree(bank[1]+delta)
        for j,(trace,path) in enumerate(items):
            try:
                hits = l.positions(path,bank,tree,arm,trace,m.limits)
            except ValueError as exc:
                if 'need at least one array to concatenate' not in str(exc):
                    raise
                continue
            samples[i,j] = len(hits)
            results[i,j] = l.screen(hits,trace,m.limits,arm)
        if i==0:
            np.testing.assert_allclose(results[0,:14],reference,atol=1e-9,rtol=0)
        print(name, np.isfinite(results[i,:,0,0]).sum(),round(process_time()-start,2),flush=True)
    np.savez_compressed(DATA,witness=results,samples=samples,limits=m.limits,
                        q=np.stack([tr[0,6:] for tr,_ in items]),delta=list(OFFSETS.values()))
    pins = {str(p.resolve().relative_to(Path.cwd())):digest(p) for p in files}
    (ROOT/'cases.json').write_text(json.dumps(dict(pins=pins,cpu=process_time()-start),indent=2)+'\n')


if __name__=='__main__':
    capture()

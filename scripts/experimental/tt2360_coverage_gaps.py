"""Locate failed transfers before and after native face contact."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2353_shared_strokes as C, tt2161_face_audit as B
from .tt4_transfer_trial import _hash,_read,_write

S = C.S
ROOT = Path('artifacts/tt2360_coverage_gaps')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir()
    files = [Path(m.__file__) for m in (C,S,B,B.C,C.D.B.V)]
    files += [Path(__file__),C.PLAN,C.BANK,C.BANK.with_suffix('.json'),B.C.PLAN]
    files.extend(C.ROOT/f'part-{j}.{ext}' for j in range(3) for ext in ('npz','json'))
    p = _read(C.PLAN)
    p['pins'].update(S.W.T.G.B.A.pins(files))
    _write(PLAN,dict(pins=p['pins'],method='Repeat TT2353 all 329 absolute '
        'winners on each of the 14 earlier TT2260 low approaches. Match '
        'native outcomes and record TT2160 precontact geometry. Compare '
        'the nine without a paired donor against the five with one. Include '
        'own winners separately. Measure time from first positive optical '
        'vertical velocity in the original log to the native hit, and replay '
        'the identical joint commands after perturbed incoming heights for '
        'every nominal winner. Original optics are a timing reference only. '
        'No player receives event times, contact or native ball information.'))


def public():
    rows = []
    for group,_,r,_,w in C.D.B.V.records():
        if group!='practice':
            break
        t = w['ticks']
        j = next(i for i,v in enumerate(t) if v['x'] is not None and v['x'][5]>0)
        rows.append(dict(prefix=r['prefix'],launch=r['launch'],leg=r['leg'],j=j,
                         first=t[0]['x'],rise=t[j]['x']))
    assert len(rows)==S.N
    return rows


def run(slot):
    slot = int(slot)
    assert all(_hash(Path(f))==h for f,h in _read(PLAN)['pins'].items())
    old = C.combine()
    a,m,sim = S.L.setup(slot)
    items = S.cases(m)
    obs = public()
    rows = []
    with S.L.P.T.course(a),S.L.P.S.C.NEAR.local.partner.enabled([]):
        for i in range(slot,S.N,3):
            r,c,latch,ref,q,eta,base,*_ = items[i]
            assert r['prefix']==old['prefix'][i]==obs[i]['prefix']
            z = np.vstack([base,old['z']])
            u = S.P.T.motion(ref,m.limits,q,eta,z)
            s,twist = B.C.trial(a,sim,c,latch,u)
            win = s['legal'].astype(bool)
            np.testing.assert_array_equal(win,old['paid'][i])
            shifted = np.zeros((len(win),2,4))
            if win.any():
                for j,dz in enumerate([-.001,.001]):
                    h,v = B.C.trial(a,sim,S.A.shifted(a,c,dz),latch,u[win])
                    f = B.features(h['approach'],v)
                    shifted[win,j] = np.stack([h['legal'],f['face'],f['rim'],f['miss']],1)
            np.testing.assert_array_equal(shifted[:,:,0],old['shifts'][i])
            rows.append(dict(i=i,win=win,shifted=shifted,approach=s['approach'],motion=twist,
                exit=s['exit'],landing=s['landing'],eta=eta,ref=ref,pose=q))
            print(i,sum(win),flush=True)
    path = ROOT/f'part-{slot}.npz'
    np.savez_compressed(path,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})
    _write(path.with_suffix('.json'),dict(data=_hash(path),plan=_hash(PLAN)))


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])

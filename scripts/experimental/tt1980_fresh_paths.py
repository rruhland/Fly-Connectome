"""Reissue each actual TT1952 path with the earlier whole strokes at onset."""
from pathlib import Path
from unittest.mock import patch
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt1953_lesson_audit as J, tt1942_impact_replay as C
from .tt4_transfer_trial import _read,_write,_hash

L,W,P,D = J.L,J.L.W,C.P,C.D
ROOT = Path('artifacts/tt1980_fresh_paths')
ROLES = ('prior','online','frozen')


def design():
    ROOT.mkdir()
    for role in ROLES:
        src = L.ROOT/role
        root = ROOT/role
        root.mkdir()
        files = [Path(m.__file__) for m in (J,L,W,W.T,C,C.Z,D,D.B,P,P.E)]
        files += [Path(__file__),src/'protocol.json',src/'fixed.json',L.BANK,J.ROOT/'summary.json']
        groups = []
        for i,h in enumerate(_read(src/'fixed.json')['files']):
            f = src/f'fixed-{i:02}.json.gz'
            assert _hash(f)==h
            files.append(f)
            for j,pt in enumerate(D.read(f)['points']):
                rows = [dict(r,program=pt['credit'][r['leg']]['eligibility']['program'])
                        for r in D.B.point_rows(pt,i,'tt1952') if r['leg']]
                if rows:
                    groups.append(dict(panel='tt1366',f=str(f),j=j,rows=rows))
        assert sum(len(g['rows']) for g in groups)==_read(src/'fixed.json')['coverage']['answered']
        _write(root/'protocol.json',dict(pins=W.T.G.B.A.pins(files),role=role,
            offsets=[0,6],groups=groups,method='Reissue every earned follow-up in the TT1952 '
            'prior, online and frozen arms at onset and +6. Keep paths separate because '
            'an edited return changes the next ball. Compare recorded choice to all 13 '
            'prior whole strokes from onset. Use the actual chosen movement as baseline. '
            'Check legal and departure replay. Isolated diagnosis after the pilot.'))


def study(role):
    assert role in ROLES
    root = ROOT/role
    return patch.multiple(C,ROOT=root,PLAN=root/'protocol.json',DATA=root/'physical.npz')


def load(m,role,off):
    with study(role):
        yield from C.load(m,off)


def capture(role,slot):
    with study(role):
        C.capture(slot)


def run(role,slot):
    root = ROOT/role
    assert all(_hash(Path(k))==h for k,h in _read(root/'protocol.json')['pins'].items())
    with np.load(L.BANK) as f:
        z,coef = f['z'],f['coef']
    P.S.C.worker([int(slot)])
    a = P.S.M.WORLD[0][0]
    m,sim = P.T.motor('prior'),P.cache._env(a).engine.predict
    rows,out = [],[]
    arm = W.V.R.Arm()
    with P.T.course(a),P.S.C.NEAR.local.partner.enabled([]):
        for r,pt,w,c,latch in load(m,role,0):
            t = w['ticks'][0]
            moves = W.T.motion(t['x'],t['ref'],m.limits,coef,z,0)
            u = np.concatenate([D.tape(pt,w['t'])[None],moves])
            s = D.score(a,sim,c,latch,u)
            y = s['legal']
            assert y[0]==y[r['program']]==r['paid']
            np.testing.assert_allclose(s['exit'][0,2:5],s['exit'][r['program'],2:5],atol=1.e-7)
            rows.append(dict(prefix=r['prefix'],launch=r['launch'],leg=r['leg'],program=r['program'],
                key=W.key([t],None,0).tolist(),**J.A.describe(arm,pt,r['leg'])))
            out.append({k:s[k] for k in ('legal','exit','landing','approach')})
    f = root/'effects.npz'
    np.savez_compressed(f,**{k:np.stack([o[k] for o in out]) for k in out[0]})
    y = np.stack([o['legal'] for o in out]).astype(bool)
    stats = dict(n=len(y),legal=int(y[:,0].sum()),saved=int((~y[:,0]&y.any(1)).sum()),
                 covered=int(y.any(1).sum()),per_action=y.sum(0).tolist())
    _write(root/'options.json',dict(data=_hash(f),source=_hash(root/'summary.json'),rows=rows,stats=stats))
    print(role,stats)


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])

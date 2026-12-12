"""Check which winning rising strokes survive a one-control error in phase."""
from pathlib import Path
from unittest.mock import patch
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2044_live_lift as R
from .tt4_transfer_trial import _hash,_read,_write

E,H = R.E,R.H
D,P = E.D,E.P
ROOT = Path('artifacts/tt2046_phase_margin')
ROLES = ['prior','online']


def design():
    ROOT.mkdir()
    for mode in ROLES:
        path = R.ROOT/mode
        folder = ROOT/mode
        folder.mkdir()
        paths = [Path(m.__file__) for m in (R,E,H,H.T,H.B.K,D,D.B,P,P.E)]
        paths += [Path(__file__),R.BANK,path/'fixed.json',path/'protocol.json']
        groups = []
        for i,h in enumerate(_read(path/'fixed.json')['files']):
            f = path/f'fixed-{i:02}.json.gz'
            assert _hash(f)==h
            paths.append(f)
            for j,pt in enumerate(D.read(f)['points']):
                rows = [dict(v,program=pt['credit'][v['leg']]['eligibility']['program'])
                        for v in D.B.point_rows(pt,i,'tt2044') if v['leg']]
                if rows:
                    groups.append(dict(panel='tt1366',f=str(f),j=j,rows=rows))
        _write(folder/'protocol.json',dict(pins=R.W.T.G.B.A.pins(paths),groups=groups,offsets=[0],
            method='Diagnostic. Use actual recorded tape as column zero on both '
            'TT2044 paths. Compare all 61 alternatives and shift the 35 rises one '
            'control early or late using the predicted phase only. Measure wins '
            'stable to both shifts, cures from changing timing alone and rescues '
            'on actual losses. Never pass these outcomes to the player.'))


def shifts(t,limits,fit,bank):
    u = np.zeros((2,len(bank),32,5))
    for kind in ('prior','learned'):
        ix = [i for i,r in enumerate(bank) if r['kind']==kind]
        q,eta = H.B.K.predict(t['x'],fit,kind=='learned')
        for j,off in enumerate((-1,1)):
            u[j,ix] = H.T.motion(t['ref'],limits,q,eta+off,[bank[i]['z'] for i in ix])
    return u.reshape(-1,32,5)


def run(mode,slot):
    assert mode in ROLES
    folder = ROOT/mode
    coach = E.bank()
    out = []
    with patch.object(E,'ROOT',ROOT),E.study(mode):
        D.run(slot)
        assert not _read(folder/'summary.json')['errors']
        a = P.S.M.WORLD[0][0]
        m,sim = P.T.motor('prior'),P.cache._env(a).engine.predict
        with P.T.course(a),P.S.C.NEAR.local.partner.enabled([]):
            for r,pt,w,c,latch in D.load(m,0):
                t = w['ticks'][0]
                moves = np.concatenate([D.tape(pt,w['t'])[None],E.motions(t,m.limits,coach),
                                        shifts(t,m.limits,*coach[2:])])
                s = D.score(a,sim,c,latch,moves)
                k = r['program']
                assert s['legal'][0]==s['legal'][k]==r['paid']
                np.testing.assert_allclose(s['exit'][0,2:5],s['exit'][k,2:5],atol=1.e-7)
                out.append(s['legal'])
    path = folder/'effects.npz'
    np.savez_compressed(path,y=np.stack(out).astype(bool))
    _write(folder/'effects.json',dict(data=_hash(path),source=_hash(folder/'summary.json')))
    print(mode,report(mode))


def report(mode):
    folder = ROOT/mode
    src = _read(folder/'effects.json')
    assert _hash(folder/'summary.json')==src['source'] and _hash(folder/'effects.npz')==src['data']
    rows = _read(folder/'summary.json')['rows']
    with np.load(folder/'effects.npz') as f:
        y = f['y']
    assert y.shape==(len(rows),132)
    programs = np.array([r['program'] for r in rows])
    np.testing.assert_array_equal(y[:,0],y[np.arange(len(rows)),programs])
    np.testing.assert_array_equal(y[:,0],[r['paid'] for r in rows])
    rise = y[:,27:].reshape(len(y),3,35)
    stable = rise.all(1)
    losses = ~y[:,0]
    selected = rise[programs>=27,:,programs[programs>=27]-27]
    return dict(arrivals=len(y),losses=int(losses.sum()),old_save=int(y[losses,1:27].any(1).sum()),
        rise_save=int(rise[losses,0].any(1).sum()),saved=int(y[losses,1:62].any(1).sum()),
        stable_save=int(stable[losses].any(1).sum()),with_shifts=int(y[losses].any(1).sum()),
        winning_rises=int(rise[:,0].sum()),stable_wins=int(stable.sum()),
        used=len(selected),legal=int(selected[:,0].sum()),stable=int(selected.all(1).sum()),
        timing_only=int((~selected[:,0]&selected.any(1)).sum()))


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])

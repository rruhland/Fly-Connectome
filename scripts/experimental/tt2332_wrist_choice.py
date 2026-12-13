"""Can previously trained motor choices rescue the opening without a teacher?"""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2331_wrist_witness as V, tt2283_relative_choice as M
from .tt4_transfer_trial import _read,_write,_hash

T = V.T
F = M.F
ROOT = Path('artifacts/tt2332_wrist_choice')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(m.__file__) for m in (V,M,F,F.R,F.W.M,T,T.S.W.V)]
    files.extend([Path(__file__),V.ROOT/'summary.json',M.PLAN,F.BANK,T.S.P.PLAN])
    _write(PLAN,dict(pins={**_read(V.ROOT/'summary.json')['pins'],**T.S.W.T.G.B.A.pins(files)},
        method='After inspecting first TT2330 awards, apply prior fixed rules '
        'unchanged to opening public inputs. Online player ordinarily uses '
        'TT937 on openings. Here compare the learned rise as first movement '
        'of TT2330, the 71-case frozen TT2054 selector, removing the floor '
        'as in TT2283, and onset height at most 1.04 m as in TT2270. '
        'No feedback between these previously recorded openings. Keep '
        '7694 in each separate tally and exclude it for paired differences. '
        'TT2054 learned on TT994 as alternative, applied here to TT937. '
        'No new trajectories or streak credit. Require an exact arena '
        'witness before counting any new direct win.',
        gate='Pursue a rule with a saved first return in either view and '
        'no displaced wins across both. Verify direct actions in full arena.'))


def options(x,q,bank):
    key = F.W.M.key(dict(x=x,q=q),bank['center'])
    normal = F.Credit(bank['x'],bank['y'],'frozen')
    relative = M.Relative(bank['x'],bank['y'],'frozen')
    h = float(T.S.W.V.flight(x)[1])
    return dict(values=normal.predict(key).tolist(),height=h,
                actions=dict(original=0,always=1,prior=int(normal.choose(key)[0]),
                             relative=int(relative.choose(key)[0]),low=int(h<=T.S.P.LIMIT)))


def report():
    assert all(_hash(Path(f))==v for f,v in _read(PLAN)['pins'].items())
    with np.load(F.BANK) as f:
        bank = dict(f)
    rows = []
    for i in range(8):
        limits = np.array(_read(T.source(i,'retained'))['limits'])
        for r in _read(T.path(i))['rows']:
            t = dict(x=r['public'],q=r['q'],ref=r['ref'])
            o = options(t['x'],t['q'],bank)
            pose,eta = T.S.P.K.predict(t['x'],bank)
            u = T.S.P.T.motion(t['ref'],limits,pose,eta,T.starts(t)[0])[0]
            np.testing.assert_allclose(u,F.gesture(t,limits,bank,1),atol=1.e-12)
            paid = [r['paid'],bool(r['curves']['earlier'][0][0])]
            rows.append(dict(i=i,role=r['role'],launch=r['launch'],paid=paid,**o))
    stats = {}
    for role in T.ROLES:
        g = [r for r in rows if r['role']==role]
        stats[role] = {}
        for mode in g[0]['actions']:
            old = np.array([r['paid'][0] for r in g])
            y = np.array([r['paid'][r['actions'][mode]] for r in g])
            stats[role][mode] = dict(total=int(y.sum()),saved=np.flatnonzero(y&~old).tolist(),
                lost=np.flatnonzero(old&~y).tolist(),changed=[r['i'] for r in g if r['actions'][mode]])
    passed = [mode for mode in stats[T.ROLES[0]] if any(s[mode]['saved'] for s in stats.values())
              and not any(s[mode]['lost'] for s in stats.values())]
    return dict(plan=_hash(PLAN),rows=rows,stats=stats,provisional=passed)


if __name__=='__main__':
    design()
    s = report()
    _write(ROOT/'summary.json',s)
    print(s['stats'],s['provisional'])

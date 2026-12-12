"""Do four jointly trained movements help in real rapid play?"""
from pathlib import Path
from unittest.mock import patch
from contextlib import contextmanager
import sys
import numpy as np
from . import tt1604_credit_audit as J, tt1651_shared_strokes as C
from .tt4_transfer_trial import _hash,_read,_write
F,G,E,A = J.F,J.G,C.E,J.F.A
ROOT = Path('artifacts/tt1652_live_strokes')
BANK = ROOT/'bank.npz'
MODES = ('online','prior','frozen','cold')


def design():
    ROOT.mkdir()
    s = _read(C.ROOT/'summary.json')
    train = s['rows'][:97]
    hist = [r for r in _read(E.ROOT/'summary.json')['rows'][:82] if r['paid']]
    np.savez_compressed(BANK,x=[r['early'] for r in train],
        y=np.array([r['legal'] for r in train],float)[:,[0,6,7,8,9]],
        offsets=s['offsets'][5:],obs=[r['early'] for r in hist],
        labels=[r['label'] for r in hist],center=_read(E.PLAN)['center'])
    with patch.multiple(A,ROOT=ROOT,SEED=16521212,N=12):
        deck,n,sources = A.allocate()
    _write(ROOT/'sources.json.gz',sources)
    assert set(map(int,deck['fingerprints'])).isdisjoint(r['launch'] for r in s['rows'])
    assert set(deck['fingerprints'].values()).isdisjoint(r['release'] for r in s['rows'])
    src = F.ROOT/'online/protocol.json'
    p = _read(src)
    files = [Path(m.__file__) for m in (F,G,J,C,E,C.H,A)]
    files += [Path(__file__),src,C.ROOT/'summary.json',C.PLAN,BANK,ROOT/'sources.json.gz']
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    for mode in MODES:
        folder = ROOT/mode
        folder.mkdir()
        _write(folder/'protocol.json',dict(p,deck=deck,mode=mode,allocator_files=n,
            method='12 fresh TT1366 starts per role. TT1651 net two but two wins '
            'displaced and no coverage advantage over random. Test the online vs '
            'frozen contrast in full games. Four shared strokes, TT1602 values, '
            'TT1603 direct interface. Unchanged TT994 on prior. Cold lacks prior '
            'paired awards but retains strokes. Frozen disables new value updates. '
            'All retain own TT994 experience through arm faults only. Opponent '
            'misses preserve count. No change to openings. Full reissue.',
            gate='At least two net matched rescues vs prior, at least one vs frozen, '
            'total above prior, cold and frozen, no median or zero regression vs prior, '
            'at least 99 percent replies. Development only.'))


def gesture(ticks,limits,bank,k):
    assert 1<=k<=4
    sign = E.A.A.side(ticks[0]['x'])
    q = E.A.key(ticks,bank['center'])[1]
    y = E.predict(bank['obs'],bank['labels'],q)
    base = E.A.A.fold([y[:5]+2*y[5:]],sign,bank['center'])[0]
    goal = C.H.options(base,sign,bank['offsets'][k-1:k])
    return E.drive(ticks[6]['ref'],goal,np.asarray(limits))[0]


@contextmanager
def study():
    with patch.multiple(G,ROOT=ROOT,BANK=BANK,MODES=MODES,gesture=gesture):
        yield


def run(mode,slot):
    with study():
        G.run(mode,slot)
        G.witness(mode)


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])

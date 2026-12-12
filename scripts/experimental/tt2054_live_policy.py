"""Test direct transfer and online choice between just the new and ordinary motor."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2053_second_practice as Q
from .tt4_transfer_trial import _hash,_read,_write

G,S,W = Q.G,Q.S,Q.W
R = G.R
L,U = R.L,R.U
ROOT = Path('artifacts/tt2054_live_policy')
BANK = ROOT/'bank.npz'
SEED = 20541212
MODES = ['online','frozen','prior','direct','initial']


def design():
    ROOT.mkdir(exist_ok=True)
    assert not BANK.exists()
    assert _read(S.ROOT/'summary.json')['passed']
    with patch.multiple(U,ROOT=ROOT,SEED=SEED,N=12):
        deck,n,sources = U.allocate()
    _write(ROOT/'sources.json.gz',sources)
    rows,x,y,b = G.load()
    assert b==204 and set(map(int,deck['fingerprints'])).isdisjoint(r['launch'] for r in rows)
    for mode in ('prior','online'):
        keys = _read(R.ROOT/mode/'protocol.json')['deck']['fingerprints']
        assert set(keys.values()).isdisjoint(deck['fingerprints'].values())
    with np.load(Q.DATA) as f:
        # Pre-update outcomes from TT2053, before any fitting to the second block.
        later = f['records'][0,:,0,0,0].astype(bool)
    m,_ = S.models()
    with np.load(R.BANK) as f:
        np.savez_compressed(BANK,x=x[133:b],y=np.column_stack([y[133:b,0],later]),
            motor_x=m['x'],motor_base=m['base'],motor_coef=m['coef'],
            keys=f['keys'],coef=f['fitcoef'],center=f['center'],start=S.L.get_base()[1])
    src = R.ROOT/'online/protocol.json'
    p = _read(src)
    files = [Path(m.__file__) for m in (G,S,Q,Q.K,Q.T,Q.L,R,L,U)]
    files += [Path(__file__),BANK,src,S.PLAN,S.DATA,S.ROOT/'summary.json',
              Q.PLAN,Q.DATA,Q.L.DATA,ROOT/'sources.json.gz']
    p['pins'].update(W.T.G.B.A.pins(files))
    assert all(_hash(Path(k))==v for k,v in p['pins'].items())
    assert not p['start']['credit_updates']
    for mode in MODES:
        folder = ROOT/mode
        folder.mkdir()
        _write(folder/'protocol.json',dict(p,mode=mode,deck=deck,allocator_files=n,seed=SEED,
          method='Fresh TT1366 games. Twelve complete starts per role. Every serve '
          'uses ordinary TT994. Direct plays the TT2051 learned stroke on all earned '
          'replies. Initial uses stroke 40 instead. Prior uses TT994 throughout. '
          'Online chooses TT994 or TT2051 from public onset and only 71 out-of-fit '
          'paired practice outcomes. Update with each chosen outcome across starts. '
          'Frozen omits selector updates. Keep ordinary learning on ordinary actions. '
          'Native replay, no tuning, no teacher or simulator labels at deployment.',
          gate='Credit direct transfer for at least three net first matched saves vs '
          'initial, more total returns and no median decline. For online promotion '
          'require two net saves vs prior, positive net vs frozen, no decline in '
          'median or zeros vs prior, more total than every other role and >=99% replies.'))


def gesture(t,limits,bank,k):
    assert k in (1,2)
    q,eta = Q.K.predict(t['x'],bank)
    z = bank['start']
    if k==1:
        v = W.M.key(t,bank['center'])
        model = {name:bank['motor_'+name] for name in ('base','x','coef')}
        z = Q.L.infer(v,model)[0]
    return Q.T.motion(t['ref'],np.asarray(limits),q,eta,z)[0]


class Credit(R.Credit):
    def choose(self,q):
        if self.mode in ('direct','initial'):
            return (1 if self.mode=='direct' else 2),1
        return super().choose(q)

    def feedback(self,q,k,win):
        if self.mode=='online':
            super().feedback(q,k,win)


@contextmanager
def study():
    with patch.multiple(L,ROOT=ROOT,BANK=BANK,MODES=MODES,gesture=gesture),patch.object(L.S,'Credit',Credit):
        yield


def play(mode,slot):
    with study():
        L.play(mode,slot)


def witness(mode):
    with study():
        L.witness(mode)


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])

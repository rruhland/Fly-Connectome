"""Retain familiar approaches by reading earlier public stroke outcomes."""
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import tt1402_prior_memory as E, tt1189_early_games as Early, tt1251_mixed_pressure as Pressure
from .tt4_transfer_trial import _hash,_read,_write

Q = E.Q
X,F,H = Q.X,Q.X.F,Q.X.H
ROOT = Path('artifacts/tt1403_protected_games')
BANK = ROOT/'memory.npz'
PANELS = {'1366':X.B,'1189':Early,'1251':Pressure}
Base = H.T.Select


def design():
    ROOT.mkdir(exist_ok=True)
    assert not BANK.exists() and _read(E.ROOT/'summary.json')['passed']
    cfg = _read(E.PLAN)
    assert all(_hash(Path(f))==h for f,h in cfg['pins'].items())
    ids,x,y = map(np.array,zip(*E.training(cfg)))
    np.savez_compressed(BANK,x=x,y=y,scale=cfg['scale'])
    for label,source in PANELS.items():
        dest = ROOT/label
        dest.mkdir()
        p = _read(source.PLAN)
        assert not set(map(int,p['deck']['fingerprints']))&set(ids)
        files = [Path(__file__),Path(E.__file__),Path(Q.__file__),Path(X.__file__),
                 E.PLAN,E.ROOT/'summary.json',BANK,source.PLAN,source.ROOT/'prior.json',
                 X.PLAN,F.PLAN]
        p['pins'].update(_read(F.PLAN)['pins'])
        p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
        p.update(fixed=_read(F.PLAN)['fixed'],roles=['fixed'],
            method='TT1402 frozen memory of past outcomes gates TT1396. Ordinary '
            'TT994 updates remain live and carry through each 12-start panel. '
            'Use original panel partner, physics, openings and initial memory. '
            'All historical. Known one, two and two incumbent triggers on 1366, '
            '1189 and 1251 respectively. TT1389 included isolated 1189 and 1251 '
            'approaches. No new motion choices or post-hoc gate changes. Verify '
            'activated and unchanged trajectories and exact first changes.',
            gate='Require no matched lost wins and no new zeros, higher total '
            'on at least two panels, no median loss and >=99% physical replies '
            'on each. No qualification.')
        _write(dest/'protocol.json',p)


def votes(memory,x,q):
    z = np.r_[x[:6],q[:5]]
    d = np.linalg.norm((memory['x']-z)/memory['scale'],axis=1)
    return int(memory['y'][np.argsort(d,kind='stable')[:5]].sum())


class Select(F.Marked):
    def step(self,j,x,q,prev,ref,limits):
        if j==0:
            self.keep = not E.D.left(x) or votes(self.bank,x,q)>=3
        if self.keep:
            return Base.step(self,j,x,q,prev,ref,limits)
        return super().step(j,x,q,prev,ref,limits)


def run(label,slot):
    root = ROOT/label
    plan = root/'protocol.json'
    with np.load(BANK) as data:
        Select.bank = dict(data)
    with (patch.object(F,'Marked',Select),patch.object(H.H,'S',PANELS[label].S),
          patch.object(H,'INDICES',_read(plan)['indices']),patch.multiple(F,ROOT=root,PLAN=plan)):
        F.run(slot)


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])

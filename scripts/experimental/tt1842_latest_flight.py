"""Exploratory ablation of retained tilt on the four new TT1840 releases."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import tt1840_optical_drift as L
from .tt4_transfer_trial import _hash,_read,_write

P = L.P
ROOT = Path('artifacts/tt1842_latest_flight')
PLAN = ROOT/'protocol.json'
JOBS = [(s,k) for s,k in L.JOBS if s not in L.ARCHIVE]


class Latest(L.Drift):
    def step(self,x,q,ref):
        n = len(self.updates)
        u = super().step(x,q,ref)
        if len(self.updates)!=n:
            # The command for this tick is already fixed. Only replace the
            # bias for future commands. Preserve gain and saturation exactly.
            last = self.updates[-1]
            self.correction = float(np.clip(-.16*last['error']/(8*self.rise),-.022,.022))
            last['correction'] = self.correction
        return u


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = L.check()
    for f in (L.PLAN,Path(__file__)):
        p['pins'][str(f.resolve().relative_to(Path.cwd()))] = _hash(f)
    p.update(arms=['latest'],jobs=JOBS,seeds=[s for s,k in JOBS],profiles=[k for s,k in JOBS],
             method='After seeing initial TT1840 runs, repeat its four new releases '
             'with zero memory of previous tilt corrections at each new update. '
             'No change to current-flight gain or clipping. Descriptive only.')
    _write(PLAN,p)


def run(slot):
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    assert p['jobs']==[list(row) for row in JOBS]
    with (P.J.G.longer_neck(),patch.object(P.B.board,'drawing',P.H.B.drawing),
          P.B.env(int(slot)) as (venue,hw),P.B.board.builder(P.B.SPEC),
          patch.object(P.D,'PROFILES',L.PROFILES),patch.object(P.T.K,'Fixed',Latest)):
        assert hw==_read(P.H.pilot.ROOT/'summary.json')['hardware']
        guard = P.J.audit.drops.audit_cad()
        for seed,key in JOBS:
            w = P.D.make_world(key,view='hybrid')
            try:
                P.S.A.X.U.configure(w,venue)
                z = P.S.drop(w,venue[3],seed,p['priors']['span'],L.CAP)
                proof = P.D.check_drop(z['trial'],guard)
                _write(ROOT/f'{seed}-latest.json.gz',
                       dict(z,proof=proof,protocol=_hash(PLAN),arm='latest',profile=key))
                print(seed,key,z['trial']['score'],z['trial']['reason'],flush=True)
            finally:
                w.close()


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])

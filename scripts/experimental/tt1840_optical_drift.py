"""One update to a depth correction per optically observed returning flight."""
from dataclasses import asdict
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np

from . import tt1790_sustained_transfer as R
from .tt1067_return_skill import ballistic,crossing
from .tt1114_usable_face import offset
from .tt4_transfer_trial import _read,_write,_hash

P = R.P
ROOT = Path('artifacts/tt1840_optical_drift')
PLAN = ROOT/'protocol.json'
PROFILES = dict(R.PROFILES,B=P.PROFILES['B'])
ARCHIVE = dict(zip(_read(R.PLAN)['seeds'],_read(R.PLAN)['profiles'],strict=True))
JOBS = list(ARCHIVE.items())+list(zip(range(1840121201,1840121205),'DCDB',strict=True))
CAP = 270


class Drift(P.T.Measured):
    """Learn a bounded additive tilt during a single bout, reset at release."""
    lower = -.38

    def reset(self):
        super().reset()
        self.correction = 0.
        self.updates = []

    def step(self,x,q,ref):
        # Use the fixed contact response and all the original motor limits.
        # Only the transient tilt adjustment is learned within the bout.
        old = self.bias[1]
        self.bias[1] = old+self.correction
        try:
            u = super().step(x,q,ref)
        finally:
            self.bias[1] = old
        # hits is the oscillator's optical reversal history. Require a
        # descending post-reversal track so the first apex is unaffected.
        if (x is not None and self.hits and len(self.h)>=8 and x[5]<0 and
                (not self.updates or self.updates[-1]['flight']!=len(self.hits))):
            p,v = ballistic(self.h[-10:],self.g)
            if v[2]<0:
                t = crossing(p,v,self.center[2]+.026,self.g)
                target = self.center[1]+offset()+self.memory[-1][1]-self.home
                error = float(p[1]+t*v[1]-target)
                # Small tilt d changes expected flight depth by approximately
                # (2 * launch speed) * flight time * d = 8 * rise * d.
                self.correction = float(np.clip(.9*self.correction-.16*error/(8*self.rise),
                                                -.022,.022))
                self.updates.append(dict(tick=self.t,flight=len(self.hits),error=error,
                                         correction=self.correction))
        return u


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(R.PLAN)
    files = [Path(__file__),R.PLAN,R.ROOT/'summary.json',Path(R.__file__)]
    files += [R.ROOT/f'{seed}-span_free.json.gz' for seed in ARCHIVE]
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    p.update(physics={k:asdict(v) for k,v in PROFILES.items()},jobs=JOBS,
             seeds=[a for a,b in JOBS],profiles=[b for a,b in JOBS],
             arms=['span_free','drift'],cap=CAP,
             method='Frozen TT1750 versus a bounded leaky depth integrator. '
             'Use only camera trajectories and the public body estimate. '
             'Reset at each release. Require identical first command history '
             'through first apex. No fitting before first drop. Reuse the '
             'two known TT1790 baselines, then test separately four new paired '
             'releases. Count consecutive verified rises to physical loss or '
             '270 commands. Survival test on fresh releases requires more '
             'ten-flight runs and no loss of any baseline ten-flight run. '
             'Report each endpoint, first shared contacts and all updates.')
    _write(PLAN,p)


def check():
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    assert p['physics']=={k:asdict(v) for k,v in PROFILES.items()}
    assert p['jobs']==[list(x) for x in JOBS] and p['cap']==CAP
    assert p['priors']==P.T.priors()
    return p


def run(slot):
    p = check()
    start = time.process_time()
    with (P.J.G.longer_neck(),patch.object(P.B.board,'drawing',P.H.B.drawing),
          P.B.env(int(slot)) as (venue,hw),P.B.board.builder(P.B.SPEC),
          patch.object(P.D,'PROFILES',PROFILES)):
        assert hw==_read(P.H.pilot.ROOT/'summary.json')['hardware']
        guard = P.J.audit.drops.audit_cad()
        for seed,key in JOBS:
            w = P.D.make_world(key,view='hybrid')
            try:
                P.S.A.X.U.configure(w,venue)
                for arm in p['arms']:
                    if seed in ARCHIVE and arm=='span_free':
                        continue
                    cls = Drift if arm=='drift' else P.T.Measured
                    with patch.object(P.T.K,'Fixed',cls),patch.object(cls,'lower',-.38):
                        z = P.S.drop(w,venue[3],seed,p['priors']['span'],CAP)
                    proof = P.D.check_drop(z['trial'],guard)
                    _write(ROOT/f'{seed}-{arm}.json.gz',
                           dict(z,proof=proof,protocol=_hash(PLAN),arm=arm,profile=key))
                    print(seed,key,arm,z['trial']['score'],z['trial']['reason'],
                          round(time.process_time()-start,1),flush=True)
            finally:
                w.close()


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])

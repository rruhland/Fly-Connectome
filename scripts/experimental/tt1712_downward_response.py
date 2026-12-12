"""First-drop comparison of table response estimates and the downward speed limit."""
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch
import sys
import time

import numpy as np

from . import tt1711_separate_flights as F
from .tt4_transfer_trial import _hash,_read,_write

M = F.M
S,J,B,H,D = M.S,M.J,M.B,M.H,M.D
K = S.A.X.K
ROOT = Path('artifacts/tt1712_downward_response')
PLAN = ROOT/'protocol.json'
# label: prior, minimum requested normal velocity (m/s)
ARMS = {'original':('game',-.04), 'split':('split',-.04),
        'game_free':('game',-.38), 'span_free':('span',-.38), 'split_free':('split',-.38)}


class Measured(K.Fixed):
    """Same TT1069 oscillator. Widen only the negative side of its impulse clip."""
    lower = -.04

    def step(self,x,q,ref):
        u = super().step(x,q,ref)
        self.request = None
        if self.last is not None:
            at,point,tilt,speed,aim = self.last
            needed = (aim-self.e*speed)/(1+self.e)
            magnitude = np.clip(needed,self.lower,.38)
            self.request = [float(needed),float(magnitude)]
            if self.lower<-.04 and needed<-.04:
                phase = self.t/60+self.delay-at
                omega = np.pi*self.g/aim
                wave = magnitude/omega*np.sin(np.clip(phase*omega,-np.pi,np.pi/2))
                cmd = np.r_[np.clip(point[0]-self.center[0],-.05,.05)*.5,
                            tilt[0],tilt[1]+wave/self.lever]
                self.drive = self.start+self.inverse@cmd
                rate = (np.clip(self.drive+self.trim,self.lo,self.hi)-ref[:5])/self.stride
                u = np.r_[np.clip(rate,-.35,.35),0.]
        return u


def priors():
    fits = F.estimates()
    assert fits==_read(F.ROOT/'summary.json')
    return dict(game=_read(M.T.C.MODEL)['restitution'],**fits['response'])


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    pins = _read(F.D.ROOT/'summary.json')['pins']
    files = [Path(m.__file__) for m in (F.D,F,F.F,S,S.A,S.A.X.U,K,J.D.M,M.T.C)]
    files += [Path(__file__),F.ROOT/'summary.json',F.D.ROOT/'summary.json',
              M.T.C.MODEL,S.A.END,M.T.C.A.MODEL,J.FIT]
    pins.update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    _write(PLAN, dict(arms=ARMS,priors=priors(),pins=pins,cap=32,physics=asdict(M.DRIVE),
        seeds=list(range(1712121201,1712121209)),target=S.W.RISE,
        method='After TT1672 overshoots, new matched releases in the same '
        'synthetic setting. Reset to TT1290 table state and set only the '
        'optical rebound estimate and/or the oscillator speed floor. '
        'No bounce examples in estimation, no online updates. No changes '
        'to torque, reference, joint or command limits. Primary comparison '
        'split_free vs original. Require all 40 first contacts awarded, '
        'at least six of eight wins, and at least 20% lower first rise '
        'mean absolute error. Compare to game_free and span_free to '
        'distinguish estimate from actuator effects. Keep split alone.'))


def run(slot):
    p = _read(PLAN)
    assert all(_hash(Path(f))==v for f,v in p['pins'].items())
    assert priors()==p['priors'] and asdict(M.DRIVE)==p['physics']
    start = time.process_time()
    with (J.G.longer_neck(), patch.object(B.board,'drawing',H.B.drawing),
          B.env(int(slot)) as (venue,hw), B.board.builder(B.SPEC),
          patch.object(D,'PROFILES',dict(transfer=M.DRIVE))):
        assert hw==_read(H.pilot.ROOT/'summary.json')['hardware']
        guard = J.audit.drops.audit_cad()
        w = D.make_world('transfer',view='hybrid')
        try:
            S.A.X.U.configure(w,venue)
            for seed in p['seeds']:
                for arm,(kind,lower) in ARMS.items():
                    with patch.object(K,'Fixed',Measured),patch.object(Measured,'lower',lower):
                        z = S.drop(w,venue[3],seed,p['priors'][kind],p['cap'])
                    proof = D.check_drop(z['trial'],guard)
                    _write(ROOT/f'{seed}-{arm}.json.gz',
                           dict(z,proof=proof,protocol=_hash(PLAN),arm=arm))
                print(seed, round(time.process_time()-start,1),flush=True)
        finally:
            w.close()


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])

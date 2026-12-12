"""Sustained three-way test of the TT1750 first-drop combination."""
from dataclasses import asdict,replace
from pathlib import Path
import sys
import time
from unittest.mock import patch

from . import tt1750_changed_contact as P
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt1790_sustained_transfer')
PLAN = ROOT/'protocol.json'
PROFILES = {
    'C':replace(P.PROFILES['A'],mass=.965,stiffness=.927,damping=1.062,friction=1.078,
                gain=1.018,strength=.947,armature=.973,tau_ms=7.15,half_play_counts=1.075,
                bearing_deg=244.,mean_mps=.43,gust_mps=.22,gust_hz=.94),
    'D':replace(P.PROFILES['B'],mass=1.095,stiffness=1.127,damping=.898,friction=.837,
                gain=.887,strength=.892,armature=1.146,tau_ms=12.35,half_play_counts=1.793,
                bearing_deg=61.,mean_mps=.57,gust_mps=.28,gust_hz=.68)}
ARMS = {k:P.ARMS[k] for k in ('span_free','original','game_free')}
CAP = dict.fromkeys(ARMS,270)


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = P.check()
    files = [Path(__file__),Path(P.__file__),P.PLAN,P.ROOT/'summary.json']
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    p.update(arms=ARMS,cap=CAP,physics={k:asdict(v) for k,v in PROFILES.items()},
        seeds=[1790121201,1790121202],profiles=list(PROFILES),
        method='One new matched hybrid release on each of two unplayed '
        'contact, mass, actuator and gust settings. Freeze TT1750 controls '
        'and priors. No bounce learning. Stop on physical loss or at 270 '
        'commands (4.5 s). Require at least ten consecutive verified rises '
        'from first contact on both span_free releases. Compare to original '
        'and game_free, the same wider speed range with TT1066 prior. '
        'Capped counts do not break survival ties. Compare paired first ten '
        'mean absolute rise errors when available and report every terminal '
        'condition. Diagnostic only, one release per setting.')
    _write(PLAN,p)


def run(slot):
    p = _read(PLAN)
    t0 = time.process_time()
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    assert p['physics']=={k:asdict(v) for k,v in PROFILES.items()}
    assert p['priors']==P.T.priors()
    with (P.J.G.longer_neck(), patch.object(P.B.board,'drawing',P.H.B.drawing),
          P.B.env(int(slot)) as (venue,hw),P.B.board.builder(P.B.SPEC),
          patch.object(P.D,'PROFILES',PROFILES)):
        assert hw==_read(P.H.pilot.ROOT/'summary.json')['hardware']
        guard = P.J.audit.drops.audit_cad()
        for seed,key in zip(p['seeds'],p['profiles'],strict=True):
            w = P.D.make_world(key,view='hybrid')
            try:
                P.S.A.X.U.configure(w,venue)
                for arm,(kind,lower) in ARMS.items():
                    with patch.object(P.T.K,'Fixed',P.T.Measured),patch.object(P.T.Measured,'lower',lower):
                        z = P.S.drop(w,venue[3],seed,p['priors'][kind],CAP[arm])
                    proof = P.D.check_drop(z['trial'],guard)
                    _write(ROOT/f'{seed}-{arm}.json.gz',
                           dict(z,proof=proof,protocol=_hash(PLAN),arm=arm,profile=key))
                    print(key,arm,z['trial']['score'],z['trial']['reason'],
                          round(time.process_time()-t0,1),flush=True)
            finally:
                w.close()


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])

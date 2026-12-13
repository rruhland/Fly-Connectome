"""Fresh wrist-only first drops testing the source of motor lead and adaptation."""
from dataclasses import asdict,replace
from pathlib import Path
import sys
from unittest.mock import patch
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2349_transfer_audit as U
from .tt4_transfer_trial import _hash,_read,_write

C,A,F,L = U.C,U.A,U.F,U.L
E = C.E
ROOT = Path('artifacts/tt2380_wrist_timing')
PLAN = ROOT/'protocol.json'
ROLES = ('table','three','zero','frozen')
PROFILES = dict(
    AM=replace(F.PROFILES['AJ'],gravity=.88,mass=1.14,stiffness=1.11,gain=.97,bearing_deg=232.,mean_mps=.67),
    AN=replace(F.PROFILES['AI'],gravity=1.11,mass=.91,friction=.87,gain=1.03,bearing_deg=138.,mean_mps=.66),
    AO=replace(F.PROFILES['AL'],gravity=.92,mass=.86,drag=1.18,damping=1.12,bearing_deg=16.,mean_mps=.68),
    AP=replace(F.PROFILES['AK'],gravity=1.08,mass=1.11,drag=.89,gain=.94,bearing_deg=330.,mean_mps=.61))
JOBS = list(zip(range(2380121301,2380121305),PROFILES,strict=True))


def design():
    ROOT.mkdir()
    files = [Path(__file__),Path(U.__file__),C.PLAN,U.ROOT/'summary.json',Path(E.T.B.N.M.__file__)]
    pins = {**_read(C.PLAN)['pins'],**L.W.pins(files)}
    _write(PLAN,dict(pins=pins,jobs=JOBS,roles=ROLES,cap=L.CAP,physics={k:asdict(v) for k,v in PROFILES.items()},
        method='Four new simulated wrist-only drops, 720 commands. Start from TT2256 '
        'calibration and assumed 0.8 without bounce experience. Compare lead from '
        'table encoder model, three control ticks (50 ms), zero lead and table '
        'lead with tilt, gravity and response updates frozen. Same TT2342 slide. '
        'Report first-rise MAE from 120 mm, uninterrupted from release, every '
        'physical ending and total awards. No extra retry on failed rise.',
        gate='Seek 30 consecutive on three of four. Credit table timing over '
        'approximate timing only with more thirties, no fewer at cap and lower '
        'first-rise MAE. For lead vs zero and learning vs frozen require two '
        'additional thirties each. Treat as pilot.'))


def actor(nominal,limits,role):
    assert role in ROLES
    m = C.actor(nominal,limits,role)
    if role=='three':
        b = m.bounce
        step = b.step
        def approximate(x,q,ref):
            if b.start is None:
                with patch.object(E.T.B.N.M,'lag',lambda *args:3/60):
                    return step(x,q,ref)
            return step(x,q,ref)
        b.step = approximate
    return m


def path(k,role):
    return ROOT/f'{k}-{role}.json.gz'


def run(slot):
    i = int(slot)
    seed,k = JOBS[i]
    A.check(_read(PLAN))
    nominal,_ = A.cameras()
    with (E.J.G.longer_neck(),patch.object(E.B.board,'drawing',E.H.B.drawing),
          E.B.env(i) as (venue,hw),E.B.board.builder(E.B.SPEC),
          patch.object(E.D,'PROFILES',PROFILES)):
        assert hw==_read(E.H.pilot.ROOT/'summary.json')['hardware']
        guard = E.J.audit.drops.audit_cad()
        w = E.D.make_world(k,view='wrist')
        try:
            E.A.X.U.configure(w,venue)
            for role in ROLES:
                if path(k,role).exists():
                    assert _read(path(k,role))['protocol']==_hash(PLAN)
                    continue
                m = actor(nominal,w.limits,role)
                before = m.bounce.state()
                t,rgb = E.A.drop(w,m,seed,L.CAP)
                proof = E.D.check_drop(t,guard)
                rise = F.D.H.replay(w,t)
                _write(path(k,role),dict(role=role,protocol=_hash(PLAN),hardware=hw,
                    trial=t,rgb=rgb,history=m.history,limits=np.asarray(w.limits).tolist(),
                    before=before,final=m.bounce.state(),delay=m.bounce.delay,proof=proof,rise=rise))
                print(k,role,F.B.count(t),t['score'],t['reason'],t['ticks'],flush=True)
        finally:
            w.close()


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])

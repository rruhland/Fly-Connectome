"""Test the TT1840 centering correction at deployment with one camera."""
from dataclasses import asdict,replace
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
from . import tt1840_optical_drift as L
from .tt4_transfer_trial import _read,_write,_hash

P,A = L.P,L.P.S.A
ROOT = Path('artifacts/tt1830_wrist_drift')
PLAN = ROOT/'protocol.json'
PROFILES = dict(C=L.PROFILES['C'],D=L.PROFILES['D'],
    E=replace(L.PROFILES['D'],bearing_deg=272.,mean_mps=.54,gust_mps=.24,gust_hz=1.13,
              mass=1.132,stiffness=.942,damping=1.112,friction=.94,armature=1.08,
              tau_ms=9.7,gain=1.026,poll_steps=3,half_play_counts=1.596),
    F=replace(L.PROFILES['C'],bearing_deg=95.,mean_mps=.61,gust_mps=.31,gust_hz=.72,
              mass=.91,stiffness=1.082,damping=.867,friction=1.15,armature=1.11,
              tau_ms=11.95,gain=.939,poll_steps=4,half_play_counts=1.235))
JOBS = list(zip(range(1830121201,1830121205),'DCEF',strict=True))


def design():
    ROOT.mkdir()
    p = L.check()
    files = [Path(__file__),Path(L.__file__),L.PLAN,L.ROOT/'summary.json',Path(A.__file__),
             Path(A.sensor.shared.__file__),A.END]
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    p.update(jobs=JOBS,seeds=[a for a,b in JOBS],profiles=[b for a,b in JOBS],
        physics={k:asdict(v) for k,v in PROFILES.items()},
        method='On four fresh releases switch TT1840 to only wrist RGB and public '
        'body sensors after the original two-camera table calibration. Both '
        'players have zero prior bounce trials and the same TT1750 e. Matched '
        'frozen and online. D and C are seen physics. E and F mix contact, '
        'motor and wind outside previous combinations. Also run matched '
        'hybrid pairs on E and F. No cross-release updates. At most 270 '
        'commands, verify consecutive rises from first contact and first '
        'difference after first apex. Primary wrist claim requires >=3/4 '
        'online ten-flight runs including both unseen profiles and no loss '
        'of any frozen ten. Report each terminal and any missing tracks. '
        'A separate adaptation claim also requires beating frozen on the '
        'number of wrist ten-flight runs.')
    _write(PLAN,p)


def check():
    p = _read(PLAN)
    assert all(_hash(Path(f))==v for f,v in p['pins'].items())
    assert p['physics']=={k:asdict(v) for k,v in PROFILES.items()}
    assert p['jobs']==[list(j) for j in JOBS]
    return p


def run(slot,idx):
    p = check()
    seed,key = JOBS[int(idx)]
    with (P.J.G.longer_neck(), patch.object(P.B.board,'drawing',P.H.B.drawing),
          P.B.env(int(slot)) as (venue,hw),P.B.board.builder(P.B.SPEC),
          patch.object(P.D,'PROFILES',PROFILES)):
        assert hw==_read(P.H.pilot.ROOT/'summary.json')['hardware']
        guard = P.J.audit.drops.audit_cad()
        for view in (['wrist','hybrid'] if key in 'EF' else ['wrist']):
            w = P.D.make_world(key,view=view)
            try:
                A.X.U.configure(w,venue)
                for arm in p['arms']:
                    path = ROOT/f'{seed}-{view}-{arm}.json.gz'
                    if path.exists():
                        assert _read(path)['protocol']==_hash(PLAN)
                        continue
                    old = A.player
                    def player(world,rig,lens,state,mode):
                        return old(world,rig,view,state,mode)
                    cls = L.Drift if arm=='drift' else P.T.Measured
                    with patch.object(A,'player',player),patch.object(P.T.K,'Fixed',cls),patch.object(cls,'lower',-.38):
                        z = P.S.drop(w,venue[3],seed,p['priors']['span'],p['cap'])
                    assert z['trial']['view']==view
                    proof = P.D.check_drop(z['trial'],guard)
                    _write(path,dict(z,proof=proof,protocol=_hash(PLAN),arm=arm,profile=key))
                    print(seed,key,view,arm,z['trial']['score'],z['trial']['reason'],flush=True)
            finally:
                w.close()


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])

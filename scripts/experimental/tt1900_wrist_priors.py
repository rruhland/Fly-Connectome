"""Wrist-only TT1840 under hidden dynamics with selected table priors removed."""
from contextlib import contextmanager
from dataclasses import asdict, replace
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np

from . import tt1830_wrist_drift as W, tt1061_wrist_bounce as optical
from .tt4_transfer_trial import _read,_write,_hash

L,P,A = W.L,W.P,W.A
N = A.X.N
ROOT = Path('artifacts/tt1900_wrist_priors')
PLAN = ROOT/'protocol.json'
# Optical registration, arm plus lag, rebound.
ARMS = dict(full=(1,1,1),cold=(0,0,0),camera_only=(1,0,0),
            omit_camera=(0,1,1),omit_body=(1,0,1),omit_rebound=(1,1,0))
PROFILES = dict(
    G=replace(W.PROFILES['E'],mass=1.063,stiffness=.913,damping=1.084,friction=1.023,
              armature=1.045,gain=.927,strength=.934,tau_ms=8.32,half_play_counts=1.364,
              bearing_deg=237.,mean_mps=.461,gust_mps=.259,gust_hz=1.02),
    H=replace(W.PROFILES['F'],mass=.943,stiffness=1.097,damping=.931,friction=1.116,
              armature=1.128,gain=.896,strength=.909,tau_ms=10.89,half_play_counts=1.631,
              bearing_deg=77.,mean_mps=.524,gust_mps=.221,gust_hz=.824),
    I=replace(W.PROFILES['C'],mass=1.079,stiffness=1.043,damping=.964,friction=.897,
              armature=.987,gain=1.011,strength=.952,tau_ms=6.98,half_play_counts=.971,
              bearing_deg=174.,mean_mps=.369,gust_mps=.214,gust_hz=.994))
JOBS = list(zip(range(1900121201,1900121204),PROFILES,strict=True))


def design():
    ROOT.mkdir()
    base = W.check()
    files = [Path(m.__file__) for m in (W,L,N,N.M,N.M.T,P.J.E,optical,A.sensor.shared)]
    files += [Path(__file__),W.PLAN,P.J.FIT,N.M.T.A.MODEL]
    pins = base['pins']
    pins.update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    _write(PLAN,dict(pins=pins,physics={k:asdict(v) for k,v in PROFILES.items()},
        arms=ARMS,jobs=JOBS,cap=270,target=P.S.W.RISE,transfer=base['priors']['span'],
        method='Three fresh releases with three new hidden contact, actuation and '
        'wind profiles. All use identical TT1840 within-bout drift learning. '
        'Wrist RGB, reference and encoders only. No cross-release or prior '
        'bounce training. Toggle table registration, body with lag, rebound '
        'against TT1059 rough mount, TT1072 rough body without lag, e=0.5. '
        'No table game state. All retain surveyed camera chain and intrinsics, '
        'known task and physical dimensions. Primary: more ten-flight runs '
        'for full vs cold and at least two full. Secondary: first verified '
        'rise error, endpoints, and matched removals one component at a time. '
        'Never prefer higher bounce counts between time-capped runs.'))


def check():
    p = _read(PLAN)
    assert all(_hash(Path(f))==h for f,h in p['pins'].items())
    assert p['transfer']==P.T.priors()['span']
    assert p['arms']=={k:list(v) for k,v in ARMS.items()}
    assert p['jobs']==[list(j) for j in JOBS]
    assert p['physics']=={k:asdict(v) for k,v in PROFILES.items()}
    return p


@contextmanager
def body(fitted):
    if fitted:
        yield
    else:
        with patch.object(N.M.T.A,'Arm',N.Nominal),patch.object(N.M,'lag',lambda *args:0.):
            yield


class Actor:
    """Deploy only the bounce branch. No table policy or training state."""
    def __init__(self,nominal,limits,registration,rebound):
        self.nominal = nominal
        self.calibration = P.J.E.Registration(registration)
        self.bounce = m = L.Drift.__new__(L.Drift)
        # Empty initialization avoids loading the game response even briefly.
        N.M.T.KeepUp.__init__(m,limits,P.S.W.CENTER,P.S.W.RISE,'empty')
        m.online,m.role = False,'frozen'
        if rebound is not None:
            m.e = rebound
        self.history = []

    def begin(self,mode):
        assert mode=='bounce'
        self.bounce.reset()
        self.previous = None
        self.history.clear()

    def step(self,frames,q,ref):
        assert set(frames)=={'wrist'}
        sight = optical._sight(frames['wrist'])
        obs = None if sight is None else [*sight.center,float(sight.radius)]
        return self.command(sight,q,ref,obs)

    def command(self,sight,q,ref,obs):
        camera = self.calibration.at(self.nominal.at(q))
        point = optical.monocular(camera,sight)
        x = None
        if point is not None and self.previous is not None:
            x = np.r_[point,(point-self.previous)/P.S.W.DT]
        self.previous = point
        self.history.append([obs,q.tolist(),ref.tolist(),None if x is None else x.tolist()])
        return self.bounce.step(x,q,ref)


def actor(nominal,limits,arm,p):
    lens,_,response = ARMS[arm]
    return Actor(nominal,limits,_read(P.J.FIT) if lens else None,p['transfer'] if response else None)


def survey(cam):
    return dict(lens=asdict(cam.lens),gripper_links=cam.gripper_links,
                links=[{k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in asdict(j).items()}
                       for j in cam.links])


def run(slot):
    p = check()
    start = time.process_time()
    with (P.J.G.longer_neck(),patch.object(P.B.board,'drawing',P.H.B.drawing),
          P.B.env(int(slot)) as (venue,hw),P.B.board.builder(P.B.SPEC),
          patch.object(P.D,'PROFILES',PROFILES)):
        assert hw==_read(P.H.pilot.ROOT/'summary.json')['hardware']
        guard = P.J.audit.drops.audit_cad()
        nominal = P.H.initial(venue[3].wrist)
        for seed,key in JOBS:
            w = P.D.make_world(key,view='wrist')
            try:
                w.arena.model.camera(P.B.WRIST_CAMERA).fovy[0] = P.B.FOV
                for arm,(_,fitted,_) in ARMS.items():
                    path = ROOT/f'{seed}-{arm}.json.gz'
                    with body(fitted):
                        m = actor(nominal,w.limits,arm,p)
                        before = m.bounce.state()
                        trial,rgb = A.drop(w,m,seed,p['cap'])
                        assert before==m.bounce.state()
                    proof = P.D.check_drop(trial,guard)
                    _write(path,dict(protocol=_hash(PLAN),arm=arm,profile=key,trial=trial,
                        history=m.history,survey=survey(nominal),state=before,proof=proof,rgb=rgb,
                        limits=[x.tolist() for x in w.limits]))
                    print(key,arm,trial['score'],trial['reason'],round(time.process_time()-start,1),flush=True)
            finally:
                w.close()


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])

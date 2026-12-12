"""Immediate switch from TT1290 to one previously unplayed combination of dynamics."""
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch
import sys
from . import tt1265_oblique as sensor, tt1146_long_wrist as X, tt1290_oblique_streaks as O
from .tt4_transfer_trial import _hash,_read,_write

J,B,H,D,W = X.J,X.B,X.H,X.D,X.W
ROOT = Path('artifacts/tt1295_coupled_shift')
PLAN = ROOT/'protocol.json'
END = O.ROOT/'oblique-05.json.gz'
PHYSICS = D.Dynamics(poll_steps=3,tau_ms=10.,half_play_counts=1.5,
                     bearing_deg=218.,mean_mps=.48,gust_mps=.24,gust_hz=.82,
                     mass=1.14,stiffness=1.18,damping=.88,friction=.80,
                     armature=1.12,gain=.92,strength=.90)


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    state = _read(END)['end']
    assert state['bounce']['trials']==0 and state['bounce']['e']>.7
    files = [Path(m.__file__) for m in (J,B,H,D,W,X,X.K,X.N,O,sensor,sensor.shared)]
    files += [Path(__file__),O.PLAN,END,X.PLAN,J.FIT,ROOT.parent/'tt1291_oblique_witness/oblique-05.json']
    assert _hash(END)==_read(files[-1])['source']
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        arms=['carry','frozen','nominal'],views=['hybrid','wrist'],seed=1295121201,cap=600,
        physics=asdict(PHYSICS),method='Take the TT1290 revised table endpoint with '
        'no bounce history. First release on a held-out combination of ball '
        'mass, impact, actuator, sampled drive and gust changes. Player '
        'receives public RGB, encoders, targets and goal only. Compare online, '
        'fixed and nominal-arm players from the identical initial release. '
        'Use both lenses then repeat with exterior masked on the same rig '
        'and same initial table history. Cap ten seconds, admit early failures. '
        'Verify every flight by fresh native reissue. Named tasks, synthetic '
        'settings and known ball radius. No real-arm claims.',
        gate='Report all six. Seek >=10 verified bounces on first release '
        'for both carry views. No learning advantage claim from this one release.'))


def player(w,rig,view,checkpoint,arm):
    m = sensor.CameraPlayer(H.initial(rig.wrist),w.limits,W.CENTER,W.RISE,
        left=rig.fixed['left'] if view=='hybrid' else None,checkpoint=checkpoint)
    if arm!='carry':
        cls = X.K.Fixed if arm=='frozen' else X.Nominal
        m.bounce = cls(w.limits,W.CENTER,W.RISE)
    return m


def drop(w,m,seed,cap):
    m.begin('bounce')
    w.reset(seed)
    rgb = sha256()
    for j in range(cap):
        frames = w.rgb()
        for v in frames.values():
            rgb.update(v.tobytes())
        u = m.step(frames,w.arena.joints.copy(),w.arena.data.ctrl[w._axes].copy())
        if w.step(u):
            break
    return w.record(),rgb.hexdigest()


def run(view,slot):
    p = _read(PLAN)
    assert view in p['views'] and all(_hash(Path(f))==h for f,h in p['pins'].items())
    assert asdict(PHYSICS)==p['physics']
    state = _read(END)['end']
    rows = []
    with (J.G.longer_neck(),patch.object(B.board,'drawing',H.B.drawing),
          B.env(int(slot)) as (venue,hardware),B.board.builder(B.SPEC),
          patch.object(D,'PROFILES',{'coupled':PHYSICS})):
        assert hardware==_read(H.pilot.ROOT/'summary.json')['hardware']
        guard = J.audit.drops.audit_cad()
        for arm in p['arms']:
            w = D.make_world('coupled',view=view)
            try:
                X.U.configure(w,venue)
                nominal = arm=='nominal'
                with (patch.object(X.N.M.T.A,'Arm',X.N.Nominal if nominal else X.N.M.T.A.Arm),
                      patch.object(X.N.M,'lag',(lambda *args:0.) if nominal else X.N.M.lag)):
                    m = player(w,venue[3],view,state,arm)
                    before = m.checkpoint()
                    assert before['bounce']['trials']==0
                    tape,rgb = drop(w,m,p['seed'],p['cap'])
                    after = m.checkpoint()
                    assert before['table']==after['table']==state['table']
                    if arm=='carry':
                        assert before==state
                    if arm=='frozen':
                        assert before['bounce']==after['bounce']
                proof = D.check_drop(tape,guard)
                assert len(proof['verified'])==tape['score']
                f = ROOT/f'{view}-{arm}.json.gz'
                _write(f,dict(protocol=_hash(PLAN),before=before,after=after,
                              rgb=rgb,trial=tape,proof=proof))
                rows.append(dict(arm=arm,score=tape['score'],ticks=tape['ticks'],reason=tape['reason'],
                    updates=after['bounce']['trials'],gap=proof['gap'],digest=_hash(f)))
                print(view,rows[-1],flush=True)
            finally:
                w.close()
    _write(ROOT/f'{view}.json',dict(protocol=_hash(PLAN),rows=rows))


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])

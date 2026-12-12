"""Stress wrist transfer with a slower camera and transport delay."""
from pathlib import Path
from dataclasses import asdict
from hashlib import sha256
import sys
import numpy as np
from . import tt1090_clear_switch as B
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path('artifacts/tt1092_camera_delay')
PLAN = ROOT/'protocol.json'
G,V,W,M,P = B.G,B.V,B.W,B.M,B.P


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    pins = _read(B.PLAN)['pins']
    files = [Path(__file__),Path(B.__file__),B.PLAN,B.ROOT/'summary.json']
    pins.update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    _write(PLAN,dict(pins=pins,profiles=P.CONFIRM,seeds=P.CONFIRM_SEEDS[4:7],cap=420,
        roles=['stamped','naive'],delay=2,period=2,
        method='Fresh paired drops on the corrected paddle with wrist alone. '
        'A 30 Hz camera captures the ball and synchronized encoders. '
        'The packet arrives two control intervals later. Joint feedback '
        'remains at 60 Hz. Use the same TT1069 player with measurements '
        'logged at capture time or at arrival time. No bounce experience '
        'carried between drops. Store RGB digests and public inputs. '
        'No actuator changes beyond the two previously tested profiles.',
        gate='Look for >=5 of six seven-second survivals when using '
        'timestamps. Attribute an advantage only with two more survivals. '
        'Independent physical replay on all drops.'))


class Stamped(M.Oscillator):
    def update(self,x):
        self.t -= self.age
        try:
            super().update(x)
        finally:
            self.t += self.age


def episode(w,m,p,seed,role):
    w.reset(seed)
    m.reset()
    before = m.state()
    images = sha256()
    history = []
    last = None
    incoming = {}
    for i in range(p['cap']):
        q = w.arena.joints.copy()
        ref = w.arena.data.ctrl[w._axes].copy()
        if i%p['period']==0:
            frames = w.rgb()
            images.update(frames['wrist'].tobytes())
            pos = w._position(frames,q)
            if last is not None and pos is not None:
                incoming[i+p['delay']] = (i,np.r_[pos,(pos-last)*60/p['period']])
            last = pos
        t,x = incoming.pop(i,(i,None))
        m.age = i-t if role=='stamped' else 0
        history.append([t,None if x is None else x.tolist(),q.tolist(),ref.tolist()])
        if w.step(m.step(x,q,ref)):
            break
    return dict(before=before,after=m.state(),observed=m.hits,history=history,trial=w.record(),
                camera_digest=images.hexdigest(),censored=w.ticks==p['cap'] and not w.reason)


def run(profile):
    p = _read(PLAN)
    assert profile in p['profiles'] and all(_hash(Path(f))==h for f,h in p['pins'].items())
    with G.longer_neck():
        w = V.WristWorld(view='wrist',physics=asdict(P.PROFILES[profile]))
        guard = G.audit.audit_cad()
    try:
        for i,seed in enumerate(p['seeds']):
            for role in p['roles']:
                f = ROOT/f'{profile}-{role}-{i}.json.gz'
                if not f.exists():
                    m = Stamped(w.limits,W.CENTER,W.RISE)
                    z = episode(w,m,p,seed,role)
                    z.update(profile=profile,role=role,protocol=_hash(PLAN))
                    _write(f,z)
                z = _read(f)
                assert z['protocol']==_hash(PLAN) and z['trial']['seed']==seed
                t = z['trial']
                print(profile,role,i,t['score'],t['ticks'],t['reason'],flush=True)
                audit(f,guard)
    finally:
        w.close()


def audit(f,guard):
    from . import tt1091_simultaneous_contact as H
    from unittest.mock import patch
    receipt = ROOT/('audit-'+f.name)
    if not receipt.exists():
        with G.longer_neck(),patch.object(G.audit,'Audit',H.Simultaneous):
            proof = G.audit.replay(f,guard,rgb=False)
        assert proof['blade_gripper_m']>0
        _write(receipt,dict(proof,checker=_hash(Path(H.__file__))))
    assert _read(receipt)['digest']==_hash(f)


def report():
    p = _read(PLAN)
    rows = []
    for profile in p['profiles']:
        for i,seed in enumerate(p['seeds']):
            for role in p['roles']:
                f = ROOT/f'{profile}-{role}-{i}.json.gz'
                receipt = ROOT/('audit-'+f.name)
                proof = _read(receipt)
                z = _read(f)
                assert proof['digest']==_hash(f) and z['trial']['seed']==seed
                assert z['protocol']==_hash(PLAN)
                assert all(x is None or (j-t==p['delay'] and t%p['period']==0)
                           for j,(t,x,*_) in enumerate(z['history']))
                rows.append(dict(profile=profile,i=i,role=role,digest=_hash(f),audit=_hash(receipt),
                    score=proof['score'],survived=z['censored'],gap=proof['blade_gripper_m']))
    print([(r['profile'],r['role'],r['score'],r['survived']) for r in rows])
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=rows))


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])

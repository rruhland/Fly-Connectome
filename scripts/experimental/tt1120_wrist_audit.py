"""Replay TT1051 and TT1052 for paired evaluation of wrist-only flight estimates."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path

import numpy as np

from . import tt1052_wrist_live as L
from .tt4_transfer_trial import _read, _write, _hash
from .tt29_fast_camera import native_ball_pixels
from .tt29_vision import Sighting
from .tt18_view import CameraFit

C = L.course
ROOT = Path('artifacts/tt1120_wrist_audit')
PLAN = ROOT/'protocol.json'
RECORDS = ROOT/'records.json.gz'
SOURCE = L.ROOT/'wrist.json.gz'


def design():
    ROOT.mkdir(exist_ok=True)
    files = [Path(__file__), Path(L.__file__), C.PLAN, C.START, C.OPTIC, SOURCE, L.PLAN]
    files.extend(C.game(i) for i in range(16))
    pins = {str(f.resolve().relative_to(Path.cwd())): _hash(f) for f in files}
    assert not PLAN.exists()
    _write(PLAN, dict(pins=pins, calibration=[0,1], audit=list(range(2,10)), live=list(range(10,16)),
        method='Repeat original TT1051 first 120 commands and TT1052 complete wrist role '
        'commands. Native independent wrist render at 30 Hz. Compare TT1052 hashes, '
        'estimates and grade labels. Save causal orange component and pose calculated '
        'using measured encoders and only TT1051 calibration. Grades stored separately '
        'for offline TT1051 scoring only. Historical development, no new assignments.'))


def packet(cam, image):
    s = native_ball_pixels(image)
    if s is None:
        return None
    return dict(eye=cam.eye.tolist(), rotation=cam.rotation.tolist(), focal=cam.focal,
                center=s.center.tolist(), radius=s.radius, area=s.area, clipped=bool(s.clipped))


def unpack(s):
    if s is None:
        return None, None
    return (CameraFit(np.array(s['eye']), np.array(s['rotation']), s['focal'], 384, 288),
            Sighting(np.array(s['center']), s['radius'], s['clipped'], s['area']))


def run(core):
    p = _read(PLAN)
    assert all(_hash(Path(f)) == h for f,h in p['pins'].items())
    runs = []
    incoming = []
    live = {r['index']: r for r in _read(SOURCE)['records']}
    with C.world(core) as (a, _, _, _, nominal, _):
        for i in p['calibration'] + p['audit'] + p['live']:
            pt = C.point(i)
            actions = live[i]['actions'] if i in live else pt['actions'][:120]
            sensor = L.WristOnly(nominal, C.eye.Registration(_read(C.START)))
            rgb = sha256()
            packets, grade = [], []
            with C.S.C.NEAR.local.partner.enabled([]):
                a.launch(pt['shot'], card=pt['card'])
                a.partner.reset(seed=pt['card']['seed'])
                for t,u in enumerate(actions):
                    q = a.joints.copy()
                    image = a.render_wrist() if t%2==0 else None
                    if image is not None:
                        rgb.update(image.tobytes())
                        packets.append(packet(sensor.at(q),image))
                    x = sensor.step(t,image,q)
                    row = dict(t=t,q=q.tolist(),evaluation=np.r_[a.ball,a.velocity].tolist(),
                               estimates=dict(wrist=None if x is None else x.tolist()))
                    if i in live:
                        assert row==live[i]['trace'][t]
                    grade.append(row)
                    end, cap, _ = C.O.advance(a,u)
                    assert not cap
                    if end:
                        break
            if i in live:
                assert rgb.hexdigest()==live[i]['rgb'] and len(grade)==len(actions)
            if i in p['audit']:
                incoming.extend(grade)
            runs.append(dict(index=i,packets=packets,rgb=rgb.hexdigest(),grade=grade))
            print(i,len(packets),C.evaluate(grade),flush=True)
    _write(RECORDS,dict(protocol=_hash(PLAN),runs=runs))
    data = dict(protocol=_hash(PLAN), records=_hash(RECORDS), historical=C.evaluate(incoming),
                live=C.evaluate([row for r in live.values() for row in r['trace']]))
    _write(ROOT/'summary.json',data)
    print(data)


if __name__=='__main__':
    arg = ArgumentParser()
    arg.add_argument('stage', choices=('design','run'))
    arg.add_argument('--core', type=int, default=1)
    a = arg.parse_args()
    design() if a.stage=='design' else run(a.core)

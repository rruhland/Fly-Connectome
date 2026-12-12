"""Forty-second matched first releases under the TT1140 drive and air models."""
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch
import sys

from . import tt1145_unseen_dynamics as U, tt1135_face_controls as K
from . import tt1072_switch_controls as N
from .tt4_transfer_trial import _read,_write,_hash

J,B,H,D,W = U.J,U.B,U.H,U.D,U.W
ROOT = Path('artifacts/tt1146_long_wrist')
PLAN = ROOT/'protocol.json'


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    p = _read(U.PLAN)
    assert all(r['survived'] for r in _read(U.ROOT/'summary.json')['rows'])
    files = [Path(__file__),Path(U.__file__),Path(N.__file__),Path(K.__file__),
             U.PLAN,U.ROOT/'summary.json',K.PLAN,K.ROOT/'summary.json']
    p['pins'].update({str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files})
    p.update(views=['wrist'],seeds={k:v[2] for k,v in D.SEEDS.items()},cap=2400,
        arms=['carry','frozen','nominal'],
        method='One new wrist-only drop per previously tested TT1140 setting, '
        'fully matched through loss or forty seconds. Same calibrated '
        '134-degree optics learned on table tennis, same goal and pose '
        'feedback law. Start each with no prior bounce experience. '
        'Carry adapts online. Frozen fixes fitted parameters. Nominal '
        'learns from the same observations but starts with TT1072 nominal '
        'kinematics, no lag and 0.5 rebound. Keep lens registration and '
        'camera link survey even for nominal. Require command reconstruction '
        'from observations and native flight, force and clearance reissue.',
        gate='Report all six. Seek at least 100 consecutive verified flights '
        'per profile for carry. No learning advantage claim from one release '
        'per setting. A survival tie cannot be broken by bounce count.')
    _write(PLAN,p)


class Nominal(U.F.Face):
    def __init__(self,limits,center,rise):
        super().__init__(limits,center,rise,'empty')


def run(arm,slot):
    p = _read(PLAN)
    assert arm in p['arms'] and all(_hash(Path(f))==h for f,h in p['pins'].items())
    cls = dict(carry=U.F.Face,frozen=K.Fixed,nominal=Nominal)[arm]
    with (J.G.longer_neck(),patch.object(B.board,'drawing',H.B.drawing),
          B.env(int(slot)) as (venue,hardware),B.board.builder(B.SPEC)):
        assert hardware==_read(H.pilot.ROOT/'summary.json')['hardware']
        guard = J.audit.drops.audit_cad()
        for profile,seed in p['seeds'].items():
            f = ROOT/f'{arm}-{profile}.json.gz'
            w = D.make_world(profile,view='wrist')
            try:
                U.configure(w,venue)
                with (patch.object(N.M.T.A,'Arm',N.Nominal if arm=='nominal' else N.M.T.A.Arm),
                      patch.object(N.M,'lag',(lambda *args:0.) if arm=='nominal' else N.M.lag)):
                    if not f.exists():
                        m = cls(w.limits,W.CENTER,W.RISE)
                        z = J.L.C.C.B.play(w,m,seed,p['cap'])
                        _write(f,dict(z,protocol=_hash(PLAN),fit=_hash(J.FIT),arm=arm))
                    z = _read(f)
                    t = z['trial']
                    assert t['seed']==seed and t['view']=='wrist' and z['arm']==arm
                    assert t['physics']==asdict(D.PROFILES[profile]) and not z['before']['trials']
                    assert z['protocol']==_hash(PLAN) and z['fit']==_hash(J.FIT)
                    J.D.inspect(z,w.limits,cls)
                proof = ROOT/('audit-'+f.name)
                if not proof.exists():
                    a = D.check_drop(t,guard)
                    _write(proof,dict(a,source=_hash(f)))
                assert _read(proof)['source']==_hash(f)
                print(arm,profile,t['score'],t['ticks'],t['reason'],flush=True)
            finally:
                w.close()


def report():
    p = _read(PLAN)
    rows = []
    for arm in p['arms']:
        for profile,seed in p['seeds'].items():
            f = ROOT/f'{arm}-{profile}.json.gz'
            z = _read(f)
            t = z['trial']
            proof = ROOT/('audit-'+f.name)
            a = _read(proof)
            assert z['protocol']==_hash(PLAN) and t['seed']==seed
            assert a['source']==_hash(f) and len(a['verified'])==t['score']
            assert a['trace']==t['motor']['goals_and_force_sha256']
            rows.append(dict(profile=profile,arm=arm,source=_hash(f),audit=_hash(proof),
                score=t['score'],ticks=t['ticks'],gap=a['gap'],survived=z['censored'],
                updates=z['after']['trials']))
    _write(ROOT/'summary.json',dict(protocol=_hash(PLAN),rows=rows))


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])

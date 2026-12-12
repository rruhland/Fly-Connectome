"""Matched wrist-only adaptation after simultaneous gravity, contact and drive changes."""
from contextlib import contextmanager
from dataclasses import replace,asdict
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
from unittest.mock import patch
from . import tt1971_chain_audit as A
from .tt4_transfer_trial import _read,_write,_hash

T,B = A.T,A.B
ROOT = Path('artifacts/tt1972_wrist_stress')
PLAN = ROOT/'protocol.json'
ROLES = ['motor','frozen']
PROFILES = dict(
    M=replace(T.PROFILES['J'],mass=1.21,gravity=.85,stiffness=.80,damping=1.36,
              friction=.73,armature=1.18,gain=.82,bearing_deg=66.,mean_mps=.64),
    N=replace(T.PROFILES['K'],mass=.83,gravity=1.16,stiffness=1.28,damping=.86,
              friction=1.34,armature=.85,gain=1.09,bearing_deg=280.,mean_mps=.61),
    O=replace(T.PROFILES['L'],mass=1.17,gravity=1.0,stiffness=.84,damping=1.42,
              friction=1.37,armature=1.21,gain=.79,bearing_deg=95.,mean_mps=.68),
    Q=replace(T.PROFILES['J'],mass=.81,gravity=1.0,stiffness=1.31,damping=.83,
              friction=.67,armature=.86,gain=1.12,bearing_deg=250.,mean_mps=.76))
JOBS = list(zip(range(1972121201,1972121205),PROFILES,strict=True))
original = T.player


def design():
    ROOT.mkdir()
    p = _read(T.PLAN)
    for f in (T.PLAN,Path(__file__),Path(A.__file__)):
        p['pins'][str(f.resolve().relative_to(Path.cwd()))] = _hash(f)
    p.update(physics={k:asdict(v) for k,v in PROFILES.items()},jobs=JOBS,roles=ROLES,
        method='TT1970 motor unchanged, calibrated wrist with nominal chain, '
        'e=.8 and TT573 encoder delay. Four unseen dynamics, including two '
        'non-Earth gravity shifts as synthetic stress. Reset between releases. '
        'Against the identical policy with only optical tilt correction frozen. '
        'Record every apex, 270 commands max. Same home, physical paddle, limits.',
        gate='Require three of four at ten flights, including one changed '
        'gravity. For an adaptation gain require two more successes than frozen '
        'and equal initial action through first contact on every matched pair.')
    _write(PLAN,p)


def player(nominal,limits,lens,role):
    assert role in ROLES
    model = original(nominal,limits,lens,'motor')
    if role=='frozen':
        # Keep optical observations, pulse timing and instant centering,
        # but disable TT1840 correction by suppressing its accumulated value.
        step = model.bounce.step
        def frozen(*args):
            model.bounce.correction = 0.
            return step(*args)
        model.bounce.step = frozen
    return model


@contextmanager
def study():
    with patch.multiple(T,ROOT=ROOT,PLAN=PLAN,PROFILES=PROFILES,JOBS=JOBS,ROLES=ROLES,player=player):
        yield


def report():
    with study():
        s = A.report()
        for row in s['rows']:
            i = row['frozen']['first_difference']
            if i is not None:
                tape = _read(ROOT/f"{row['profile']}-motor.json.gz")
                first = next(e for e in tape['trial']['events'] if e['kind']=='bounce')
                assert i>=first['step']
    s['stress_checker'] = _hash(Path(__file__))
    return s


if __name__=='__main__':
    if sys.argv[1]=='design':
        design()
    elif sys.argv[1]=='run':
        with study():
            T.run(sys.argv[2])
    else:
        s = report()
        _write(ROOT/'summary.json',s)
        print(s['stats'])

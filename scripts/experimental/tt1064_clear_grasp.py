"""Hold the handle as before, seat the same blade 6 mm farther from the jaw."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt19_so101 as body, tt1063_bounce_replay as audit, tt1070_wrist_switch as pilot
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path('artifacts/tt1064_clear_grasp')
PLAN = ROOT/'protocol.json'
EXTRA = .006


@contextmanager
def longer_neck():
    """Use only around scene construction. MuJoCo derives combined rigid inertia."""
    if body._BLADE_DEPTH != .092:
        raise ValueError('Expected original TT19 paddle drawing')
    with patch.object(body, '_BLADE_DEPTH', .092 + EXTRA):
        yield


def dimensions(w):
    m = w.arena.model
    b = m.body(body.PADDLE_BODY)
    blade = m.geom(body.BLADE)
    handle = m.geom('learner_handle')
    return dict(mass=float(b.mass[0]), inertia=b.inertia.tolist(), com=b.ipos.tolist(),
                blade_xyz=blade.pos.tolist(), blade_size=blade.size.tolist(),
                handle_xyz=handle.pos.tolist(), handle_size=handle.size.tolist(),
                weld=m.eq_data[m.equality('tt19_grasp').id].tolist())


def design():
    ROOT.mkdir(exist_ok=True)
    assert not PLAN.exists()
    files = [Path(__file__), Path(audit.__file__), Path(body.__file__), Path(pilot.__file__),
             pilot.PLAN, audit.ROOT/'summary.json']
    files.extend(pilot.ROOT/f'loaded-{view}-0.json.gz' for view in pilot.VIEWS)
    p = _read(pilot.PLAN)
    pins = p['pins']
    pins.update({str(f.resolve().relative_to(Path.cwd())): _hash(f) for f in files})
    _write(PLAN, dict(pins=pins, extra_m=EXTRA, seed=p['seeds'][0], profile='loaded',
                      cap=p['cap'], views=pilot.VIEWS,
                      method='Repeat the first loaded TT1070 release with an unchanged '
                      'TT1069 controller and a longer paddle neck. No earlier bouncing '
                      'experience in either start. Same blade mass, radius and thickness, '
                      'same handle, grip and public objective. Mesh and analytic gap '
                      'audit throughout both new trials, exact command and camera '
                      'reissue. These are repeats on an existing release.'))


def run():
    p = _read(PLAN)
    assert all(_hash(Path(f)) == h for f, h in p['pins'].items())
    prior = pilot.W.BounceWorld(physics=pilot.P.PROFILES[p['profile']])
    original = dimensions(prior)
    prior.close()
    with longer_neck():
        guard = audit.audit_cad()
    evidence = []
    for view in p['views']:
        with longer_neck():
            w = pilot.V.WristWorld(view=view, physics=pilot.P.PROFILES[p['profile']])
        try:
            updated = dimensions(w)
            for k in ('mass', 'weld', 'handle_xyz', 'handle_size', 'blade_size'):
                assert original[k] == updated[k]
            np.testing.assert_allclose(np.subtract(updated['blade_xyz'], original['blade_xyz']),
                                       [0., 0., -EXTRA], atol=1e-12)
            assert updated['com'] != original['com'] and updated['inertia'] != original['inertia']
            shell = audit.shell_vertices(guard, w.arena)
            assert not any(r['inside'] for r in shell)
            m = pilot.M.Oscillator(w.limits, pilot.W.CENTER, pilot.W.RISE)
            z = pilot.B.play(w, m, p['seed'], p['cap'])
            z.update(profile=p['profile'], view=view, extra_m=EXTRA, protocol=_hash(PLAN))
            old = _read(pilot.ROOT/f"loaded-{view}-0.json.gz")
            assert z['before'] == old['before'] and z['trial']['physics'] == old['trial']['physics']
            path = ROOT/f'loaded-{view}.json.gz'
            _write(path, z)
            print(view, w.score, w.ticks, w.reason, flush=True)
        finally:
            w.close()
        with longer_neck():
            result = audit.replay(path, guard)
        print(result['nearest'], result['blade_gripper_m'], flush=True)
        assert result['blade_gripper_m'] > 0
        evidence.append(result)
    check = ROOT/'flights.json.gz'
    _write(check, evidence)
    _write(ROOT/'summary.json', dict(protocol=_hash(PLAN), evidence=_hash(check),
        original=original, changed=updated, ready_shells=shell,
        scores=[r['score'] for r in evidence], ends=[r['terminal'] for r in evidence],
        samples=sum(r['samples'] for r in evidence), nearest_m=min(r['nearest'][2] for r in evidence),
        blade_gripper_m=min(r['blade_gripper_m'] for r in evidence)))


if __name__ == '__main__':
    if not PLAN.exists():
        design()
    run()

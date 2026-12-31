"""CL1957. Matched physical intervention on stock cues, with two native judges."""
from pathlib import Path
import sys

import numpy as np

from . import high_window_paths as paths, high_window_native as native, high_window_audit as prior
from . import rally_airtime as control, rally_reuse_screen as source
from . import free_intercept, after_bounce

ROOT = Path('artifacts/cl1957_rally_airtime')
PLAN = ROOT/'PROTOCOL.md'
LOCK = '3ab499e4e2c6402a24d49f0b7db02d1c48323b545ef63f9ec3f0bb2a6e06e22d'
TRIALS = ROOT/'trials.json.gz'


def cases(panel, files):
    from . import stroke_states as states, swing_states as swing
    files.update(Path(m.__file__) for m in (states, states.capture, swing))
    items = []
    for slot in range(4):
        for case in (swing if panel == 1102 else states).cases(slot, files):
            i = int(case[0]['index'][0])
            if case[3] < 2 and (panel == 1102 or (909, 914)[i//24] == panel):
                items.append((i % 24, case))
    return sorted(items, key=lambda v: (v[0], v[1][3]))


def commands(arm, shift, bank, limits, ref, forecast, revision):
    f = np.asarray(forecast)
    base = prior.ordinary(bank, dict(f=f, revision=revision), ref, limits)
    f = after_bounce.early(f, revision) if revision['length'] <= 4 else f
    motor = control.drive(arm, shift, bank, f, ref)
    tapes = [motor.write(base, limits[0], aim) for aim in control.SHIFTS.values()]
    assert all(np.array_equal(t[:4], base[:4]) for t in tapes) and np.array_equal(base, tapes[0])
    return motor.clock, np.stack(tapes)


def grade(i, case, arm, shift, bank, env):
    s, p, tick, j, r, h = case
    f = r['choice']['f']
    ref = np.asarray(h['ref'][:5])
    clock, tapes = commands(arm, shift, bank, env.limits, ref, f, r['revision'])
    n = min(46, len(p['actions'])-tick, r.get('recovery', tick+46)-tick)
    np.testing.assert_array_equal(tapes[0, :n], np.array(p['actions'][tick:tick+n])[:, :5])
    rows = env.trials(s, tapes)
    old = p['placements']['delivered'][j]
    g = rows[0]['grades'][0]
    assert g['win'] == bool(old['near_landed']) and g['hit'] == bool(old['near_contact'])
    return dict(i=i, j=j, at=tick, uid=p['card']['id'], f=f, ref=ref.tolist(), revision=r['revision'],
                checked=n, clock=clock, branches=dict(zip(control.SHIFTS, rows, strict=True)))


def run():
    from scripts.experimental import tt1065_rotary_transfer as body
    assert source.digest(PLAN) == LOCK and not TRIALS.exists()
    files = {Path(m.__file__) for m in (paths, native, prior, source, control, control.memory,
                                         free_intercept, after_bounce)}
    files.update([PLAN, Path(__file__), *source.TRAIN])
    arm, shift, bank = body.Arm(), np.load(paths.SHIFT)['shift'], (*source.bank(), None)
    rows = []
    with paths.court(files) as data:
        env = native.Court(data, files)
        for i, case in cases(909, files):
            rows.append(grade(i, case, arm, shift, bank, env))
            if len(rows) % 8 == 0:
                print(len(rows), env.checked, paths.cpu(), flush=True)
        assert len(rows) == 48
        paths.save(TRIALS, files, rows=rows, limits=env.limits.tolist(), checked=env.checked)


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    run()

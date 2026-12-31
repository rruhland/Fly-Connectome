"""CL1951. Leave each game out of the early readout. Keep the practiced motor."""
from pathlib import Path
import sys
import numpy as np

from . import high_window_control as control, high_window_practice as practice
from .high_window_practice import policy, native, ROOT, read, court, save, cpu

OUT = ROOT / 'calibrate.json.gz'
MODES = ('early', 'on_read', 'first')


def run():
    assert not OUT.exists()
    files = {Path(__file__), Path(control.__file__)}
    ordinary, _, bank = practice.model(files)
    games = read(practice.PRACTICE)['games']
    rows = []
    with court(files) as data:
        env = native.Court(data, files)
        for m, p, s, origin, start in native.recovery(909, files):
            cue, credit = m['t'], m['credit']
            ref = np.array(p['obs'][credit][3][:5])
            f = np.array(m['f'])
            base = ordinary(m, ref, env.limits)
            i = m['i']
            if m['j'] == 1:
                forecasts = control.Forecasts(policy.train(games[:i]+games[i+1:]))
            observed = np.asarray(p['actions'][start:credit])[:, :5]
            branches = {}
            for mode in MODES:
                pre, actor, active = control.prepare(m, p, env.limits, forecasts, mode)
                if not pre.any():
                    continue
                prefix = np.vstack((observed, pre))
                state, reason, _ = env.advance(origin, s, prefix)
                trial = dict(reason=reason, prefix=prefix.tolist(), active=active, side=actor.sign,
                             estimate=None if actor.estimate is None else actor.estimate.tolist())
                branches[mode] = trial
                if reason:
                    continue
                np.testing.assert_allclose(actor.state, state['ref'][:5], atol=1.e-8, rtol=0.)
                if active:
                    tapes = np.array([policy.actions(f, actor.state, env.limits, bank, lag=lag)
                                      for lag in (1., 0.)])
                else:
                    tapes = np.array([policy.rejoin(base, actor.state-ref, f, env.limits)])
                trial['trials'] = env.trials(state, tapes)
            rows.append(dict(m=m, start=start, branches=branches))
            if any(k['active'] for k in branches.values()) or len(rows)%20 == 0:
                print(i, m['j'], m['uid'], int(m['won']),
                      *(k+' '+(b['reason'] or ''.join('W' if t['grades'][0]['win'] else '+' if
                       t['grades'][0]['hit'] else '-' for t in b['trials'])) for k,b in branches.items()),
                      round(cpu(), 2), flush=True)
        save(OUT, files, rows=rows, checked=env.checked)


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    run()

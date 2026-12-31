"""CL1951. Public estimates and contact practice, restricted to CL909."""
from pathlib import Path
import sys
import numpy as np
from . import high_window_player as policy, high_window_fit as teacher, high_window_native as native
from .high_window_paths import ROOT, read, save, cpu, court
from .rally_reuse_screen import PRACTICE

OUT = ROOT / 'practice.json.gz'


def model(files):
    from . import stroke_attribution as original
    files.update([Path(m.__file__) for m in (policy, teacher, native, original, original.memory,
                                            original.states.source.revise, original.prior)])
    files.update([teacher.BANK, PRACTICE, Path(__file__)])
    practice = read(PRACTICE)['games']
    predictor = policy.train(practice)
    archive, _, _ = original.prior.training(files)
    with np.load(teacher.BANK) as z:
        bank = z['keys'], z['codes']

    def ordinary(m, ref, limits):
        return original.replay(archive, np.array(m['f']), ref, limits, m['revision'])

    return ordinary, predictor, bank


def practice():
    assert not OUT.exists()
    files = set()
    ordinary, predictor, bank = model(files)
    rows = []
    with court(files) as data:
        env = native.Court(data, files)
        for m, p, s, origin, start in native.recovery(909, files):
            f = np.asarray(m['f'])
            t, credit = m['t'], m['credit']
            obs = p['obs']
            packets = [o[1] for o in obs[credit:t]]
            ref = np.array(obs[credit][3][:5])
            prep, hold, side, estimate = policy.prepare(packets, ref, env.limits, predictor)
            active = f[0]*side > .09 and f[1] > 1.18
            result = dict(m=m, side=float(side), active=bool(active), prepared=bool(prep.any()),
                          estimate=estimate.tolist() if estimate is not None else None)
            rows.append(result)
            if not active and f[1] < 1.2:
                continue
            prefix = np.vstack((np.asarray(p['actions'][start:credit])[:, :5], prep))
            state, reason, history = env.advance(origin, s, prefix)
            result.update(hold=hold.tolist(), reason=reason, prefix=prefix.tolist())
            if reason:
                continue
            np.testing.assert_allclose(state['ref'][:5], hold, atol=1.e-8, rtol=0.)
            base = ordinary(m, ref, env.limits)
            tapes = [policy.rejoin(base, hold-ref, f, env.limits)]
            if active:
                fresh = policy.renewed(o[1] for o in obs[t:t+35])
                for duration in (4., 2.):
                    for lag in (0., 1., -1.):
                        for update in (None, fresh):
                            tapes.append(policy.actions(f, hold, env.limits, bank, lag, duration, update))
                result.update(target=policy.code(bank, f).tolist(),
                              fresh=[fresh[0], fresh[1].tolist()] if fresh else None)
            result['trials'] = env.trials(state, np.array(tapes), (0.,))
            print(m['i'], m['j'], m['uid'], int(m['won']), round(f[0], 2), round(f[1], 2),
                  ''.join('W' if a['grades'][0]['win'] else '+' if a['grades'][0]['hit'] else '-'
                          for a in result['trials']), round(cpu(), 2), flush=True)
        save(OUT, files, rows=rows, checked=env.checked, limits=env.limits.tolist())


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    practice()

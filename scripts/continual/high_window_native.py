"""CL1951. Advance the arm and measure attainable positions on a fixed incoming cut."""
from pathlib import Path
import sys

import numpy as np

from . import high_window_paths as paths, high_window_geometry as optical
from .high_window_paths import TRAJECTORIES, ROOT, read, save, cpu
from .free_intercept import ramp

PILOT = ROOT / 'pilot.json.gz'


def recovery(panel, files):
    from . import recovery_states as early
    files.add(Path(early.__file__))
    sources = {}
    for slot in range(4):
        for s, p, start, j, r, _ in early.cases(slot, files):
            if (909, 914)[int(s['index'][0])//24] == panel:
                sources[p['card']['id'], j] = (s, start)
    for s, p, m in paths.cases(panel, files):
        origin, start = sources.pop((m['uid'], m['j']))
        assert start < m['credit']
        yield m, p, s, origin, start
    assert not sources


class Court:
    def __init__(self, data, files):
        from . import recovery_clock as clock, braking_credit as job, late_meeting_drive as replay
        self.a, self.hand, sim, self.guard, self.long, self.t, self.body, _ = data
        self.limits = self.hand.limits[:, :5]
        self.env = self.long, sim, self.a
        self.clock, self.replay, self.job = clock, replay, job
        self.checked = 0
        files.update(Path(m.__file__) for m in (clock, job, replay, replay.model, job.fork,
                     job.engine.native, job.engine.native.advance, job.engine.native.advance.a,
                     self.long.P.E, self.long.C.L.F, self.long.C, self.long.C.B, paths))

    def advance(self, early, state, commands):
        if not len(commands):
            return state, None, [state['q'][:5]]
        return self.clock.progress(self.a, self.hand, self.long, self.guard, early, state, commands)

    def eval(self, state, tapes, mm=0.):
        assert not state['received'] and not state['latch']
        cut = self.body.restore(state, self.a, self.hand, self.long)
        if mm:
            cut = self.t.A.shifted(self.a, cut, mm/1000.)
        h = self.replay.model.HORIZON
        assert np.max(abs(tapes)) <= .8
        batch = np.pad(tapes, ((0, 0), (0, h-tapes.shape[1]), (0, 0)))
        out, q, n = self.replay.proof(self.job, self.env, cut, batch)
        self.checked += len(tapes)
        return out, q, n

    def trials(self, state, tapes, heights=paths.DZ):
        rows = [dict(tape=u.tolist(), grades=[]) for u in tapes]
        for mm in heights:
            out, q, n = self.eval(state, tapes, mm)
            for i, row in enumerate(rows):
                grade = dict(win=bool(out['legal'][i]), hit=bool(out['approach'][i, 18]))
                if mm == 0.:
                    grade.update({k: self.replay.finite(out[k][i]) for k in ('exit', 'landing', 'approach')})
                    row['q'] = q[i, :n[i]].tolist()
                row['grades'].append(grade)
        return rows


def prelude(m, p, start, limits, sign, mode):
    """Privileged side for this diagnostic. No deployment decision uses it."""
    first, credit, t = m['first'], m['credit'], m['t']
    step = limits[0]
    u = np.array(p['actions'][start:t])[:, :5].copy()
    if mode != 'base':
        early = max(credit+15, start)
        lag = 0 if mode == 'wait' else first-early
        u[early+lag-start:, 1] = .36
        u[first-start:, 0] = sign*.51
        u[first-start:, 2] = .095
        u[first-start:, 3] = -.39
        u[first-start:, 4] = sign*.30
    return u


def decode(target, ref, limits, lag=1., span=4.):
    goal, v, t = target[:5], target[5:10], target[10]
    step, lo, hi = limits
    k = np.arange(47)
    start = ramp(k, 1.)
    switch = ramp(k-t+span+2., 4.)
    end = ramp(k-t-1., 4.)
    speed = (goal+(lag-span)*v-ref)/(t-span-.5)
    x = ref+(start-switch)[:, None]*speed+(switch-end)[:, None]*v
    return np.clip(np.diff(np.clip(x, lo, hi), axis=0)/step, -.8, .8)


def run():
    assert not PILOT.exists()
    records = {r['uid']: r['options'] for r in read(optical.OUT)['rows']}
    files = {optical.OUT, TRAJECTORIES, Path(__file__), Path(optical.__file__),
             Path(__file__).with_name('free_intercept.py')}
    rows = []
    with paths.court(files) as data:
        court = Court(data, files)
        for panel in (909, 914):
            for m, p, s, origin, start in recovery(panel, files):
                if m['won'] or m['f'][1] <= 1.20:
                    continue
                record = records[m['uid']]
                row = dict(m=m, start=start, branches={})
                for label, side in (('first', 1), ('wait', 1), ('rear', -1)):
                    mode = 'first' if label == 'rear' else label
                    prep = prelude(m, p, start, court.limits, np.sign(m['f'][0])*side, mode)
                    state, reason, history = court.advance(origin, s, prep)
                    trial = dict(prep=prep.tolist(), reason=reason, history=np.array(history).tolist())
                    row['branches'][label] = trial
                    if reason:
                        continue
                    targets = [record[k][int(side < 0)][:11] for k in (mode, 'free')]
                    tapes = np.array([decode(np.array(goal), state['ref'][:5], court.limits, lag, span)
                                      for goal in targets for (lag, span) in
                                      ((1., 4.), (0., 3.), (2., 5.), (1., 2.))])
                    trial.update(ref=state['ref'][:5].tolist(), targets=targets,
                                 trials=court.trials(state, tapes))
                print(panel, m['i'], m['uid'], *(b['reason'] or ''.join(
                      'W' if a['grades'][0]['win'] else '+' if a['grades'][0]['hit'] else '-'
                      for a in b['trials']) for b in row['branches'].values()), round(cpu(), 2), flush=True)
                rows.append(row)
        save(PILOT, files, rows=rows, checked=court.checked, limits=court.limits.tolist())


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    run()

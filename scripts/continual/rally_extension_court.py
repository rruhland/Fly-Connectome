"""CL1974. Matched starts with native encoder feedback, graded again as plain commands."""
from contextlib import contextmanager
from pathlib import Path
import json
import os
import sys
from unittest.mock import patch

import numpy as np

from . import rally_canopy_calibrate as calibration, rally_canopy_transfer as challenge
from .rally_rebuild_teacher import PRACTICE, CUTS, SHIFT, read, pins, cpu
from .rally_rebuild_pilot import store
from .rally_rebuild_score import source, branch, checked

ROOT = Path('artifacts/cl1974_rally_extension')
PLAN = ROOT/'PROTOCOL.md'
LOCK = 'c7b5d5b593e78323dea9e62f1fda9780779b45f0c2bd1ffa661844a6e7da3a90'
MODES = ('base', 'joint', 'wide')


def archive(panel):
    assert panel in (909, 914)
    return PRACTICE if panel == 909 else source.HISTORY[914]


def previous(panel):
    return calibration.OUT if panel == 909 else challenge.OUT


def cache(panel):
    return ROOT/('starts_%d.npz'%panel)


def index(panel):
    return ROOT/('starts_%d.json'%panel)


def finite(matrix):
    return np.where(np.isfinite(matrix), matrix, None).tolist()


class Arena:
    def __init__(self, native, hand, sim, guard, stocks):
        self.native, self.hand, self.guard = native, hand, guard
        self.clock, self.body, self.job, self.replay, self.t, self.long = stocks
        self.env = self.long, sim, self.native
        self.limits = hand.limits[:, :5]
        self.checks = 0

    def advance(self, origin, state, tape):
        return self.clock.progress(self.native, self.hand, self.long, self.guard, origin, state, tape)

    def run(self, state, actors, heights=(0., -1., 1.)):
        cut = self.body.restore(state, self.native, self.hand, self.long)
        rows = {name: dict(grades=[]) for name in actors}
        for mm in heights:
            if mm == 0.:
                with patch.object(self.job.fork, 'H', self.replay.model.HORIZON):
                    result, rates, angles, steps = self.job.fork.evaluate(*self.env, cut, list(actors.values()))
                assert np.max(np.abs(rates)) <= .8
                assert not rates[:, 46:].any()
            else:
                changed = self.t.A.shifted(self.native, cut, mm/1000.)
                result, _, _ = self.replay.proof(self.job, self.env, changed, rates)
            for i, record in enumerate(rows.values()):
                grade = dict(hit=bool(result['approach'][i, 18]), win=bool(result['legal'][i]))
                if mm == 0.:
                    grade.update({k: finite(result[k][i]) for k in ('exit', 'landing', 'approach')})
                    record.update(tape=rates[i, :46].tolist(), q=angles[i, :steps[i]].tolist())
                record['grades'].append(grade)
                self.checks += 1
        return rows


@contextmanager
def court(files):
    from scripts.experimental import tt2310_rapid_practice as t, tt1432_long_cut as long
    from scripts.experimental import tt29_partner_fast as native
    from . import recovery_clock as clock, body_start, braking_credit as job, late_meeting_drive as replay
    assert os.sched_getaffinity(0) == {2}
    assert pins([PLAN])[str(PLAN)] == LOCK
    stocks = clock, body_start, job, replay, t, long
    files.update([PLAN, Path(__file__), Path(native.__file__).with_suffix('.cpp'), long.C.L.F.CPP,
                  Path(store.__code__.co_filename), Path(checked.__code__.co_filename),
                  Path(read.__code__.co_filename), Path(source.__file__)])
    files.update(Path(m.__file__) for m in (*stocks, job.fork, job.engine, job.engine.access, t.A, long.C,
                                              long.C.B, long.C.L.F, long.P.cache, long.P.E, replay.model))
    a, hand, sim, stock, guard = job.engine.access.setup(t, 2, np.zeros(3))
    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]), t.L.P.T.course(a):
            yield Arena(a, hand, sim, guard, stocks)
    finally:
        a.close()
        stock.close()


def fixed(tape):
    return lambda k, q, ref: tape[k] if k < len(tape) else np.zeros(5)


def equivalent(row, baseline):
    assert len(row['grades']) == len(baseline['grades'])
    for g, b in zip(row['grades'], baseline['grades'], strict=True):
        for key in g:
            assert g[key] == b[key], key
    count = min(len(row['q']), 46)
    np.testing.assert_array_equal(row['q'], baseline['q'])
    np.testing.assert_array_equal(row['tape'][:count], baseline['tape'][-46:][:count])


def generate(panel):
    from . import high_window_native as native
    dest, log = cache(panel), index(panel)
    assert not dest.exists() and not log.exists()
    files = {archive(panel), previous(panel), Path(native.__file__), Path(native.paths.__file__),
             Path(calibration.__file__), Path(challenge.__file__)}
    data = read(previous(panel))
    checked(data)
    records = {(r['m']['i'], r['m']['j']): r for r in data['rows'] if 'joint' in r['details']}
    states = []
    with court(files) as env:
        for m, p, s, origin, start in native.recovery(panel, files):
            key = m['i'], m['j']
            if key not in records:
                continue
            r = records.pop(key)
            assert r['m'] == m and r['start'] == start
            for k, mode in enumerate(MODES):
                b = branch(r, mode)
                commands = np.asarray(b['tape'])
                state, reason, q = env.advance(origin, s, commands[:-46])
                assert not reason
                np.testing.assert_array_equal(q, b['history'])
                states.append(dict(index=[*key, k], **state))
                if mode == 'base':
                    copy = env.run(state, {'base': fixed(commands[-46:])})
                    equivalent(copy['base'], b)
            if len(states) % 30 == 0:
                print(panel, len(states), cpu(), flush=True)
        assert not records
        limits = env.limits.tolist()
    with dest.open('xb') as f:
        np.savez_compressed(f, **{name:np.stack([r[name] for r in states]) for name in states[0]})
    files.add(dest)
    log.write_text(json.dumps(dict(pins=pins(files), n=len(states), limits=limits, checks=env.checks,
                               cpu=cpu()), indent=2)+'\n')


def cases(panel, files):
    info = json.loads(index(panel).read_bytes())
    assert pins(info['pins']) == info['pins']
    files.update([index(panel), *map(Path, info['pins'])])
    data = read(previous(panel))
    games = read(archive(panel))['games']
    with np.load(cache(panel)) as z:
        states = {tuple(idx):dict(zip(z.files, values, strict=True))
                  for idx, values in zip(z['index'], zip(*map(z.get, z.files), strict=True), strict=True)}
    for r in data['rows']:
        if 'joint' not in r['details']:
            continue
        m = r['m']
        i, j = m['i'], m['j']
        p, = games[i]['points']
        assert p['card']['id'] == m['uid']
        yield r, p, {mode:states.pop((i, j, k)) for k, mode in enumerate(MODES)}
    assert not states


if __name__ == '__main__':
    sys.setrecursionlimit(6500)
    generate(int(sys.argv[1]))

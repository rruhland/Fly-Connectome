"""CL885. Refine a small window of physics around a recorded collision."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import velocity_space as teacher, motion_reuse as grid
from .motion_reuse import source, fork, audit

ROOT = Path('artifacts/cl885_contact_resolution')
FACTORS = (1, 2, 4, 8)


def inject(code):
    # feedback[0] is an input only until the normal buffer reset for each trial.
    # Each thread owns a private model and restores its timestep between trials.
    edits = [
        ('envelope_no_load > 0. ? mj_copyModel(nullptr, nominal) : nullptr;', 'mj_copyModel(nullptr, nominal);'),
        ('if (local) {', 'if (envelope_no_load > 0.) {'),
        ('mj_copyData(d, model, source);', '''
            local->opt.timestep = nominal->opt.timestep;
            mj_copyData(d, model, source);
            const int impact = int(std::lround(feedback[9*i] / nominal->opt.timestep));
            const int factor = 1 << (i % 4);'''),
        ('for (int tick = 0; tick < micro; ++tick) {', '''
            for (int index = 0; index < micro * factor;) {
                const int tick = index / factor;
                const int offset = t * micro + tick - impact;
                const bool refine = offset >= -5 && offset < 11;
                local->opt.timestep = nominal->opt.timestep / (refine ? factor : 1);
                const bool issue_command = index % factor == 0;
                index += refine ? 1 : factor;
                if (issue_command)'''),
        ('contact_time = d->time - start;', '''
                        contact_time = d->time - start;
                        if (traces) traces[i * frames * 17] = offset;'''),
        ('v_after = std::hypot(velocity[0], velocity[1]);', '''
                        v_after = std::hypot(velocity[0], velocity[1]);
                        if (traces) traces[i * frames * 17 + 1] = offset;''')]
    for marker, change in edits:
        if code.count(marker) != 1:
            raise ValueError(marker)
        code = code.replace(marker, change)
    return code


class Bank:
    def __init__(self, files, limits):
        from scripts.experimental import tt1432_long_cut as long
        files.update(Path(m.__file__) for m in (teacher, source, grid, audit))
        files.add(Path(__file__))
        self.rows = {}
        for slot in range(4):
            for r in audit.load(grid.ROOT/f'case-{slot}.json.gz', files)['rows']:
                self.rows[r['id']] = r
        self.z = {r['id']:r['best'] for r in audit.load(grid.LESSONS/'results.json', files)['rows']}
        self.limits = limits
        base = long.C.B.inject
        with patch.object(long, 'LENGTH', fork.H), patch.object(long.C.B, 'inject', lambda s:inject(base(s))):
            self.fn = long.compiled.__wrapped__(False)


def measure(env, cut, fn, pair, old, ids, nominal):
    long, sim, arena = env
    cut.restore(arena)
    u = np.repeat(pair, 4, axis=0)
    clock = np.repeat([(old['tick'][j] or nominal['tick'][j])/60 for j in ids], 4)
    traces = np.full((len(u), 120, 17), np.nan)
    native = sim.trajectories

    def record(*args, **kwargs):
        kwargs['feedback'][:, 0] = clock
        return native(*args, traces=traces, **kwargs)

    with patch.object(sim, 'trajectories', record), patch.multiple(long.C, N=fork.H, compiled=lambda:fn):
        out = long.P.E.measure(sim, cut.args, u)
    hit = out['approach'][:, 18] == 1
    readable = out['exit'][:, 1] == 1
    np.testing.assert_array_equal(hit, readable)
    window = traces[hit, 0, :2]
    assert np.all((window[:, 0] > -5) & (window[:, 1] < 10) & (window[:, 1] >= window[:, 0]))
    ticks = [float(a[0]*60) if h else None for h, a in zip(hit, out['approach'], strict=True)]
    v = [a[2:5].tolist() if h else None for h, a in zip(hit, out['exit'], strict=True)]
    for i, j in enumerate(ids):
        assert out['legal'][4*i] == old['legal'][j] and ticks[4*i] == old['tick'][j]
        assert v[4*i] == old['exit'][j]
        assert ticks[4*i] is None or traces[4*i, 0, 0] == -1
    return dict(legal=out['legal'].tolist(), tick=ticks, exit=v,
                window=[a.tolist() if h else None for h, a in zip(hit, traces[:, 0, :2], strict=True)])


def exercise(t, env, cut, key, tape, model, info, p):
    old = model.rows[info['id']]
    ids = [0, info['game']+1]
    pair = teacher.generate(cut.args[3], tape, 60*key[2],
                            np.stack((np.zeros(10), model.z[info['id']])), model.limits)
    records = {}
    for mode, value in source.LEVELS.items():
        with source.response(env[2], env[1], value):
            records[mode] = [measure(env, t.A.shifted(env[2], cut, dz) if dz else cut,
                                     model.fn, pair, old[mode][k], ids, old[mode][0]) for k, dz in enumerate(grid.HEIGHTS)]
    awards = np.array([r['legal'] for r in records['medium']]).T
    return dict(**info, **records, side=awards[:, 0].astype(int).tolist(), awards=awards.tolist())


def run(slot):
    with patch.multiple(teacher, ROOT=ROOT, Bank=Bank, exercise=exercise):
        teacher.run(slot)


if __name__ == '__main__':
    sys.setrecursionlimit(6000)
    run(int(sys.argv[1]))

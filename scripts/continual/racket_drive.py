"""CL880. Match the incoming ball and vary only paddle damping and joint drive."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import bridge_trials as job
from .bridge_trials import engine, fork

ROOT = Path('artifacts/cl880_racket_drive')
ROLES = ('unchanged', 'positive', 'negative')
LEVELS = dict(stock=25., medium=135.)


@contextmanager
def response(arena, sim, value):
    blades = [m.geom('learner_racket') for m in (arena.model, sim.model)]
    initial = [float(b.solref[1]) for b in blades]
    assert initial == [-25., -25.], initial
    try:
        for b in blades:
            b.solref[1] = -value
        yield
    finally:
        for b, v in zip(blades, initial, strict=True):
            b.solref[1] = v


def profile(clock, n):
    # Cubic position perturbation has unit slope at the desired command tick.
    length = clock-3.-4.
    assert length > 0
    t = np.arange(n+1)-4.
    s = t.clip(0., length)/length
    offset = length*s*s*(s-1.)
    after = (t-length).clip(0., 6.)
    return offset+after*(1.-after/6.)**2


class Drive:
    def __init__(self, files, limits):
        from scripts.experimental import tt1065_rotary_transfer as body
        self.arm, self.shift = body.Arm(), engine.load_shift()
        self.limits = limits
        files.update((Path(__file__), Path(body.__file__), Path(engine.forecast.__file__),
                      engine.forecast.optics.gap.DATA, body.MODEL))

    def commands(self, ref, key, tape):
        stride, lo, hi = self.limits
        track = job.bridge.references(tape, ref[:5], self.limits)
        clock = 60*key[2]
        aim = track[round(clock-3.)]
        ball, _ = engine.forecast.at_clock(key[:6], clock)
        _, drive = engine.controls(self.arm, self.shift, aim, ball)
        delta = profile(clock, len(tape))[:, None]*drive*(.4/.30)
        commands = [tape]
        for sign in (1, -1):
            current = ref[:5].copy()
            u = []
            for j, base in enumerate(tape):
                if j < 4:
                    step = base
                else:
                    # Preserve each original attempt beyond the limit, adding
                    # only the requested change in reference displacement.
                    step = np.clip(base+(track[j]+sign*delta[j+1]-current)/stride, -.8, .8)
                current = np.clip(current+step*stride, lo, hi)
                u.append(step)
            commands.append(np.array(u))
        return np.stack(commands)


def exercise(t, env, cut, key, tape, model, info, p):
    _, sim, arena = env
    commands = model.commands(cut.args[3], key, tape)
    record = {}
    for mode, damping in LEVELS.items():
        with response(arena, sim, damping):
            def actors(ids):
                return [lambda j, q, ref, i=i: commands[i, j] for i in ids]
            out, u, q, steps = fork.evaluate(*env, cut, actors(range(3)))
            for i, n in enumerate(steps):
                np.testing.assert_array_equal(commands[i, :n], u[i, :n])
            side = engine.half_table.outcome(out['legal'], out['landing'])
            hit = out['approach'][:, 18] == 1
            if mode == 'stock':
                engine.check(p, info['leg'], dict(side=int(side[0]), hit=bool(hit[0])))
            awards = np.zeros((3, 3), bool)
            awards[:, 0] = out['legal']
            ids = np.flatnonzero(awards[:, 0])
            if len(ids):
                for k, dz in enumerate((-.001, .001), 1):
                    other = t.A.shifted(arena, cut, dz)
                    result, *_ = fork.evaluate(*env, other, actors(ids))
                    awards[ids, k] = result['legal']
            record[mode] = dict(awards=awards.tolist(), side=side.tolist(), hit=hit.tolist(),
                                steps=steps, q=q.tolist(), exits=[e[2:5].tolist() if ok and e[1]==1
                                else None for e, ok in zip(out['exit'], hit, strict=True)])
    print(info['slot'], info['game'], info['leg'], [r['side'] for r in record.values()], flush=True)
    return dict(**info, side=record["stock"]["side"], awards=record["stock"]["awards"], commands=commands.tolist(), **record)


def run(slot):
    with (patch.multiple(job, ROOT=ROOT, exercise=exercise, ROLES=ROLES),
          patch.object(job.bridge, 'Bank', Drive), patch.object(job, 'print', lambda *a, **k: None, create=True)):
        job.run(slot)


if __name__ == '__main__':
    sys.setrecursionlimit(6000)
    run(int(sys.argv[1]))

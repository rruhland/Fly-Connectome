"""CL894. Reissue different wrist motions on matched table openings."""
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import velocity_space, paired_rosters, blade_rotation
from .velocity_space import job, fork, engine

ROOT = Path('artifacts/cl894_hidden_grip')
ANGLES = (0., .16, -.16, .20, -.20)


def commands(tape, ref, limits, clock):
    stride, lo, hi = limits[:, 4]
    ramp = velocity_space.basis(len(tape), clock)[1:, 0]
    out = np.repeat(tape[None], 3, axis=0)
    pos = np.full(2, ref[4])
    base = ref[4]
    for j, amount in enumerate(ramp):
        base = np.clip(base+stride*tape[j, 4], lo, hi)
        if j >= 4:
            target = np.clip(base+amount*np.array([.16, -.16]), lo, hi)
            out[1:, j, 4] = np.clip((target-pos)/stride, -.8, .8)
        pos = np.clip(pos+stride*out[1:, j, 4], lo, hi)
    return out


def trial(slot, angle):
    from scripts.experimental import tt19_so101 as robot
    setup = engine.access.setup
    settings = []

    def arena(*args):
        with patch.object(robot, '_BLADE_TWIST', robot._BLADE_TWIST+angle):
            a, m, sim, stock, guard = setup(*args)
        for model in (a.model, sim.model):
            settings.append(blade_rotation.check_model(model, angle))
        assert settings[0] == settings[1]
        return a, m, sim, stock, guard

    def openings(k, files, hand, long, train, _):
        files.update(Path(m.__file__) for m in (robot, blade_rotation, velocity_space, paired_rosters))
        files.add(Path(__file__))
        for i, practice in enumerate((True, False)):
            if (practice and abs(angle) == .20) or (not practice and abs(angle) == .16):
                continue
            for cut, key, tape, info, p in job.base.decisions(k, files, hand, long, train, practice):
                if info['leg'] == 0:
                    info.update(panel=0 if practice else 1+k//2, angle=angle, setting=settings[0])
                    yield cut, key, tape, info, p

    def exercise(t, env, cut, key, tape, bank, info, point):
        u = commands(tape, cut.args[3], bank.limits, key[2]*60)
        def evaluate(c, ids):
            actors = [lambda j, q, r, i=i: u[i, j] for i in ids]
            out, sent, _, steps = fork.evaluate(*env, c, actors)
            for i, j in enumerate(ids):
                np.testing.assert_array_equal(sent[i, :steps[i]], u[j, :steps[i]])
            return out
        result = evaluate(cut, range(3))
        side = engine.half_table.outcome(result['legal'], result['landing'])
        hit = result['approach'][:, 18] == 1
        if not angle:
            engine.check(point, 0, dict(side=int(side[0]), hit=bool(hit[0])))
        awards = np.zeros((3, 3), bool)
        awards[:, 0] = result['legal']
        ids = np.flatnonzero(awards[:, 0])
        if len(ids):
            for j, dz in enumerate((-.001, .001), 1):
                awards[ids, j] = evaluate(t.A.shifted(env[2], cut, dz), ids)['legal']
        return dict(**info, side=side.tolist(), awards=awards.tolist(), hit=hit.tolist())

    name = ROOT/f'case-{ANGLES.index(angle)}-{slot}.json.gz'
    write = job.worker._write
    with (patch.multiple(job, ROOT=ROOT, decisions=openings, exercise=exercise),
          patch.object(engine.access, 'setup', arena),
          patch.object(job.worker, '_write', lambda _, d: write(name, d)),
          patch.object(job.bridge, 'Bank', velocity_space.Bank)):
        job.run(slot)


if __name__ == '__main__':
    sys.setrecursionlimit(6000)
    from multiprocessing import get_context
    for a in ANGLES:
        worker = get_context("fork").Process(target=trial, args=(int(sys.argv[1]), a))
        worker.start()
        worker.join()
        if worker.exitcode:
            raise RuntimeError((a, worker.exitcode))

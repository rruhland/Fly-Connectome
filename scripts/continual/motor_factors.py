"""CL003 matched SO-101 body probes. Only capture() needs the simulator."""
from itertools import product
from hashlib import sha256
import json
import sys

import numpy as np

from . import response_screen as screen
from .joint_response import Response
from .transfer_confidence import local, table_probe

ROOT = screen.ROOT / "cl003_motor_factors"
PATH = ROOT / "readings.npz"
FACTORS = dict(rate=(.08, .65), table=(False, True), gain=(1., .70),
               delay_steps=(0, 4), paddle_mass=(1., 1.4))
CELLS = list(product(*FACTORS.values()))
SEEDS = tuple(range(3141200, 3141208))


def pattern(seed, rate):
    signs = np.random.default_rng(seed).choice([-1, 1], (15, 5))
    wave = np.array([1., 1., -1., -1.])
    u = np.zeros((62, 6))
    u[2:, :5] = rate * (signs[:, None] * wave[None, :, None]).reshape(-1, 5)
    return u


def capture():
    from scripts.experimental.tt1060_bounce_world import BounceWorld, Physics, READY, _Court
    from scripts.experimental.tt1064_clear_grasp import longer_neck
    from scripts.experimental.tt20_fixture import EDGE_READY

    class Probe(_Court):
        def _arm_home(self, side):
            return (self.home, ()) if side == 1 else super()._arm_home(side)

        def _opening(self):
            self.ball[:] = (0., 0., 2.2)
            self.velocity[:] = (0., 0., 5.)

    q = np.empty((len(CELLS), len(SEEDS), 63, 5))
    ref = np.empty_like(q)
    for ci, (rate, table, gain, delay, mass) in enumerate(CELLS):
        Probe.home = EDGE_READY if table else READY
        physics = Physics(gain=gain, delay_steps=delay, paddle_mass=mass)
        with longer_neck():
            world = BounceWorld(physics=physics, court_cls=Probe)
        try:
            arena = world.arena
            np.testing.assert_allclose(arena.model.body("learner_wrist_camera").pos, [.006, .054, -.035])
            np.testing.assert_allclose(arena.model.opt.timestep, 1 / 480, rtol=1e-10)
            stride = np.asarray(world.limits[0])[:5]
            for si, seed in enumerate(SEEDS):
                world.reset(seed)
                np.testing.assert_allclose(arena.joints, Probe.home, atol=1e-10)
                def observe(index):
                    q[ci, si, index] = arena.joints[:5]
                    ref[ci, si, index] = arena.data.ctrl[world._axes][:5]
                observe(0)
                actions = pattern(seed, rate)
                for t, command in enumerate(actions):
                    if world.step(command):
                        raise RuntimeError((ci, seed, t, world.reason))
                    observe(t + 1)
                assert arena.contacts == 0 and world.ticks == 62
                np.testing.assert_allclose(np.diff(ref[ci, si], axis=0), actions[:, :5] * stride, atol=1e-10)
        finally:
            world.close()
        print(ci, CELLS[ci], flush=True)
    np.savez_compressed(PATH, q=q, ref=ref, seeds=SEEDS, cells=CELLS, stride=stride)


def score(q, ref, prior, probe):
    learners = {"local": local(prior), "cold": local(Response()), "frozen": prior}
    result = {}
    for key, model in learners.items():
        errors = []
        for i in range(2, len(q)-1):
            inputs = q[i-1], q[i], ref[i+1]
            delta, _ = model.predict(*inputs)
            errors.append(float(np.mean(abs(q[i+1] - q[i] - delta)) * 1000))
            if key != "frozen":
                model.observe(*inputs, q[i+1])
        result[key] = dict(early=float(np.mean(errors[:5])), later=float(np.mean(errors[5:])),
                           revisit=probe(model))
    return result


def paired(grid):
    """Take within-seed differences before averaging over crossed factors."""
    def per_seed(values):
        return values.reshape(-1, len(SEEDS)).mean(axis=0)
    effects, interactions = {}, {}
    for j, name in enumerate(FACTORS):
        change = np.diff(grid, axis=j)
        effects[name] = per_seed(change)
        if j:
            interactions[name] = per_seed(np.diff(change, axis=0))
    return effects, interactions


def summary(values):
    return {key: dict(mean=float(v.mean()), per_seed=v.tolist()) for key, v in values.items()}


def analyze():
    prior = screen.source()[0]["carry"]
    probe = table_probe(screen.cases(), np.asarray)
    initial = probe(prior)
    cells, metrics = [], []
    with np.load(PATH) as tapes:
        np.testing.assert_array_equal(tapes["seeds"], SEEDS)
        np.testing.assert_array_equal(tapes["cells"], CELLS)
        q, ref = tapes["q"], tapes["ref"]
        assert q.shape == ref.shape == (32, 8, 63, 5)
        assert np.isfinite(q).all()
        for ci, cell in enumerate(CELLS):
            scores = []
            for si, seed in enumerate(SEEDS):
                increments = pattern(seed, cell[0])[:, :5] * tapes["stride"]
                np.testing.assert_allclose(np.diff(ref[ci, si], axis=0), increments, rtol=0, atol=1e-10)
                scores.append(score(q[ci, si], ref[ci, si], prior, probe))
            means = {name: screen.average([s[name] for s in scores]) for name in scores[0]}
            cells.append(dict(settings=dict(zip(FACTORS, cell)), means=means, trials=scores))
            metrics.append([x["local"]["revisit"] for x in scores])
    grid = np.array(metrics).reshape((2,) * len(FACTORS) + (len(SEEDS),))
    effects, interactions = paired(grid)
    key = max(effects, key=lambda k: abs(effects[k].mean()))
    values = effects[key]
    dominant = (abs(values.mean()) > initial * .10 and
                np.sum(values * values.mean() > 0) >= 7 and
                all(abs(np.delete(values, i).mean()) > abs(np.delete(v, i).mean())
                    for k, v in effects.items() if k != key for i in range(len(SEEDS))))
    nominal = (grid[1, :, 0, 0, 0] - grid[0, :, 0, 0, 0]).mean(axis=-1)
    return dict(digest=sha256(PATH.read_bytes()).hexdigest(), initial=initial,
                effects=summary(effects), rate_interactions=summary(interactions),
                dominant=key if dominant else None, nominal_rate_by_pose=nominal.tolist(), cells=cells)


if __name__ == "__main__":
    if sys.argv[1:] == ["capture"]:
        capture()
    elif sys.argv[1:] == ["analyze"]:
        report = analyze()
        (ROOT / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        for key in ("effects", "rate_interactions"):
            print(key, {k: v["mean"] for k, v in report[key].items()})
        print(report["dominant"], report["nominal_rate_by_pose"])
    else:
        raise SystemExit("Expected capture or analyze")

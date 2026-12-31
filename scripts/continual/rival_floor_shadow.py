"""CL2010. Read-only 480 Hz pose snapshots from a second fixed action replay."""
import ctypes as ct
from functools import lru_cache
from unittest.mock import patch

import numpy as np


def trace(src):
    # Append a write-only diagnostics buffer. Neither motions nor scoring read it.
    opening = "double* approaches) {"
    step = "mj_step(model, d);"
    assert src.count(opening) == 1 and src.count(step) == 1
    src = src.replace(opening, "double* approaches, double* states, size_t capacity) {")
    copy = """
        const size_t offset = ((static_cast<size_t>(i)*frames+t)*micro+tick)*model->nq;
        if (offset+model->nq <= capacity) std::copy(d->qpos, d->qpos+model->nq, states+offset);
    """
    return src.replace(step, step+copy)


@lru_cache(maxsize=1)
def compiled(length):
    from scripts.experimental import tt1432_long_cut as long
    earlier = long.C.B.inject
    def observe(src):
        src = earlier(src)
        src = src.split('extern "C" void trial_strokes_v4(')[0]
        return trace(src.replace("#pragma omp parallel num_threads(2)",
                                 "#pragma omp parallel num_threads(1)"))
    with patch.object(long, "LENGTH", length), patch.object(long.C.B, "inject", observe):
        fn = long.compiled.__wrapped__(False)
    fn.argtypes = [*fn.argtypes, ct.c_void_p, ct.c_size_t]
    return fn


def measure(court, state, results, n):
    """Independent commands, then full geometry queries on a separate MuJoCo data object."""
    import mujoco
    a = court.native
    frames = court.replay.model.HORIZON
    cut = court.body.restore(state, a, court.hand, court.long)
    tape = np.zeros((len(results), frames, 5))
    tape[:, :46] = np.asarray([r["tape"] for r in results.values()])
    poses = None
    fn = compiled(frames)
    def reader(*args):
        nonlocal poses
        count, horizon, micro = args[3:6]
        assert (count, micro) == (len(results), 8) and frames <= horizon <= 240
        poses = np.full((count, micro*horizon, a.model.nq), np.nan)
        fn(*args, poses.ctypes.data, poses.size)
    with patch.multiple(court.long.C, N=frames, compiled=lambda: reader):
        proof = court.long.P.E.measure(court.env[1], cut.args, tape)
    cad = court.guard
    shadow = mujoco.MjData(cad.model)
    for i, row in enumerate(results.values()):
        own = row["grades"][0]
        for k in ("approach", "landing", "exit"):
            np.testing.assert_array_equal(proof[k][i], np.array(own[k], float))
        assert bool(proof["legal"][i]) == own["win"]
        valid = np.isfinite(poses[i, :, 0])
        count = min(n*8, int(valid.sum()))
        assert np.all(valid[:count]) and not valid[valid.sum():].any()
        states = np.vstack((a.data.qpos.copy(), poses[i, :count]))
        # The control stream is checked before every block of eight physics updates.
        sampled = states[:min(len(row["q"])*8, count):8, a._arm_ids[1][0][:5]]
        np.testing.assert_array_equal(sampled, row["q"][:len(sampled)])
        low, worst, pair, violations = .025, None, None, 0
        for j, qpos in enumerate(states):
            shadow.qpos[:] = qpos
            for left, right, distance in cad.distances(shadow, horizon=.025):
                if distance < low:
                    low, worst, pair = float(distance), j, [left, right]
                violations += int(distance < 0.)
        row["clearance"] = dict(samples=len(states), minimum=low, worst=worst, pair=pair,
                                negative=violations, truncated=count < 8*n)

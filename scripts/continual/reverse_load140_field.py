"""Build two temporary, observationally equivalent alternatives to CL2079.
No state from the comparison is supplied to an actor.
"""
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import reverse_load140 as plan, wrist_clock79 as base, wrist_clock79_fit as fit
from . import ready_clock92_field as field

PITCH = Path(base.__file__).with_suffix(".hpp")
MOTOR = field.rig.CPP.with_suffix(".hpp")
SIGNS = {"base": 0., "more": .3, "less": -.3}


@lru_cache(maxsize=3)
def pitch(name):
    """The last 100 entries are actual latched targets, including repeated values."""
    if name not in SIGNS:
        raise ValueError("unregistered stress")
    bounds = tuple(max(1, v) for v in plan.desk()["bounds"])
    change = field.rig.earlier.once
    src = PITCH.read_text().replace("#pragma once", "")
    src = change(src, "    void begin(", """
    double viscous(int i) const {
        constexpr Pitch bound{%d., %d., %d.};
        double low = accepted[i];
        for (int age=1; age<=100; ++age)
            low = std::min(low, history[(cursor + span - age) %% span][i]);
        const double exposure = std::clamp((accepted[i] - low) / bound[i] - 1., 0., 1.);
        return 1. + (%s) * exposure;
    }

    void begin(""" % (*bounds, SIGNS[name]))
    # The current slot is overwritten before this expression. age=1..100
    # cannot refer to it because the original pitch ring has 144 slots.
    return change(src, "2 * p.damping * v[i]", "2 * p.damping * viscous(i) * v[i]")


@lru_cache(maxsize=3)
def simulator(name):
    if name == "base":
        return field.library()
    change = field.rig.earlier.once
    joint = MOTOR.read_text().replace("#pragma once", "")
    joint = change(joint, '#include "wrist_clock79.hpp"', pitch(name))
    src = change(field.source(), '#include "joint_clock87.hpp"', joint)
    with patch.object(field, "source", return_value=src):
        return field.library.__wrapped__()


@lru_cache(maxsize=3)
def replay_library(name):
    change = field.rig.earlier.once
    src = change(PITCH.with_suffix(".cpp").read_text(), '#include "wrist_clock79.hpp"', pitch(name))
    lib = field.rig.blade.compile_source(src)
    lib.w79_run.argtypes = base._native().w79_run.argtypes
    return lib


def replay(name, law, rows):
    if name == "base":
        return base.replay(law, rows)
    rows = np.require(rows, dtype=np.float64, requirements="CA")
    if rows.ndim != 2 or rows.shape[1] != 6 or not len(rows) or not np.isfinite(rows).all():
        raise ValueError("invalid trajectory")
    out = np.empty((len(rows), 3))
    if replay_library(name).w79_run(base._law(law), rows, len(rows), out):
        raise ValueError("invalid replay law")
    return out


def signed_speed(tape, trajectory):
    return np.diff(trajectory, axis=0, prepend=np.zeros((1, 3))) * base.SCALE / (
        np.diff(tape.ms)[:, None] * .001)


def observed():
    """Compare full-precision predicted responses and sampled real movement."""
    law = base.bodies()["coupled"]
    early, late = [], []
    for t in fit.recordings(range(41, 59)):
        out = replay("base", law, t.rows)
        for tag in ("more", "less"):
            other = replay(tag, law, t.rows)
            assert out.tobytes() == other.tobytes()
        measured, predicted = (signed_speed(t, values) for values in (t.q, out))
        (early if t.key < 51 else late).append(
            dict(id=t.key, n=len(t.q), measured_peak_dps=measured.max(0).tolist(),
                 base_peak_dps=predicted.max(0).tolist(),
                 mae_counts=np.abs(out-t.q).mean(0).tolist()))
    assert sum(x["n"] for x in early+late) == 395
    return dict(early=early, later=late)

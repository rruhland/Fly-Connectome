"""CL2010. Native drives from the cue, auditing every changed arm configuration."""
from pathlib import Path
import json
import sys

import numpy as np

from . import rival_floor as policy, rival_floor_shadow as shadow
from . import rival_center_pilot as audit
from .rival_center_pilot import native, history

ROOT = Path("artifacts/cl2010_rival_floor")
PLAN = ROOT/"PROTOCOL.md"
LOCK = "9fffe2de62c45b174886d4ebd5d8ecd8289d34699304655aaba894c88aadb295"
KNOWN = {(9, 0, 4), (10, 0, 1), (19, 0, 12), (23, 0, 3)}
PILOT = ROOT/"pilot.json.gz"
EARLIER = ROOT.parent/"cl1999_rival_clearance/earlier.json"


def setup(files):
    from scripts.experimental import tt1065_rotary_transfer as source, tt29_arm_clearance as guard
    assert native.pins([PLAN])[str(PLAN)] == LOCK
    files.update({PLAN, EARLIER, Path(__file__), source.MODEL, native.SHIFT,
                  *[Path(x.__file__) for x in (source, guard, policy, shadow, audit, history, history.witness)]})
    with np.load(native.SHIFT) as shift:
        return source.Arm(), shift["shift"]


def tape(p, t, m):
    r = m["r"]
    n = min(46, r.get("recovery", r["tick"]+46)-r["tick"], len(p["actions"])-t)
    assert n > 0
    rates = np.zeros((46, 5))
    rates[:n] = np.asarray(p["actions"][t:t+n])[:, :5]
    return rates, n


class Task:
    def __init__(self, model, limits, previous, role, rates, count, factory=policy.Cushion):
        self.correction = factory(model, limits, previous, role)
        self.rates = rates
        self.count = count

    def __call__(self, k, q, ref):
        if k >= self.count:
            return np.zeros(5)
        return self.correction.issue(q, ref, self.rates[k])


def grade(court, state, p, t, m, model, roles, factory=policy.Cushion):
    index = [m["i"], m["p"], m["j"]]
    stock, count = tape(p, t, m)
    controllers = {"stock": native.fixed(stock)}
    for role in roles:
        controllers[role] = Task(model, court.limits, p["obs"][t-1][2], role, stock, count, factory)
    data = court.run(state, controllers)
    shadow.measure(court, state, data, count)
    actual = data["stock"]
    observed = audit.legal(p, m)
    expected = actual["grades"][0]
    matched = observed == (expected["hit"], expected["win"])
    assert matched or actual["clearance"]["minimum"] < -.003, (index, expected, observed)
    n = min(count, len(actual["q"]))
    np.testing.assert_allclose(actual["q"][:n], [o[2][:5] for o in p["obs"][t:t+n]],
                               atol=1.e-7, rtol=0.)
    return dict(index=index, branch=m["trial"]["branch"], count=count, native=observed,
                matched=matched, results=data)


def describe(row):
    print(row["index"], row["branch"], row["native"], {k: (round(r["clearance"]["minimum"]*1000., 2),
          "".join("W" if g["win"] else "+" if g["hit"] else "-" for g in r["grades"]))
          for k, r in row["results"].items()}, round(native.cpu(), 1), flush=True)


def run():
    files = set()
    model = setup(files)
    records = []
    with native.court(files) as court:
        for (_, _, state), p, t, m, _ in history.cases(files):
            if (m["i"], m["p"], m["j"]) not in KNOWN:
                continue
            row = grade(court, state, p, t, m, model, policy.ROLES)
            describe(row)
            records.append(row)
    assert len(records) == 4
    native.store(PILOT, files, rows=records, checks=court.checks)


if __name__ == "__main__":
    sys.setrecursionlimit(7700)
    run()

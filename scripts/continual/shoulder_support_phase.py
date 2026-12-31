"""CL1948 follow-up. Exact initial rounding-phase support and available timing on matched pairs."""
import argparse
from dataclasses import replace
import gzip
import json
from time import process_time

import numpy as np

from . import shoulder_support as core, shoulder_support_score as score

OUTPUT = core.ROOT/"phase.json"


def interval(q, p):
    """A fixed phase in [-.5, .5) simultaneously explains all observations iff hi>lo."""
    x = np.r_[0., np.asarray(q)-np.asarray(p)]
    lo, hi = x.max()-.5, x.min()+.5
    return dict(lo=lo, hi=hi, width=max(0., hi-lo))


def signs(q, p):
    f = np.asarray(p)[1:3]
    points = np.sort(np.r_[-.5, .5, .5-(f % 1.)])
    width = 0.
    for a, b in zip(points[:-1], points[1:], strict=True):
        y, z = np.floor(f+.5+(a+b)*.5)
        if z-y == q[2]-q[1]:
            width += b-a
    return width


def support(r, y):
    q = np.array(r.q[1:5])
    return dict(sign=signs(q, y), three=interval(q[:3], y[:3]), four=interval(q, y[:4]))


def contrast(rows, pair, clock, axis, base):
    # Hold the entire pair out. Change the one non-matching issued axis on one
    # clock at a time, without moving the observed encoder or the clock.
    a, b = [next(t for t in rows if t.key == j) for j in pair]
    w = core.fit([t for t in rows if t.key not in pair], base, clock, "other")

    def forecast(times, alternative):
        u = times.u.copy()
        u[:3, axis] = alternative.u[:3, axis]
        return core.predict(replace(times, u=u), base, clock, "other", w)[2]

    j, = np.flatnonzero(a.u[:3, axis] != b.u[:3, axis])
    aa, ab, ba, bb = forecast(a, a), forecast(a, b), forecast(b, a), forecast(b, b)
    return dict(ids=pair, axis=axis, delta=a.u[j, axis]-b.u[j, axis],
                age_after_ack=[t.read[3]-t.ack[j] for t in (a, b)],
                observed=a.q[3]-b.q[3], predicted=aa-bb, on_first=aa-ab, on_second=ba-bb,
                basis_at_contrast=[core.basis(t, clock)[2, j].sum() for t in (a, b)])


def run():
    rows, _ = core.data()
    archive = json.loads(gzip.decompress(score.TRACES.read_bytes()))
    out = {}
    for clock in core.CLOCKS:
        by_model = {}
        for k, model in archive["comparisons"]["chronological"][clock].items():
            results = [support(t, row["p"]) for t, row in zip(rows[10:], model["records"], strict=True)]
            by_model[k] = dict(records=results, sign_support=np.mean([e["sign"] for e in results]),
                               three=sum(e["three"]["width"] > 0 for e in results),
                               four=sum(e["four"]["width"] > 0 for e in results),
                               common=max(0., min(e["three"]["hi"] for e in results)
                                          -max(e["three"]["lo"] for e in results)))
        out[clock] = dict(models=by_model, pairs=[contrast(rows, pair, clock, axis, archive["base"])
                                                for pair, axis in [((45, 47), 1), ((54, 58), 2)]])
    for h in (3, 4):
        ids = [r for r in rows if r.u[:h, 0].max() <= 0.]
        out[f"read{h}"] = dict(nonpositive=[r.key for r in ids],
                               above_zero=[r.key for r in ids if r.q[h] > 0],
                               at_least_two=[r.key for r in ids if r.q[h] >= 2])
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    record = parser.parse_args().record
    result = run()
    score.check(OUTPUT, score.encode(result, pretty=True), record)
    print(process_time())

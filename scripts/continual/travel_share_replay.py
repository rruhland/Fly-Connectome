"""CL1906. Reissue through CL1608 on fixed CL1902 optical histories."""
from hashlib import sha256
from pathlib import Path

import numpy as np

from . import travel_share as actor

ROOT = Path("artifacts/cl1906_travel_share")
PLAN = ROOT/"PROTOCOL.md"
LOCK = "15871f67c1aa52aa1497293ca67033137e970f1f2ce91c34002bb84e06ebf283"
RESULT = ROOT/"results.json.gz"
MODES = ("carry", "fixed")


def issue(play, e, mode):
    """Replay each prefix and expose just the current proposal to the rule.

    This lets the original observer consume each role's changed measurements.
    Discard every future output. Reissue all requests once more through the
    unmodified limits to verify agreement at every preceding decision.
    """
    p, = e["p"]
    x = np.repeat(e["x"][None], len(actor.ROLES), axis=0)
    start, stop = e["r"]["start"], e["stop"]
    assert start >= 2 and stop == start+len(x[0])
    origin = e["tape"][start-1, 1:4]
    np.testing.assert_array_equal(origin, e["origin"])
    initial = np.repeat(e["state"][None], len(x), axis=0)
    history = []
    for t in range(start, stop+1):
        state = initial.copy()
        u, q = play(p, e, x, state, learning=mode)
        if mode == "fixed":
            np.testing.assert_array_equal(state, initial)
        if history:
            np.testing.assert_array_equal(u[:, :t-1], prior[:, :t-1])
            np.testing.assert_array_equal(q[:, :t], earlier[:, :t])
        if t == stop:
            break
        pos = u[:, t-1, 1:4]
        proposed = u[:, t, 1:4]-pos
        desired = actor.requests(origin, pos, proposed)
        history.append(np.stack((proposed, desired)))
        # Cancel CL1608's spring and velocity terms only at this read, so the
        # bounded rate is reprojected using the actual preceding references.
        a = x[:, t-start, 2:].reshape(len(x), 3, 11)
        changed = desired != proposed
        a[changed] = 0.
        a[:, :, 0][changed] = desired[changed]
        a[:, :, 2][changed] = 2.4
        a[:, :, 3][changed] = -2.56
        prior, earlier = u, q
    return u, q, np.array(history, dtype=int)


def evaluate(src, play, sim, e, film, record, mode):
    p, = e["p"]
    u, q, log = issue(play, e, mode)
    src.pair.common.validate(e, u)
    hits = sim(p, u, e["setup"])
    grades = src.pair.common.grade(sim, e, u)
    start, stop = e["r"]["start"], e["stop"]
    if mode == "carry":
        np.testing.assert_array_equal(u[0], e["tape"])
        np.testing.assert_allclose(q[0], [t["measured"][1:4] for t in film["trace"][16:]], atol=1.e-8, rtol=0)
        np.testing.assert_allclose(hits[0, hits[0,:,3]>0, :5], record["base"]["hits"], atol=1.e-7, rtol=0)
        np.testing.assert_array_equal(grades[0,:,0], record["base"]["shifts"])
        assert grades[1,6,0] == record["base"]["high"] and grades[1,:,0].min() == record["base"]["strong"]
    results = {}
    for j, name in enumerate(actor.ROLES):
        tape = np.pad(u[j], ((0, max(0, stop+15-len(u[j]))), (0, 0)), mode="edge")
        measured = src.motion_alternative.measured(p, tape)
        np.testing.assert_allclose(measured[:len(q[j]),1:4], q[j], atol=1.e-8, rtol=0)
        tail = np.linalg.norm(np.diff(measured[stop:stop+16], axis=0), axis=1).sum()
        motion = src.earlier.mechanical.prior.verifier.quality.movement(u[j], q[j], start, stop, film)
        if not j and mode == "carry":
            assert abs(tail-record["base"]["complete"]) < 1.e-10 and motion == record["base"]["motion"]
        changed = np.flatnonzero((u[j] != u[0]).any(axis=1))
        results[name] = dict(motion=motion, complete=tail, grades=grades[:,:,j],
                             hits=hits[j, hits[j,:,3]>0, :5], pitch=u[j,:,1:4].astype(int),
                             changes=log[:,1,j]-log[:,0,j], first=changed[0] if len(changed) else None)
    return results


def main():
    assert sha256(PLAN.read_bytes()).hexdigest() == LOCK
    from . import repeat_damping_score as src, material_partition_cost as cost
    prior = src.pair.read(src.RESULT)
    reference = src.pair.read(cost.RESULT)
    files = [PLAN, Path(__file__), Path(actor.__file__), src.RESULT, cost.RESULT,
             src.pair.run.CPP, *src.inputs()]
    fit = src.source.bench.governor.screen.weights()
    rows, holds = [], []
    with src.pair.runtime() as (play, sim):
        for i in range(26):
            for index, law in enumerate(src.LAWS):
                path = src.exp.path(i, law)
                files.append(path)
                assert sha256(path.read_bytes()).hexdigest() == prior["pins"][str(path)]
                film, = src.pair.read(path)
                if i >= 24:
                    assert film["level"] is None and not any(t["started"] for t in film["trace"])
                    holds.append([law, film["seed"]])
                    continue
                record = prior["rows"][law][i]
                assert record["seed"] == film["seed"] == reference["rows"][i]["seed"]
                with src.exp.config(i, law):
                    e = src.source.bench.prepare(i, film, np.array(record["params"]), np.array(record["state"]),
                                                 src.study.law("online"), fit)
                e["setup"] = src.pair.fit.law.calibration(law, .62, 2., 0.)
                assert record["start"] == e["r"]["start"] and record["stop"] == e["stop"] < len(e["tape"])
                assert record["deadline"] == e["deadline"]
                trials = {mode:evaluate(src, play, sim, e, film, record, mode) for mode in MODES}
                baseline = np.asarray(reference["rows"][i]["scores"])[index,:,:,0]
                np.testing.assert_array_equal(trials["carry"]["base"]["grades"], baseline)
                rows.append(dict(seed=film["seed"], i=i, law=law, start=record["start"], stop=record["stop"],
                                 deadline=record["deadline"], **trials))
            if i%6 == 5:
                print(i+1, round(src.pair.cpu(), 2), flush=True)
    assert len(holds) == 4 and len(rows) == 48
    src.sessions.base.write(RESULT, dict(rows=rows, holds=holds, pins=src.films.src.pins(files), cpu=src.pair.cpu()))


if __name__ == "__main__":
    main()

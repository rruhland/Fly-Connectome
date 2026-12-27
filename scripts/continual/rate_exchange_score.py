"""CL1937. Verify CL1916 and CL1925 originals and grade exact one-write exchanges."""
from contextlib import nullcontext
from unittest.mock import patch
from pathlib import Path

import numpy as np
from . import rate_exchange as local, switch_evidence as later, motion_alternative as arm
from . import recognize_motion_score as audit
from .recognize_motion_score import pair, training, test, films, sessions

ROOT = Path("artifacts/cl1937_rate_exchange")
PLAN = ROOT/"PROTOCOL.md"
RESULT = ROOT/"results.json.gz"


def rows(files, path, role="mixed"):
    files.append(path)
    screen = training.source.bench.governor.screen.weights()
    for row in pair.read(path)["rows"]:
        i, law, ref = row["i"], row["panel"], row[role]
        f = test.path(i, role, law)
        files.append(f)
        film, = pair.read(f)
        with test.config(i, role, law):
            e = training.source.bench.prepare(i, film, np.array(ref["params"]), np.array(ref["state"]),
                                              test.study.law("online"), screen)
        e["setup"] = pair.fit.law.calibration(law, .62, 2., 0.)
        assert e["stop"] == ref["stop"] and film["seed"] == row["seed"]
        yield i, law, e, film, ref


def score(h, e):
    return pair.run.fit.prev.count(h, e["deadline"])


def movement(p, u, start, stop):
    """Active intervals and complete 500 ms of hold. Even extend truncated films."""
    padded = np.pad(u, ((0, 0), (0, max(0, stop+15-u.shape[1])), (0, 0)), mode="edge")
    measured = np.stack([arm.measured(p, tape) for tape in padded])
    result = []
    for a in (u*arm.STEP, measured):
        x = a[:, start-1:stop+1]
        result.extend((training.turns(x), *training.roughness(x)))
    result.append(np.linalg.norm(np.diff(measured[:, stop:stop+16], axis=1), axis=2).sum(1))
    return np.stack(result, axis=1)


def feedback(e, x, play, sim, u, times, body):
    """After the shared three forced writes, ordinary controller resumes."""
    if not len(u):
        return {}
    p, = e["p"]
    start, stop = e["r"]["start"], e["stop"]
    out = {}
    for name, readings in (("live", None), ("held", body)):
        masks = [u] if readings is None else [u, np.repeat(e["tape"][None], len(u), axis=0)]
        values = []
        for sample in masks:
            variant = local.intervene(x, sample, start, times, readings)
            v, q = play(p, e, variant, np.repeat(e["state"][None], len(u), 0), detail=True)
            pair.common.validate(e, v)
            diff = (v != sample).any(2)
            assert not (diff & (np.arange(len(e["tape"]))[None, :] < times[:, None]+3)).any()
            h = sim(p, v, e["setup"])
            values.append(dict(n=score(h, e), changed=diff.sum(1),
                               body=np.abs(q[:, start:stop, 3:6]-body[start:stop]).max((1, 2))))
        out[name] = values
    return out


def replay(item, play, sim):
    i, law, e, film, ref = item
    p, = e["p"]
    start, stop = ref["start"], ref["stop"]
    with patch.object(audit, "distill", test.distill):
        x, = audit.readout(e, "mixed")
    u, q = play(p, e, x[None], e["state"][None].copy(), detail=True)
    np.testing.assert_array_equal(u[0], e["tape"])
    np.testing.assert_array_equal(u[0, :, 1:4], ref["pitch"])
    np.testing.assert_allclose(q[0, :, :3], [t["measured"][1:4] for t in film["trace"][16:]],
                               rtol=0., atol=1.e-8)
    payload = dict(seed=film["seed"], law=law, i=i, start=start, stop=stop, sign=p[106])
    if start is None:
        cmd, times, shifts = u, np.array([-1]), np.zeros((1, 3), int)
    else:
        cmd, times, shifts = local.neighborhood(u[0], start, e["origin"], x)
    pair.common.validate(e, cmd)
    h = sim(p, cmd, e["setup"])
    np.testing.assert_allclose(h[0, h[0, :, 3] > 0, :5], np.asarray(ref["hits"]).reshape(-1, 5),
                               atol=1.e-7, rtol=0.)
    n = score(h, e)
    winners = np.flatnonzero(n > n[0])
    idx = np.r_[0, winners]
    low, high = pair.common.grade(sim, e, cmd[idx])
    np.testing.assert_array_equal(low[6], n[idx])
    for a, label in ((low, "shifts"), (high, "upper")):
        np.testing.assert_array_equal(a[:, 0], ref[label])
    if start is None:
        assert n[0] == 0
        return dict(payload, n=n, low=low.T, high=high.T)
    cues = [next((start+j for j, t in enumerate(e["frames"]) if t["effect"]["n"] >= k), stop)
            for k in (1, 2)]
    # First possible write strictly after the first powered collision.
    cut = int(np.floor(30*h[0, 1, 3]-p[107])+1) if n[0] else stop
    assert all(e["frames"][c-start]["i"] == c+1 for c in cues if c < stop)
    m = movement(p, cmd[idx], start, stop)
    for j, label in enumerate(("issued", "measured")):
        original = ref["own"][label]
        a = original["axes"]["arm"]
        np.testing.assert_allclose(m[0, j*3:j*3+3],
                                   [original["rapid"], a["speed"], a["jerk_per_speed"]], atol=1.e-7)
    robust, strict = local.protected(low.T, high.T, m)
    stress = {}
    for key, sign in (("zero", 0.), ("opposite", -p[106])):
        response = p.copy()
        response[106] = sign
        stress[key] = score(sim(response, cmd[idx], e["setup"]), e)
    branch = feedback(e, x, play, sim, cmd[winners], times[winners], q[0, :, 3:6])
    return dict(payload, cues=cues, cut=cut, n=n, times=times, shifts=shifts, winners=winners,
                low=low.T, high=high.T, robust=robust, strict=strict, stress=stress, motion=m,
                hits=h[idx, :6, :5], feedback=branch)


def holds(files):
    checks = []
    for i in (24, 25):
        f = test.path(i, "mixed", "constant")
        files.append(f)
        row, = pair.read(f)
        assert row["level"] is None and not any(t["started"] for t in row["trace"])
        checks.append(row["seed"])
    return checks


def main():
    from hashlib import sha256
    assert sha256(PLAN.read_bytes()).hexdigest() == "402b971da523ea47c4b2e4322fce424cfa1a2bbc83e20095aaa1973e9bc0b5b8"
    files = [PLAN, Path(__file__), test.MODEL, later.learn.MODEL, pair.run.CPP, *training.inputs(),
             *(Path(m.__file__) for m in (arm, local, later, test, audit, audit.prior, audit.distill,
                                          later.learn.actor, pair.run, pair.fit.law))]
    study, waiting = {}, {}
    with pair.runtime() as (play, sim):
        for panel, path, ctx in (("CL1916", test.RESULT, nullcontext()), ("CL1925", later.RESULT, later.active())):
            with ctx:
                group = study[panel] = []
                waiting[panel] = holds(files)
                for item in rows(files, path):
                    data = replay(item, play, sim)
                    group.append(data)
                    if len(group) % 8 == 0:
                        print(panel, len(group), sum(len(r["n"])-1 for r in group),
                              sum(len(r.get("winners", [])) for r in group), pair.cpu(), flush=True)
                assert len(group) == 48
    sessions.base.write(RESULT, dict(study=study, inactive=waiting, pins=films.src.pins(files), cpu=pair.cpu()))


if __name__ == "__main__":
    main()

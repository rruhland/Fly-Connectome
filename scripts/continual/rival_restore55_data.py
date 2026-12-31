"""CL2055. Paired movement acquisition at already witnessed starts."""
from pathlib import Path
from time import process_time
import sys

import numpy as np

from . import rival_restore55 as body
from . import rival_reversal_trial as archive
from .rival_clock38_history import ARCHIVE, checked, pins, save

ROOT = Path("artifacts/cl2055_rival_restore")
PLAN = ROOT/"PROTOCOL.md"
TRAIN = ROOT/"practice.npz"
META = ROOT/"practice.json"
FAMILIES = ("wait", "rejoin", "high")


def family(branch):
    return "high" if branch.startswith("high_") else branch


def timeline(f):
    return int(np.clip(round(60.*f[2]), 20, 43))


def frames(match, panel, files):
    files.update({Path(__file__), Path(body.__file__), Path(match.__file__),
                  Path(match.witness.__file__), Path(checked.__code__.co_filename),
                  Path(archive.__file__), PLAN})
    for (_, _, state), p, cue, meta, _ in archive.cases(match, ARCHIVE, panel, files):
        if not meta["j"]:
            continue
        trial = meta["trial"] or {}
        branch = trial.get("branch", "wait")
        group = family(branch)
        if group not in FAMILIES:
            continue
        r = meta["r"]
        f = r["choice"]["f"]
        n = match.check_start(p, meta, cue)
        length = min(46, r.get("recovery", r["tick"]+46)-r["tick"], len(p["actions"])-cue)
        assert 4 < n <= length
        u = np.zeros((46, 5))
        u[:length] = np.asarray(p["actions"][cue:cue+length])[:, :5]
        expected = p["placements"]["delivered"][meta["j"]]
        row = dict(index=[meta["i"], meta["p"], meta["j"]], family=group, branch=branch,
                   forecast=f, meeting=timeline(f), legal=expected["near_landed"],
                   hit=bool(expected["near_contact"]), count=n)
        yield row, state, u, p["obs"][cue:cue+length]


def choose(items, n):
    keep = set()
    for k in FAMILIES:
        idx = [i for i, r in enumerate(items) if r[0]["family"] == k]
        if len(idx) < n:
            raise ValueError((k, len(idx)))
        keep.update(idx[i] for i in np.linspace(0, len(idx)-1, n).round().astype(int))
    return [v for i, v in enumerate(items) if i in keep], [v for i, v in enumerate(items) if i not in keep]


def check(row, res, obs, tape):
    g = res["grades"][0]
    assert (g["hit"], g["win"]) == (row["hit"], row["legal"]), row["index"]
    n = min(row["count"], len(res["q"]))
    np.testing.assert_allclose(res["q"][:n], [x[2][:5] for x in obs[:n]], atol=1.e-7, rtol=0.)
    np.testing.assert_array_equal(res["tape"][:n], tape[:n])
    return n


def refs(initial, u, limits):
    step, lo, hi = limits
    r = [initial]
    for v in u:
        r.append(np.clip(r[-1]+step*v, lo, hi))
    return np.array(r)


def exercises(rng, u, t):
    """Independent smooth changes of already learned movements, with both signs."""
    noise = rng.uniform(-.23, .23, size=(5, 12, 5))
    noisy = np.repeat(noise, 4, axis=1)[:, :46]
    noisy[:, 0] = 0.
    noisy[:, t-5:] = 0.
    return np.clip(u+np.vstack([np.zeros((1, 46, 5)), noisy, -noisy]), -.8, .8)


def learn():
    from . import rival_symmetry_match as match
    sys.setrecursionlimit(7800)
    files = set()
    trials, remaining = choose(list(frames(match, "earlier", files)), 16)
    rng = np.random.default_rng(205501)
    records = []
    with match.native(files) as court:
        limits = court.limits.copy()
        for row, state, tape, obs in trials:
            options = exercises(rng, tape, row["meeting"])
            roles = {str(k): match.env.fixed(u) for k, u in enumerate(options)}
            values = court.run(state, roles, heights=(0.,))
            check(row, values["0"], obs, tape)
            n = min(row["meeting"]-2, *(len(x["q"]) for x in values.values()))
            q = np.array([v["q"][:n] for v in values.values()])
            records.append(dict(key=row["index"], family=row["family"], length=n,
                target=tape, issued=options, initial=state["ref"][:5],
                q=np.pad(q, ((0, 0), (0, 46-n), (0, 0))),
                paid=np.array([v["grades"][0]["win"] for v in values.values()])))
            if len(records)%6 == 0:
                print("acquired", len(records), round(process_time(), 1), flush=True)
        checks = court.checks
    with TRAIN.open("xb") as f:
        np.savez_compressed(f, limits=limits, **{k: np.stack([r[k] for r in records]) for k in records[0]})
    save(META, dict(remaining=[r[0]["index"] for r in remaining], cues=len(records), checks=checks,
                    pins=pins(files|{TRAIN}), cpu=process_time()))


def models(files):
    checked(META, files)
    paired, direct, prior = (body.Memory() for _ in range(3))
    with np.load(TRAIN) as d:
        step = d["limits"][0]
        for n, initial, options, q in zip(d["length"], d["initial"], d["issued"], d["q"], strict=True):
            rows = [body.observations(pos[:n], refs(initial, u[:n-1], d["limits"]), step)
                    for pos, u in zip(q, options, strict=True)]
            for physical in rows[1:]:
                paired.update(body.difference(rows[0], physical))
                direct.update(physical)
                prior.update(rows[0])
    return paired, direct, prior


if __name__ == "__main__":
    learn()

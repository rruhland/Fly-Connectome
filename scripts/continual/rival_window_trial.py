"""CL2015. Matched historical trials. Native state stays outside the controller."""
from pathlib import Path
import sys

import numpy as np

from . import rival_window as actor, rival_flight_practice as prior
from .rival_flight_practice import live, match, newer, proof, policy

ROOT = Path("artifacts/cl2015_rival_window")
PLAN = ROOT/"PROTOCOL.md"
PANELS = ("earlier", "next", "settle")


def cases(panel, files):
    folder = newer.ROOT if panel=="settle" else live.ROOT
    paths = [folder/f"{panel}-{i}.json.gz" for i in range(24)]
    files.update(paths)
    yield from proof.examples(paths, folder/f"{panel}.json", folder/f"cuts-{panel}.npz", files)


def issue(case, models, court, pressure, speed, carry, reset):
    (_, _, cut), p, t, m, _ = case
    b = m["trial"]
    if not b or not live.live.candidate(b.get("branch"), b.get("trigger")):
        return None
    _, library, direction = models
    f, ref = np.asarray(m["r"]["choice"]["f"]), np.array(b["ref"])
    z = live.live.origin(library.wide, f, ref, library.normal, b["original"], b["bridge"])
    weight = direction.weight(f) if pressure else 0.
    code = policy.motor.transform(f, z, direction.direction*weight)
    tape = policy.motor.motion.approach(code, ref, court.limits, lag=1.5)
    n = match.check_start(p, m, t)
    assert n>0
    np.testing.assert_allclose(tape[:n], np.asarray(p["actions"][t:t+n])[:, :5], atol=1.e-8, rtol=0.)
    np.testing.assert_allclose(ref, cut["ref"][:5], atol=1.e-8, rtol=0.)
    strength = actor.strengths(f, carry, reset)
    arms = {name:actor.command(tape, code, court.limits[0], speed, w, np.sign(f[0]),
                               brief=name=="brief") for name,w in strength.items()}
    record = dict(index=[m["i"], m["p"], m["j"]], n=n, f=f.tolist(), code=code.tolist(),
                  prior=carry.count, reset=reset.count, predicted=carry.predict(f), strength=strength)
    return record, arms


def trial(panel):
    if panel not in PANELS:
        raise ValueError(panel)
    files = {PLAN, Path(__file__), Path(actor.__file__), Path(actor.ramp.__code__.co_filename),
             Path(policy.motor.__file__), Path(policy.motor.motion.__file__)}
    models = prior.context(files)
    speed = actor.learned_speed(models[-1].effect, policy.motor.SCALE)
    rows = []
    carry = actor.Memory()
    game = None
    with match.native(files) as court:
        for case in cases(panel, files):
            (_, _, cut), p, t, m, _ = case
            if m["i"]!=game:
                game = m["i"]
                reset = actor.Memory()
            sample = issue(case, models, court, panel!="settle", speed, carry, reset)
            if sample is None:
                continue
            row, arms = sample
            # Only merge bitwise-identical controls, never approximate movements.
            used = {u.tobytes():match.env.fixed(u) for u in arms.values()}
            checked = court.run(cut, dict(enumerate(used.values())))
            unique = dict(zip(used, checked.values(), strict=True))
            grades = {k:unique[u.tobytes()] for k,u in arms.items()}
            before = grades["stock"]
            n = min(row["n"],len(before["q"]))
            np.testing.assert_allclose(before["q"][:n],[o[2][:5] for o in p["obs"][t:t+n]],
                                       atol=1.e-7,rtol=0.)
            event = p["placements"]["delivered"][m["j"]]
            native = event["near_landed"]
            if before["grades"][0]["win"]!=native:
                # A guard can also stop the tape just after contact, before
                # confirming a landing. Cross-check the existing local proof.
                assert native
                if panel == "next":
                    proof_path = prior.ROOT/"next.json.gz"
                    files.add(proof_path)
                    old = next(r for r in prior.job.read(proof_path)["rows"] if r["index"]==row["index"])
                    assert old["lost"] and before==old["results"]["stock"]
                else:
                    assert panel=="earlier" and row["index"]==[23,0,3]
                    assert len(before["q"])<=row["n"]
            # Learn once from the actual recorded motion only, after issuing
            # all variants. Never label an invisible departure with zero.
            z = None
            for lag, obs in enumerate(p["obs"][t:t+75]):
                z = actor.depth(obs[1])
                if z is not None:
                    break
            f = row["f"]
            carry.record(f, z)
            reset.record(f, z)
            rows.append(dict(**row, result=grades, native=native, depth=z,
                             observed=lag if z is not None else None))
            print(panel,row["index"],"".join(str(int(g["grades"][0]["win"])) for g in grades.values()),
                  round(row["strength"]["carry"],3),flush=True)
        match.store(ROOT/f"{panel}.json.gz", files, rows=rows, checks=court.checks,
                    speed=speed.tolist(), limits=court.limits.tolist())


if __name__ == "__main__":
    sys.setrecursionlimit(7500)
    trial(sys.argv[1])

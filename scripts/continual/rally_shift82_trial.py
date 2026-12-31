"""CL2082. Historical observations and nominal native forks. No complete games."""
from pathlib import Path
import gzip
import json
import sys

import numpy as np

from . import rally_shift82 as motor, rally_shift82_practice as teacher
from . import rival_retarget66 as optical, rally_rebuild_teacher as history

ROOT = Path("artifacts/cl2082_rally_shift")
PLAN = ROOT/"PROTOCOL.md"
PRACTICE = ROOT/"practice.npz"
FEASIBLE = ROOT/"opportunity.json.gz"
PANELS = {"earlier": ("cl2017_rival_guarded", "earlier"), "next": ("cl2017_rival_guarded", "next"),
          "reuse": ("cl2028_rival_fresh", "carry"), "later": ("cl2071_rival_renew", "carry")}
K = motor.K


def fileset():
    return {PLAN, Path(__file__), *(Path(m.__file__) for m in
             (history, motor, teacher, optical, optical.transit, optical.transit.cam))}


def streams(panel, files):
    from . import rival_random_witness as witness
    folder, label = PANELS[panel]
    folder = ROOT.parent/folder
    paths = [folder/f"{label}-{i}.json.gz" for i in range(24)]
    files.update([Path(witness.__file__), *paths])
    yield from witness.examples(paths, folder/f"{label}.json", folder/f"cuts-{label}.npz", files)


def acquire(files):
    """Only CL909 prior packet pairs. No game metadata or future exposure."""
    from . import rival_retarget66_read as previous
    files.update((history.PRACTICE, Path(previous.__file__)))
    return previous.acquire(history.read(history.PRACTICE)["games"])[0]


def measured(p, t, n):
    qs = np.array([o[2][:5] for o in p["obs"][t:t+n]])
    refs = np.array([o[3][:5] for o in p["obs"][t:t+n]])
    return qs, refs


def samples(panel, files):
    from . import rival_symmetry_match as match
    prior = acquire(files)
    files.add(Path(match.__file__))
    for (_, _, state), p, t, m, _ in streams(panel, files):
        branch = (m["trial"] or {}).get("branch")
        if branch not in ("wide", "rejoin"):
            continue
        n = match.check_start(p, m, t)
        assert n > K
        q, ref = measured(p, t, n)
        g = p["placements"]["delivered"][m["j"]]
        packets = [s[1] for s in p["obs"][t:t+n]]
        f = np.array(m["r"]["choice"]["f"])
        key = optical.glimpse(f, packets[:K+1])
        predicted = f if key is None else prior.predict(key)
        later = optical.transit.cam.measurement(packets)
        tape = np.zeros((46, 5))
        tape[:n] = np.array(p["actions"][t:t+n])[:, :5]
        info = dict(index=[m["i"], m["p"], m["j"]], panel=panel, branch=branch,
                    pending=(m["trial"] or {}).get("trigger"), f=f, predicted=predicted,
                    observed=None if later is None else later[1], available=key is not None,
                    q=q, ref=ref, old=tape, hit=bool(g["near_contact"]), won=g["near_landed"])
        yield info, state


def save(path, files, **kwargs):
    def encode(x):
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, np.generic):
            return x.item()
        raise TypeError(type(x))
    data = dict(**kwargs, cpu=history.cpu(), pins=history.pins(files))
    content = json.dumps(data, default=encode, allow_nan=False, sort_keys=True).encode()
    with path.open("xb") as output:
        output.write(gzip.compress(content, mtime=0) if path.suffix == ".gz" else content+b"\n")


def action(sample, code, limits, model):
    tail = motor.decode(code, sample["predicted"], sample["ref"][K], limits, model)
    return np.vstack((sample["old"][:K], tail))


def grades(court, state, sample, candidates, shadow=False):
    from . import rival_symmetry_match as match, rival_floor_shadow as geometry
    actors = {k:match.env.fixed(v) for k, v in dict(archive=sample["old"], **candidates).items()}
    values = court.run(state, actors, heights=(0.,))
    base = values["archive"]
    g = base["grades"][0]
    assert (g["win"], g["hit"]) == (sample["won"], sample["hit"]), sample["index"]
    n = min(len(sample["q"]), len(base["q"]))
    np.testing.assert_allclose(base["q"][:n], sample["q"][:n], rtol=0., atol=1.e-7)
    for res in values.values():
        np.testing.assert_array_equal(res["tape"][:K], sample["old"][:K])
        np.testing.assert_allclose(res["q"][:K+1], sample["q"][:K+1], rtol=0., atol=1.e-7)
    keep = values if shadow else {k:v for k,v in values.items() if v["grades"][0]["win"]}
    if keep:
        geometry.measure(court, state, keep, 46)
    return values


def ingredients(files):
    from scripts.experimental import tt1065_rotary_transfer as body
    files.update((Path(body.__file__), body.MODEL, history.SHIFT, history.CUTS))
    shift = np.load(history.SHIFT)["shift"]
    limits = np.array(history.read(history.CUTS)["limits"])
    return body.Arm(), shift, limits


def practice():
    files = fileset()
    arm, shift, limits = ingredients(files)
    samples_all = [s for panel in ("earlier", "next") for s, _ in samples(panel, files)]
    inverse = motor.Inverse.empty()
    for s in samples_all:
        inverse.update(s["q"], s["ref"])
    data = teacher.pool([r["q"] for r in samples_all], arm, shift)
    print("pool", len(data[0]), inverse.n, len(samples_all), history.cpu(), flush=True)
    f = np.array([s["predicted"] for s in samples_all])
    ref = np.array([s["ref"][K] for s in samples_all])
    codes, costs = teacher.train(arm, shift, limits, data, f, ref, 5)
    with PRACTICE.open("xb") as out:
        np.savez_compressed(out, codes=codes, costs=costs, f=f, ref=ref, limits=limits,
                            gram=inverse.gram, rhs=inverse.rhs, n=inverse.n)
    print("fit", np.quantile(costs.min(1), [.1,.5,.9,.95]), history.cpu(), flush=True)
    save(ROOT/"practice.json", files|{PRACTICE}, offers=len(f), pool=len(data[0]), updates=inverse.n)


def opportunities():
    from . import rival_symmetry_match as match, rival_floor_shadow as shadow
    files = fileset()|{PRACTICE, Path(shadow.__file__)}
    data = np.load(PRACTICE)
    inverse = motor.Inverse(data["gram"], data["rhs"], int(data["n"]))
    rows = []
    with match.native(files) as court:
        np.testing.assert_array_equal(court.limits, data["limits"])
        cases = (e for p in ("earlier", "next") for e in samples(p, files))
        for j, (s, state) in enumerate(cases):
            np.testing.assert_array_equal(s["predicted"], data["f"][j])
            if s["won"]:
                continue
            codes, costs = data["codes"][j], data["costs"][j]
            options = {f"{label}{i}":action(s, code, court.limits, model)
                       for label, model in (("adjust", inverse), ("raw", None))
                       for i, code in enumerate(codes)}
            values = grades(court, state, s, options)
            rows.append(dict(sample=s, training=j, chosen=int(costs.argmin()), values=values))
            print(j, s["index"], s["branch"], round(float(min(costs)), 2), "".join(
                  "!" if v.get("clearance", {}).get("negative") else "W" if v["grades"][0]["win"]
                  else "h" if v["grades"][0]["hit"] else "-" for v in values.values()),
                  round(history.cpu(), 2), flush=True)
        assert j+1 == len(data["f"])
        save(FEASIBLE, files, rows=rows, checks=court.checks)


if __name__ == "__main__":
    sys.setrecursionlimit(8000)
    {"practice":practice, "opportunities":opportunities}[sys.argv[1]]()

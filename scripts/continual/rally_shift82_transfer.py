"""CL2082. Distill practice and test historical native shots, never new matches."""
import sys
from pathlib import Path

import numpy as np

from . import rally_shift82_live as direct
from . import rally_shift82_trial as trial
from .rally_shift82_trial import K, ROOT, history, motor

PLAN = ROOT/"DISTILL.md"
BANK = ROOT/"bank.npz"
LOCK = ROOT/"acquisition.json"
TRANSFER = ROOT/"transfer.json.gz"
SOURCES = ("reference", "measured")


def materials():
    return trial.fileset()|{Path(__file__), Path(direct.__file__), PLAN, trial.PRACTICE,
                            trial.FEASIBLE, ROOT/"practice.json", ROOT/"REFERENCE.md"}


def verify(path):
    import json
    obj = json.loads(path.read_bytes()) if path.suffix == ".json" else history.read(path)
    assert history.pins(obj["pins"]) == obj["pins"]
    return obj


def learn():
    files = materials()
    verify(ROOT/"practice.json")
    dev = verify(trial.FEASIBLE)["rows"]
    assert len(dev) == 32 and sum(any(x["grades"][0]["win"] and not x["clearance"]["negative"]
                                    for x in r["values"].values()) for r in dev) >= 8
    arm, shift, limits = trial.ingredients(files)
    rows = [s for panel in ("earlier", "next") for s, _ in trial.samples(panel, files)]
    states = np.asarray([direct.address(s["predicted"], s["q"][K], s["q"][K-1]) for s in rows])
    data = trial.teacher.pool([r["q"] for r in rows], arm, shift)
    repeats = 22
    rng = np.random.default_rng(208200)
    jitter = rng.normal(size=(len(rows)*repeats, states.shape[1]))
    jitter *= [.045,.034,.025,.27,.30,.46,.085,.06,.08,.05,.075]
    jitter[::repeats] = 0.
    saved, cost = {}, {}
    for name in SOURCES:
        inputs = states.copy()
        if name == "reference":
            inputs[:, 6:] = [s["ref"][K] for s in rows]
        keys = np.repeat(inputs, repeats, axis=0)+jitter
        codes, costs = trial.teacher.train(arm, shift, limits, data, keys[:, :6], keys[:, 6:], 5)
        index = np.arange(len(keys)), costs.argmin(axis=1)
        saved.update({f"{name}_keys":keys, f"{name}_codes":codes[index], f"{name}_costs":costs[index]})
        cost[name] = np.quantile(costs[index], [.1,.5,.9,.99])
        print(name, cost[name], history.cpu(), flush=True)
    with BANK.open("xb") as f:
        np.savez_compressed(f, **saved)
    trial.save(LOCK, files|{BANK}, keys=len(jitter), arms_per_key=5, parents=len(states), cost=cost)


def exposures(panel, files):
    """Public updates end on recovery, observation boundary or 46 reads."""
    for _, p, t, m, _ in trial.streams(panel, files):
        if (m["trial"] or {}).get("branch") not in ("wide", "rejoin"):
            continue
        r = m["r"]
        n = min(46, r.get("recovery", r["tick"]+46)-r["tick"], len(p["obs"])-t)
        assert n > K
        yield [m["i"],m["p"],m["j"]], trial.measured(p, t, n)


def students(bank, inv):
    return {f"{name}_{role}":direct.Memory(bank[f"{name}_keys"], bank[f"{name}_codes"],
                                          bank[f"{name}_costs"], inv, role=="carry")
            for role in ("frozen", "carry") for name in SOURCES}


def actions(models, f, q, ref, limits):
    moves, count, codes = {}, {}, {}
    for k, model in models.items():
        count[k] = model.inverse.n
        pos, prev = (ref, ref) if k.startswith("reference_") else (q[-1], q[-2])
        rates, codes[k] = model.action(f, pos, prev, ref, limits)
        moves[k] = rates
    return moves, count, codes


def test():
    from . import rival_symmetry_match as match, rival_floor_shadow as shadow
    verify(LOCK)
    files = materials()|{LOCK, BANK, Path(shadow.__file__)}
    base = np.load(trial.PRACTICE)
    bank = np.load(BANK)
    inv = motor.Inverse(base["gram"], base["rhs"], int(base["n"]))
    arm, shift, limits = trial.ingredients(files)
    dev = [e for p in ("earlier", "next") for e in trial.samples(p, files)]
    pool = trial.teacher.pool([s["q"] for s, _ in dev], arm, shift)
    rows = []
    with match.native(files) as court:
        np.testing.assert_array_equal(base["limits"], court.limits)
        for panel in ("training", "reuse", "later"):
            models = students(bank, inv)
            if panel == "training":
                items = dev
                teacher, loss = base["codes"], base["costs"]
            else:
                items = list(trial.samples(panel, files))
                windows = iter(exposures(panel, files))
                f = np.array([s["predicted"] for s, _ in items])
                ref = np.array([s["ref"][K] for s, _ in items])
                teacher, loss = trial.teacher.train(arm, shift, limits, pool, f, ref, 5)
            for j, (s, state) in enumerate(items):
                code = teacher[j, loss[j].argmin()]
                moves = {"teacher":trial.action(s, code, limits, inv)}
                count, codes, writes = {}, {}, {}
                if panel != "training":
                    rates, count, codes = actions(models, s["predicted"], s["q"][K-1:K+1],
                                                   s["ref"][K], limits)
                    for key, u in rates.items():
                        moves[key] = np.vstack((s["old"][:K], u))
                results = trial.grades(court, state, s, moves, shadow=True)
                if panel != "training":
                    index, (q, ref) = next(windows)
                    assert index == s["index"]
                    np.testing.assert_array_equal(q[:K+1], s["q"][:K+1])
                    for k, model in models.items():
                        writes[k] = model.observe(q, ref)
                rows.append(dict(sample=s, code=code, costs=loss[j], codes=codes, before=count,
                                 added=writes, values=results, panel=panel))
                if (j+1)%20 == 0 or j+1 == len(items):
                    print(panel, j+1, [sum(r["values"][k]["grades"][0]["win"]
                           for r in rows if r["panel"] == panel) for k in results],
                          round(history.cpu(), 2), flush=True)
            if panel != "training":
                assert next(windows, None) is None
        trial.save(TRANSFER, files, rows=rows, checks=court.checks)


if __name__ == "__main__":
    sys.setrecursionlimit(8500)
    {"learn":learn, "test":test}[sys.argv[1]]()

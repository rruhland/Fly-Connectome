"""CL1496. Test an assisted common pitch correction across installations offline."""
from hashlib import sha256
import gzip
import json
from pathlib import Path

import numpy as np

from . import motion_alternative as original
from . import motion_alternative_public as public
from . import support_prefix as held

ROOT = Path("artifacts/cl1496_motion_transfer")
METHODS = ("baseline", "full", "pooled", "exchanged", "inverted")
CENTERS = np.arange(-3, 16)/3


def inputs(rows):
    """Only the first public optical revision and previous references."""
    r = rows[-1]
    c = r["cue"]
    shaft = r["obs"]["shaft"] or {}
    u, v = [np.array(t["issued"][1:4])/original.STEP for t in rows[-3:-1]]
    q = np.array(r["encoder"])/original.STEP
    features = np.array([1., (shaft.get("y") or 0.)/.04, (shaft.get("vy") or 0.)/.25,
                         (c["ratio"]-.75)/.15, (v-q).mean()/12, (v-u).mean()/8,
                         v.min()/34, v.max()/34])
    return c["h"], np.clip(-60*c["incoming"]/9.81, 3., 12.), features


def design(h, period, context, elapsed):
    phase = (np.asarray(elapsed)-h)/period
    b = np.exp(-.5*((phase[:, None]-CENTERS)/.28)**2)
    return (b[:, :, None]*context).reshape(len(phase), -1)


def fit(examples, mode):
    features, labels = [], []
    for j, (observation, delta) in enumerate(examples):
        h, period, context = observation
        if mode == "pooled":
            context = context[:1]
        elif mode == "exchanged":
            context = examples[(j+1)%len(examples)][0][2]
        features.append(design(h, period, context, np.arange(len(delta))))
        labels.append(delta)
    x, y = np.concatenate(features), np.concatenate(labels)
    return np.linalg.solve(x.T@x+8*np.eye(x.shape[1]), x.T@y)


def fit_other_rooms(groups, prefixes, labels, room):
    held_out = set(groups[room])
    examples, seeds = [], []
    for panel, records in prefixes.items():
        for key, rows in records.items():
            if key in held_out or "cue" not in rows[-1]:
                continue
            changes = np.array(labels[panel][key]["common"])
            assert (changes == changes[:, :1]).all()
            examples.append((inputs(rows), changes[:, 0]))
            seeds.append(key)
    assert set(seeds).isdisjoint(held_out)
    assert all(a != b for a, b in zip(seeds, seeds[1:]+seeds[:1]))
    return {mode:fit(examples, mode) for mode in METHODS[1:4]}, seeds


def predicted(obs, elapsed, models):
    h, period, context = obs
    x = design(h, period, context, elapsed)
    full = x@models["full"]
    pooled = design(h, period, context[:1], elapsed)@models["pooled"]
    return np.stack((np.zeros_like(full), full, pooled, x@models["exchanged"], -full))


def actions(rows, archived, start, stop, models):
    """Apply a causal correction to each archived proposal until expiry."""
    u = np.repeat(archived[None], len(METHODS), axis=0)
    if "cue" not in rows[-1]:
        return u, None
    cut = start+rows[-1]["tick"]
    assert start < cut < stop
    demand = np.rint(predicted(inputs(rows), np.arange(stop-cut), models)).astype(int)
    origin = archived[start-1, 1:4]
    low, high = np.maximum(-34, origin-34), np.minimum(34, origin+34)
    for j in range(cut, stop):
        prev = u[:, j-1, 1:4]
        step = prev-u[:, j-2, 1:4]
        lower = np.maximum(low, prev+np.maximum(-8, step-8))
        upper = np.minimum(high, prev+np.minimum(8, step+8))
        assert np.all(lower <= upper)
        u[:, j, 1:4] = np.clip(archived[j, 1:4]+demand[:, j-cut, None], lower, upper)
    u[:, stop:] = u[:, stop-1:stop]
    np.testing.assert_array_equal(u[0], archived)
    assert np.array_equal(u[:, :cut], np.broadcast_to(archived[:cut], u[:, :cut].shape))
    assert np.max(np.abs(u)) <= 34 and np.max(np.abs(u-archived[start-1])) <= 34
    assert np.max(abs(np.diff(u, axis=1))) <= 8
    assert np.max(abs(np.diff(u[:, cut-2:, 1:4], n=2, axis=1))) <= 8
    return u, cut


def trial(sim, r, trace, interruptions, models):
    start, stop = r["lock"], r["length"]
    view = public.prefix(trace, r["cut"]+start)
    assert interruptions["seed"] == r["seed"]
    baseline = np.array(r["commands"][0])
    np.testing.assert_array_equal(baseline*original.STEP, [t["issued"] for t in trace[r["cut"]:]])
    assert np.all(baseline[:start] == baseline[start-1])
    np.testing.assert_array_equal([view[-1]["issued"]], baseline[start+view[-1]["tick"]][None]*original.STEP)
    u, cut = actions(view, baseline, start, stop, models)
    p = np.array(r["params"])
    schedules = {"ordinary":dict(cut=stop-start, score=interruptions["original"]),
                 "native":interruptions["native"], **interruptions["table"]}
    results = {}
    for key, plan in schedules.items():
        last = start+plan["cut"]
        tape = u.copy()
        tape[:, last:] = u[:, last-1:last]
        h = sim(p, tape)
        assert np.all(h[:, 0][:, [0, 2, 3, 4]] == h[0, 0, [0, 2, 3, 4]])
        n = original.history.runs(h)
        assert n[0] == plan["score"]
        results[key] = n.tolist()
    changes = {}
    for i, method in enumerate(METHODS):
        edits = np.flatnonzero(np.any(u[i] != baseline, axis=1))
        changes[method] = dict(first=int(edits[0]) if len(edits) else None,
                pitch=(u[i, start:stop, 1:4]-baseline[start:stop, 1:4]).tolist(),
                motion=original.monitor(p, u[i], start, stop))
    return dict(seed=r["seed"], offer=r["offer"], room=r["group"], start=start, stop=stop,
                cut=cut, results=results, changes=changes)


def stats(rows):
    shifts = {}
    for i, key in enumerate(METHODS):
        stat = {}
        for name, subset in (("ordinary", ["ordinary"]), ("native", ["native"]),
                             ("desk", [k for k in rows[0]["results"] if k.isdigit()])):
            trials = np.array([[r["results"][k] for k in subset] for r in rows])
            n = trials[:, :, i]
            diff = n-trials[:, :, 0]
            delta = [int(diff[[r["room"] == j for r in rows]].sum()) for j in range(4)]
            stat[name] = dict(hits=int(n.sum()), count=n.size, gained=int(np.maximum(diff, 0).sum()),
                   displaced=int(np.maximum(-diff, 0).sum()), reached=[int((n >= j).sum()) for j in (1, 2, 3, 4, 8)],
                   lost_triples=int(((n < 3) & (trials[:, :, 0] >= 3)).sum()),
                   first=n[[r["offer"] == 0 for r in rows]].sum(1).tolist(),
                   delta=delta, omit_best=sum(delta)-max(delta))
        rr = [r["changes"][key] for r in rows]
        stat["changed"] = sum(r["first"] is not None for r in rr)
        stat["hold_deg"] = float(np.median([r["motion"]["hold_deg"] for r in rr]))
        for signal in ("issued", "measured"):
            scores = [r["motion"][signal] for r in rr]
            stat[signal] = {k:float(np.median([s[k] for s in scores])) for k in ("speed", "jerk_per_speed")}
            stat[signal]["reversals"] = sum(s["reversals"] for s in scores)
        shifts[key] = stat
    return shifts


def main():
    from . import sliding_impact as fork
    files = {Path(__file__), ROOT/"PROTOCOL.md", Path(original.__file__), Path(public.__file__),
             Path(original.motion.__file__), Path(original.history.__file__), Path(fork.__file__),
             fork.sim.CPP, fork.CONTACT, held.ROOT/"results.json", held.SOURCE/"results.json",
             original.ROOT/"results.json", original.ROOT/"public.json.gz", original.ROOT/"offsets.json.gz"}
    def read(name):
        path = original.ROOT/f"{name}.json.gz"
        return json.loads(gzip.decompress(path.read_bytes()))
    prefixes, labels = read("public"), read("offsets")
    groups = {j: set() for j in range(4)}
    for panel in held.PANELS:
        source = original.history.ROOT/f"{panel}.json"
        files.add(source)
        for r in json.loads(source.read_bytes())["rows"]:
            groups[r["group"]].add(str(r["seed"]))
    assert all(len(g) == 8 for g in groups.values()) and len(set.union(*groups.values())) == 32
    folds = {g:fit_other_rooms(groups, prefixes, labels, g) for g in groups}
    schedules = json.loads((held.ROOT/"results.json").read_bytes())["results"]
    experiments = {}
    with fork.runtime() as sim:
        for panel in held.PANELS:
            for mode in ("vision", "frozen"):
                name = panel+"_"+mode
                assignments, attempts = [], []
                for g in groups:
                    src = held.ROOT/f"{name}_{g}.json"
                    dest = held.SOURCE/panel/mode/"local"/f"part-{g}.json.gz"
                    files.update((src, dest))
                    part = json.loads(gzip.decompress(dest.read_bytes()))
                    assert len(part) == 9 and not any(t["started"] for t in part[-1]["trace"])
                    assert not any("cue" in t for t in public.prefix(part[-1]["trace"], 0))
                    attempts.extend(part[:-1])
                    assignments.extend(json.loads(src.read_bytes())["rows"])
                audit = fork.verify(sim, assignments)
                rows = []
                for r, obs, schedule in zip(assignments, attempts, schedules[name]["rows"], strict=True):
                    g = r["group"]
                    assert obs["seed"] == r["seed"] and str(r["seed"]) in groups[g]
                    models, seeds = folds[g]
                    assert str(r["seed"]) not in seeds
                    rows.append(trial(sim, r, obs["trace"], schedule, models))
                summary = stats(rows)
                experiments[name] = dict(audit=audit, rows=rows, stats=summary)
                print(name, [summary[k]["ordinary"]["hits"] for k in METHODS], flush=True)
            a, b = [experiments[panel+"_"+m]["rows"] for m in ("vision", "frozen")]
            for online, frozen in zip(a, b, strict=True):
                assert online["seed"] == frozen["seed"]
                if online["offer"] == 0:
                    assert online == frozen
    record = {g:dict(seeds=seeds, weights={k:w.tolist() for k, w in models.items()})
              for g, (models, seeds) in folds.items()}
    pins = {str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in sorted(files)}
    output = dict(methods=METHODS, folds=record, experiments=experiments, pins=pins, cpu=original.cpu_time())
    (ROOT/"results.json").write_text(json.dumps(output, allow_nan=False)+"\n")
    print(output["cpu"])


if __name__ == "__main__":
    main()

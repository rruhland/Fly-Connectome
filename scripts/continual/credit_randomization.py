"""CL1873. Exact credit and placement controls on already verified movements."""
from collections import Counter
import gzip
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import time

import numpy as np

from . import flight_value as policy

ROOT = Path("artifacts/cl1873_credit_randomization")
PLAY = Path("artifacts/cl1869_cycle_entry/results.json.gz")
OBS = Path("artifacts/cl1870_flight_value/results.json.gz")
ACTIONS = policy.ACTIONS
PANELS = ("varied", "change")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read():
    play, obs = (json.loads(gzip.decompress(p.read_bytes())) for p in (PLAY, OBS))
    for path in [PLAY, Path(policy.__file__).relative_to(Path.cwd())]:
        assert digest(path) == obs["pins"][str(path)]
    rows = play["rows"]
    assert len(rows) == 96 and len(set(r["seed"] for r in rows)) == 96
    roster = [(name, i) for name in ("original", *PANELS)
              for i in range(48 if name == "original" else 24)]
    assert roster == [(r["panel"], r["i"]) for r in rows]
    for r, o in zip(rows, obs["observations"], strict=True):
        assert all(r[k] == o[k] for k in ("seed", "panel"))
        assert (r["entry"] is None) == (o["context"] is None)
        if r["first"] is None:
            assert r["landing"] == r["join"]
        else:
            assert r["first"] >= r["entry"]
        r.update(o)
    return rows[:48], rows[48:]


def practice(original, flip=0, omit=None):
    data = []
    for r in original:
        group = r["i"] // 6
        if group == omit or r["context"] is None:
            continue
        for j, k in enumerate(ACTIONS):
            value = r["visible"][k]
            if value is not None:
                data.append((r["context"], ACTIONS[j ^ ((flip >> group) & 1)], value))
    return data


def replay(data, history, *, width=6, mask=0, frozen=False, trace=False, neutral=False):
    """Make decisions using only the current shared prefix and selected observations."""
    mem = policy.Memory(data, "frozen" if frozen else "online")
    mem.width = width
    actions, details, heard = [], [], []
    for i, event in enumerate(history):
        x = event["context"]
        mem.role = "frozen" if frozen else ("wrong" if (mask >> i) & 1 else "online")
        def observe(selected):
            n = event["visible"][selected]
            return 2 if neutral and n is not None else n

        action, values = mem.step(x, observe)
        actions.append(action)
        if trace and x is not None:
            effects = []
            for j, source in enumerate(heard):
                index = len(data) + j
                ablate = policy.Memory(mem.entries[:index] + mem.entries[index+1:len(data)+len(heard)])
                ablate.width = width
                effects.append(dict(**source, without=float(np.diff(ablate.predict(x))[0])))
            details.append(dict(index=i, margin=float(values[1]-values[0]), past=effects))
        if len(mem.entries) > len(data) + len(heard):
            heard.append(dict(index=i, action=action, count=mem.entries[-1][2]))
    return actions, details


def histories(rows):
    assert len(rows) % 4 == 0
    return [rows[i:i+4] for i in range(0, len(rows), 4)]


def run(data, rows, **kw):
    return [a for h in histories(rows) for a in replay(data, h, **kw)[0]]


def powers(rows, actions):
    return [r[a]["n"] for r, a in zip(rows, actions, strict=True)]


def distribution(groups, observed):
    """Integer convolution preserving duplicate assignments including null swaps."""
    joint = Counter({0: 1})
    for group in groups:
        next_counts = Counter()
        for val, count in Counter(group).items():
            for other, weight in joint.items():
                next_counts[val + other] += count * weight
        joint = next_counts
    n = sum(joint.values())
    return dict(observed=observed, assignments=n, histogram=dict(sorted(joint.items())),
                mean=sum(k*v for k, v in joint.items())/n,
                tail=sum(v for k, v in joint.items() if k >= observed)/n)


def random_credit(data, rows, width):
    groups = []
    for h in histories(rows):
        groups.append([powers(h, replay(data, h, mask=m, width=width)[0]) for m in range(8)])
    observed = [sum(g[0][s] for g in groups) for s in range(4)]
    return dict(total=distribution([[sum(x) for x in g] for g in groups], sum(observed)),
                slots=[distribution([[x[s] for x in g] for g in groups], observed[s])
                       for s in range(4)], by_history=groups)


def placement(rows, actions):
    groups, sizes = [], []
    for panel in dict.fromkeys(r["panel"] for r in rows):
        for s in range(4):
            group = [(r, a) for r, a in zip(rows, actions, strict=True)
                     if r["panel"] == panel and r["i"] % 4 == s]
            gains = [r["join"]["n"] - r["landing"]["n"] for r, _ in group
                     if r["entry"] is not None]
            count = sum(a == "join" for _, a in group)
            base = sum(r["landing"]["n"] for r, _ in group)
            groups.append([base + sum(x) for x in combinations(gains, count)])
            sizes.append(dict(panel=panel, slot=s, eligible=len(gains), selected=count))
    return dict(total=distribution(groups, sum(powers(rows, actions))), sizes=sizes)


def motion(chosen):
    """Same shared-duration weighting as CL1853, using the stored records only."""
    windows = [r["matched"] for r in chosen if r["matched"]]
    out = {"n": len(windows)}
    for k in ("measured", "issued"):
        arm = [(w["length"]-1, w[k]["axes"]["arm"]) for w in windows
               if w[k]["axes"]["arm"]["jerk_per_speed"] is not None]
        out[k] = dict(rapid=sum(w[k]["rapid"] for w in windows),
                      **{f: sum(n*a[f] for n, a in arm)/sum(n for n, _ in arm)
                         for f in ("speed", "jerk_per_speed")})
    return out


def stats(rows, actions, frozen):
    chosen = [r[a] for r, a in zip(rows, actions, strict=True)]
    scores = np.array(powers(rows, actions))
    contrasts = {}
    for key, other in (("landing", ["landing"]*len(rows)), ("frozen", frozen),
                       ("join", ["join" if r["entry"] is not None else "landing" for r in rows])):
        baseline = np.array(powers(rows, other))
        delta = scores - baseline
        groups = delta.reshape(-1, 4).sum(1)
        contrasts[key] = dict(gain=delta.clip(min=0).sum(), lost=-delta.clip(max=0).sum(),
                              openings_lost=((scores == 0) & (baseline > 0)).sum(),
                              by_history=groups, omit=delta.sum()-max(groups),
                              changes=[r["seed"] for r, a, b in zip(rows, actions, other, strict=True)
                                       if a != b and r["first"] is not None])
    tails = [c["motion"]["tail"] for r, c in zip(rows, chosen, strict=True)
             if all(r[k]["motion"] and r[k]["motion"]["tail_frames"] == 15 for k in ACTIONS)]
    return dict(tail=[len(tails), np.mean(tails) if tails else None],
                **{k: sum(r[k] for r in chosen) for k in ("n", "floor", "high", "strong", "rises")},
                joins=actions.count("join"), panels=scores.reshape(-1, 24).sum(1),
                stages=scores.reshape(-1, 4).sum(0), reach=(scores[:, None] >= np.arange(1, 9)).sum(0),
                median=np.median(scores), contrasts=contrasts, matched=motion(chosen),
                selected=[r["seed"] for r, a in zip(rows, actions, strict=True) if a == "join"])


def inspect(data, rows, width):
    out = []
    for h in histories(rows):
        acts, info = replay(data, h, width=width, trace=True)
        base, fixed = replay(data, h, width=width, trace=True, frozen=True)
        for detail, prior in zip(info, fixed, strict=True):
            i = detail["index"]
            r = h[i]
            x = np.asarray(r["context"])
            def similarity(contexts):
                if not contexts:
                    return None
                diff = (np.array(contexts) - x)[:, :width]
                return float(np.exp(-.5 * np.sum(diff*diff, axis=1)).max())
            for lesson in detail["past"]:
                lesson["seed"] = h[lesson["index"]]["seed"]
            out.append(dict(**detail, seed=r["seed"], first=r["first"],
                            powers={k:r[k]["n"] for k in ACTIONS}, visible=r["visible"],
                            online=acts[i], frozen=base[i],
                            fixed_margin=prior["margin"], delta=r[acts[i]]["n"]-r[base[i]]["n"],
                            practice=similarity([a[0] for a in data]),
                            recent=similarity([h[u["index"]]["context"] for u in detail["past"]]),
                            difference=r["join"]["n"]-r["landing"]["n"]))
    return out


def challenge(original, rows):
    out = {}
    for k in ("online", "frozen"):
        def total(data):
            return sum(powers(rows, run(data, rows, frozen=k == "frozen")))
        totals = [total(practice(original, flip=m)) for m in range(256)]
        out[k] = dict(swaps=distribution([totals], totals[0]),
                      omit=[total(practice(original, omit=i)) for i in range(8)])
    return out


def study(original, rows, *, development):
    data = practice(original)
    options = dict(landing=["landing"]*len(rows),
                   join=["join" if r["entry"] is not None else "landing" for r in rows],
                   ceiling=[max(ACTIONS, key=lambda a: r[a]["n"]) for r in rows],
                   pooled=run(data, rows, width=0))
    out = {}
    for k, width in (("ready", 6), ("full", 16)):
        options[k] = run(data, rows, width=width)
        options[k+"_frozen"] = run(data, rows, width=width, frozen=True)
        options[k+"_wrong"] = run(data, rows, width=width, mask=7)
        options[k+"_cold"] = run([], rows, width=width)
        options[k+"_neutral"] = run(data, rows, width=width, neutral=True)
        options[k+"_reversed"] = run(practice(original, flip=255), rows, width=width)
        out[k] = dict(credit=random_credit(data, rows, width), placement=placement(rows, options[k]),
                      decisions=inspect(data, rows, width))
    archived = ("online", "frozen", "cold", "wrong", "ready", "ceiling")
    for role in archived if development else ():
        key = {"online": "full", "ready": "ready", "ceiling": "ceiling"}.get(role, "full_"+role)
        assert options[key] == [r["choice"][role] for r in rows]
    out["stats"] = {k: stats(rows, a, options["full_frozen" if k.startswith("full") else "ready_frozen"])
                    for k, a in options.items()}
    if development:
        out["practice"] = challenge(original, rows)
    out["support"] = {}
    for panel in dict.fromkeys(r["panel"] for r in original+rows):
        group = [r for r in original+rows if r["panel"] == panel]
        d = np.array([r["join"]["n"] - r["landing"]["n"] for r in group])
        out["support"][panel] = dict(entries=sum(r["entry"] is not None for r in group),
                                     changed=sum(r["first"] is not None for r in group),
                                     positive=(d>0).sum(), negative=(d<0).sum(),
                                     gain=d.clip(min=0).sum(), lost=-d.clip(max=0).sum())
    return out


def replication(paths):
    # CL1872 measurements and paired optical features. No simulator re-execution.
    from . import entry_repeat as trial, flight_value_score as sensor

    result = trial.ROOT/"results.json.gz"
    source = json.loads(gzip.decompress(result.read_bytes()))
    paths.extend([result, ROOT/"VALIDATION.md", Path(trial.__file__), Path(sensor.__file__),
                  Path(sensor.optical.__file__), Path(sensor.optical.policy.__file__),
                  Path(sensor.optical.policy.sensor.__file__), Path(sensor.optical.policy.sensor.arc.__file__),
                  Path(sensor.optical.policy.peak.__file__), Path(sensor.MOTOR.__file__),
                  Path(sensor.PLAYER.fit.__file__)])
    rows = source["rows"]
    assert len(rows) == 24 and len(source["holds"]) == 4
    for i, r in enumerate(rows):
        assert r["i"] == i and r["seed"] == trial.FIRST+i
        r.update(panel="repeat", visible={})
        keys = []
        raw = []
        for a in ACTIONS:
            p = trial.path(i, a if r["entry"] is not None else "landing")
            assert digest(p) == source["pins"][str(p)]
            paths.append(p)
            film, = trial.pair.read(p)
            raw.append(film)
            assert film["seed"] == r["seed"]
            start, x = sensor.read_until(sensor.optical.key(film), iter(film["trace"][16:]))
            assert start == r["entry"]
            keys.append(x)
            measure = sensor.optical.lesson(film)["balance"]
            r["visible"][a] = measure.powers if measure.measured else None
        assert sensor.proof.first(*raw) == r["first"]
        assert r["first"] is None or r["first"] >= r["entry"]
        if r["entry"] is None:
            assert r["landing"] == r["join"]
        np.testing.assert_array_equal(*keys)
        r["context"] = keys[0]
    return rows


def main():
    paths = [PLAY, OBS, ROOT/"PROTOCOL.md", ROOT/"EXPLORATORY.md", Path(__file__),
             Path(policy.__file__), Path("tests/test_credit_randomization.py")]
    paths.append(ROOT/"NEUTRAL.md")
    original, rows = read()
    result = study(original, rows, development=True)
    validation = replication(paths)
    result["validation"] = study(original, validation, development=False)
    result["validation"]["observations"] = [
        {k: r[k] for k in ("seed", "context", "visible")} for r in validation]
    result["pins"] = {str(p.resolve().relative_to(Path.cwd())): digest(p) for p in paths}
    result["cpu"] = time.process_time()
    raw = json.dumps(result, default=lambda x: x.tolist(), allow_nan=False, indent=2)
    (ROOT/"results.json.gz").write_bytes(gzip.compress(raw.encode(), mtime=0))


if __name__ == "__main__":
    main()

"""CL1965. Descriptive analysis of the frozen offline results."""
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

import numpy as np

from . import release_optics_score as score

sim = score.sim
ROOT = score.ROOT


def _lead(row):
    if row["active"] and row["hits"]:
        return round(1000*(row["hits"][0][3]-row["start"]/30), 6)


def _timely(row):
    lead = _lead(row)
    return lead is not None and lead > 0.


def totals(rows):
    lead = [t for row in rows if (t := _lead(row)) is not None]
    lasts = {str(t): sum(v >= t for v in lead) for t in (67, 133, 200)}
    return dict(sim.audit.summary(rows), wait=sum(not row["active"] for row in rows),
                timely=sum(v > 0 for v in lead), late=sum(v <= 0 for v in lead),
                active_no_hit=sum(r["active"] and not r["hits"] for r in rows),
                lead_ms=median(lead) if lead else None, at_least_ms=lasts)


def _change(before, after):
    def pair(test):
        joined = [(test(a), test(b)) for a, b in zip(before, after, strict=True)]
        return [sum(not x and y for x, y in joined), sum(x and not y for x, y in joined)]
    return dict(timely=pair(_timely), armed=pair(lambda r: r["active"]),
                powers=[pair(lambda r: r["power"] >= i) for i in (1, 2, 3, 4, 8)])


def _group(rows):
    baseline = rows["strict"]
    return {name: dict(totals(series), gain_loss=_change(baseline, series))
            for name, series in rows.items()}


def _sets(groups):
    gates = next(iter(groups.values())).keys()
    for section in ("all", "base", "shift"):
        names = [k for k in groups if section == "all" or k.startswith(section+"_")]
        if names:
            yield section, {g: [r for k in names for r in groups[k][g]] for g in gates}
    yield from groups.items()


def _strict_failure(observer, f, result):
    """Which part of the longer acceleration test failed at a paired cue?"""
    assert result.paired and not result.strict.engage
    points = list(observer.tracker._track.points)
    if len(points) < 4:
        return "short_history"
    a, b, c, d = points[-4:]
    if not observer.tracker._moving(b):
        return "near_rest"
    if max(b.t-a.t, c.t-b.t, d.t-c.t) > .075:
        return "spacing"
    speeds = [(p.y-q.y)/(q.t-p.t) for p, q in ((a, b), (b, c), (c, d))]
    g1 = 2*(speeds[1]-speeds[0])/(c.t-a.t)
    g2 = 2*(speeds[2]-speeds[1])/(d.t-b.t)
    if not (1.8 < g1 < 20. and 4.5 < g2 < 18.):
        return "acceleration"
    rest = observer.tracker._rest
    down = (f.ball[1]-rest.y)*.02/rest.radius
    delta = f.wrist_stamp-d.t
    expected = down+(speeds[2]+.5*9.81*(d.t-c.t))*delta+.5*9.81*delta**2
    measured = (f.wrist[1]-rest.wrist[1])*.02/rest.wrist[2]
    if not (expected > .002 and max(.005, .20*expected) < measured < .009+1.95*expected):
        return "wrist_agreement"
    return "other"


def delay(groups):
    data = {}
    for key, group in groups.items():
        start, params = score._draws(key.split("_")[1])
        shift = key.startswith("shift")
        observations = []
        for i, (a, b) in enumerate(zip(group["strict"], group["paired"], strict=True)):
            if not b["active"] or b["start"] >= a["start"]:
                continue
            camera = sim.view(100*start+i, shift, "proxy")
            world = sim.c.Court(params[i])
            block = world.start
            obs = score.optics.Observer()
            for k in range(b["start"]+1):
                frames = camera.step(block)
                result = obs.read(float(block[-1, 0]), camera.blade, frames)
                assert score._history(result) == json.loads(json.dumps(a["history"][k]))
                block = world.step(np.zeros((1, 5)), dense=True)[0]
            failure = _strict_failure(obs, frames[-1], result)
            following = a["history"][b["start"]+1]
            observations.append(dict(index=i, cause=failure, missing=not a["active"],
                                     next_read=following["reason"], lead=_lead(b)))
        data[key] = observations
    result = {}
    for name in ("base", "shift"):
        cases = [r for k, v in data.items() if k.startswith(name) for r in v]
        lost = [r for r in cases if r["missing"]]
        result[name] = dict(n=len(cases), missed=len(lost),
                            early=dict(Counter(r["cause"] for r in cases)),
                            rescued=dict(Counter(r["cause"] for r in lost)),
                            after_miss=dict(Counter(r["next_read"] for r in lost)))
    return dict(summary=result, rows=data)


def _active(rows, params):
    """Replay unaltered issued counts and verify CL1956 motion costs."""
    u = np.asarray([r["command"] for r in rows], dtype=float)
    q = sim.c.Court(params).advance(u)[:, :, sim.c.Q]
    series = []
    for kind, values in (("issued", u), ("measured", q)):
        values = np.concatenate((np.zeros((len(rows), 1, 5)), values), axis=1)
        np.testing.assert_allclose(sim.audit.motion(values), [r[kind] for r in rows], atol=1.e-9)
        series.append(values)
    return [{name: v[i, r["start"]:r["start"]+16]
             for name, v in zip(("issued", "measured"), series, strict=True)}
            if r["active"] and r["end"]-r["start"] >= 15 else None for i, r in enumerate(rows)]


def _compare_motion(windows):
    result = {}
    for name in windows:
        if name == "strict":
            continue
        common = [i for i, (a, b) in enumerate(zip(windows["strict"], windows[name], strict=True))
                  if a is not None and b is not None]
        pair = dict(n=len(common))
        if common:
            for g in ("strict", name):
                stats = {}
                for kind in ("issued", "measured"):
                    q = np.stack([windows[g][i][kind] for i in common])
                    m = sim.audit.motion(q).mean(axis=0)
                    axes = [sim.audit.motion(q[:, :, [i]]).mean(axis=0).tolist() for i in range(5)]
                    np.testing.assert_allclose(sum(v[3] for v in axes), m[3], atol=1e-9)
                    stats[kind] = dict(all=m.tolist(), axes=axes)
                pair[g] = stats
        result[name] = pair
    return result


def responsive(data, *, motion=False):
    panel = {key: _group(g) for key, g in _sets(data)}
    if motion:
        windows = {}
        for key, group in data.items():
            _, params = score._draws(key.split("_")[1])
            windows[key] = {name: _active(rows, params[:len(rows)]) for name, rows in group.items()}
        for key, group in _sets(windows):
            panel[key]["active_500ms"] = _compare_motion(group)
    return panel


def _passive(rows):
    result = {}
    for label in ("negative", "drop", *score.render.NEGATIVES, "oblique"):
        subsets = score.render.NEGATIVES if label == "negative" else (label,)
        panel = {}
        for section in ("all", "base", "shift"):
            chosen = [r for r in rows if r["case"] in subsets and (
                section == "all" or (section == "shift") == r["shift"])]
            counts = {k: sum(r["first"][k] is not None for r in chosen) for k in score.GATES}
            clear = sum(any(h["opening"] and h["wrist"] for h in r["history"]) for r in chosen)
            panel[section] = dict(n=len(chosen), **counts, both_detached=clear)
            if label == "line":
                panel[section]["identical_before_cue"] = {
                    k: sum(r["first"][k] is not None and r["first"][k] < r["first_difference"]
                           for r in chosen) for k in score.GATES}
        result[label] = panel
    return result


def _early(data):
    groups = {k: [r for r in data["challenges"] if r["case"] == k]
              for k in score.old.POSITIVE+score.old.NEGATIVE}
    groups["examples"] = data["examples"]
    groups["drops"] = [r for r in data["archived"] if r["offer"] != 8]
    groups["holds"] = [r for r in data["archived"] if r["offer"] == 8]
    results = {}
    for key, group in groups.items():
        summary = dict(n=len(group))
        for gate in score.GATES:
            leads = [r["lead"][gate] for r in group if r["lead"][gate] is not None]
            summary[gate] = dict(n=sum(r["cues"][gate] is not None for r in group),
                                 grades=len(leads), median=median(leads) if leads else None)
        results[key] = summary
    return results


def _gate(hands, passive):
    result = {}
    negative = passive["negative"]["all"]
    for gate in ("opening", "cross"):
        ok = negative[gate] < min(negative["strict"], negative["paired"])
        for section in ("all", "shift"):
            candidate, reference = (hands[section][name] for name in (gate, "strict"))
            ok &= (candidate["timely"] > reference["timely"]
                   and candidate["runs"][1] > reference["runs"][1])
        result[gate] = bool(ok)
    return result


def report():
    inputs = [ROOT/"DIAGNOSTIC.md", Path(__file__)]
    expected = score.pins()
    out = {}
    for kind in ("earlier", "proxy", "mjpg", "hands", "passive"):
        path = ROOT/f"{kind}.json.gz"
        inputs.append(path)
        raw = json.loads(gzip.decompress(path.read_bytes()))
        assert raw["pins"] == expected
        data = raw["rows"]
        if kind == "earlier":
            out[kind] = _early(data)
        elif kind == "passive":
            out[kind] = _passive(data)
        else:
            out[kind] = responsive(data, motion=kind == "hands")
        if kind == "proxy":
            out["delay"] = delay(data)
    out["screen"] = _gate(out["hands"], out["passive"])
    out["pins"] = {str(p.resolve().relative_to(Path.cwd())): sha256(p.read_bytes()).hexdigest()
                   for p in inputs}
    return out


if __name__ == "__main__":
    import argparse
    from time import process_time
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    start = process_time()
    result = report()
    path = ROOT/"summary.json"
    text = json.dumps(result, allow_nan=False, indent=2)+"\n"
    if args.record:
        with path.open("x") as file:
            file.write(text)
    assert path.read_text() == text
    print(result["screen"], round(process_time()-start, 3))

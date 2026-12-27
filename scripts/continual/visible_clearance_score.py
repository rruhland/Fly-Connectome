"""CL1853. Reconstruct both potential actions, then allow one lesson per release."""
import json
from pathlib import Path

import numpy as np

from . import visible_clearance_play as study, cycle_feedback_score as quality
from .visible_clearance_play import ROOT, base, pair, films, governor, old, screen, verify
from .visible_clearance_screen import reader


def inputs():
    return [*study.inputs(), ROOT/"generation.json.gz", Path(__file__),
            *(Path(m.__file__) for m in (base, old, base.checkup, base.check, quality,
                                         quality.motion_quality, verify.historical))]


def prefix(a, b):
    assert all(a[k] == b[k] for k in ("seed", "warm", "idle", "prefix", "local_body", "release_z", "level"))
    changed = next((j for j, (x, y) in enumerate(zip(a["trace"], b["trace"], strict=True))
                    if x["issued"] != y["issued"]), None)
    cut = len(a["trace"]) if changed is None else changed+1
    assert all(x["obs"] == y["obs"] and x["encoder"] == y["encoder"]
               for x, y in zip(a["trace"][:cut], b["trace"][:cut], strict=True))
    if changed is None:
        assert a["detections"] == b["detections"]
        return None
    return changed-16


def motion(row, stop=None):
    trace = row["trace"][16:]
    u = np.array([t["issued"] for t in trace])/screen.action.STEP
    q = np.array([t["measured"][1:4] for t in trace])
    start = next((j for j, t in enumerate(trace) if t["started"]), None)
    if stop is None:
        stop = next((j for j, t in enumerate(trace) if t["stopped"]), len(trace))
    return quality.movement(u, q, start, stop, row)


def record(row, grades, stop):
    n, high = grades["phases"], grades["high_phases"]
    deadline = next((t["obs"]["now"] for t in row["trace"] if t["stopped"]), float("inf"))
    rises = 0
    for c in row["contacts"][1:]:
        if c["time"] >= deadline or c["rise"] < .045:
            break
        rises += 1
    return dict(n=n[6], high=high[6], floor=min(n), strong=min(high), rises=rises,
                phases=n, high_phases=high, optical=screen.available(row)[1],
                motion=motion(row), matched=motion(row, stop), contacts=row["contacts"])


def fresh(i, fit, files):
    with study.config(i, fit):
        row, proof, _, state = old.verify(base.study.slot(i), study.mode(i), files)
    assert row["seed"] == 181301+i and not proof["removed"]
    return row, proof, state


def one(i, files, params, reference, changed, fit, play, sim):
    slot = base.study.slot(i)
    prior, landing = [base.source(i, mode) for mode in ("prior", "active")]
    files.extend((prior, landing))
    a, b = [pair.read(path)[0] for path in (prior, landing)]
    p, state = np.array(params["params"]), np.array(params["state"])
    assert a["seed"] == params["seed"] == reference["seed"] == i+181301
    for r in (a, b):
        np.testing.assert_array_equal(state, old.audit.initial(r)["table"])
    with study.config(i, fit):
        assert governor.compare(slot, a, p, state, fit, play) == changed
        law = np.array(json.loads(base.player.FIT.read_bytes())["w"])[None]
        checked = base.checkup.check_motor(slot, "active", b, p, state, law, play, sim)
        prior_check = base.checkup.check_motor(slot, "prior", a, p, state, law, play, sim)
    for data, key in ((checked, "active"), (prior_check, "prior")):
        for k in ("phases", "high_phases"):
            np.testing.assert_array_equal(data[k], reference[key][k])
    if changed is None:
        c, proof, governed = a, None, prior_check
    else:
        c, proof, saved = fresh(i, fit, files)
        np.testing.assert_array_equal(saved, state)
        with study.config(i, fit):
            governed = verify.reconstruct(slot, "governed", c, state, p, fit, play, sim)
    assert prefix(a, c) == changed
    first = prefix(b, c)
    start = [next((j for j, t in enumerate(r["trace"][16:]) if t["started"]), None) for r in (b, c)]
    assert start[0] == start[1]
    stop = min(next((j for j, t in enumerate(r["trace"][16:]) if t["stopped"]), 59) for r in (b, c))
    x, y = record(b, checked, stop), record(c, governed, stop)
    key = screen.available(b)[0]
    np.testing.assert_array_equal(key, screen.available(c)[0])
    return dict(i=i, seed=b["seed"], key=key, landing=x, governed=y, first=first,
                ordinary_change=changed, proof=proof)


def select(rows, role):
    """The simulator results are deliberately absent from this interface."""
    bank, choices = [], []
    for key, observations in rows:
        action, source = reader.choose(role, np.asarray(key), bank)
        bank.append((np.asarray(key), observations[action]))
        choices.append(dict(action=action, source=source))
    return choices


def assign(rows):
    for first in range(0, len(rows), 6):
        batch = rows[first:first+6]
        assert len(batch) == 6
        public = [(r["key"], {k: r[k]["optical"] for k in ("landing", "governed")}) for r in batch]
        for role in reader.ROLES:
            for row, choice in zip(batch, select(public, role), strict=True):
                row.setdefault("choice", {})[role] = choice


def continuity(records, kind):
    values = [x[kind] for x in records if x[kind]]
    if not values:
        return
    out = dict(n=len(values), seconds=sum(x["length"]-1 for x in values)/30.)
    for signal in ("issued", "measured"):
        ok = [m for m in values if m[signal]["axes"]["arm"]["jerk_per_speed"] is not None]
        out[signal] = dict(rapid=sum(t[signal]["rapid"] for t in values),
                           reversals=sum(t[signal]["axes"]["arm"]["reversals"] for t in values),
                           **{k: np.average([x[signal]["axes"]["arm"][k] for x in ok],
                                            weights=[x["length"]-1 for x in ok])
                              for k in ("speed", "jerk", "jerk_per_speed")})
    if kind == "motion":
        out.update(long_tail=sum(m["tail_frames"] == 15 for m in values),
                   tail=max(m["tail"] for m in values))
    return out


def summary(rows, role):
    records = [r[r["choice"][role]["action"]] for r in rows]
    n = np.array([r["n"] for r in records])
    baseline = np.array([r["landing"]["n"] for r in rows])
    d = n-baseline
    groups = d.reshape(-1, 6).sum(1)
    scores = {k: sum(r[k] for r in records) for k in ("n", "high", "rises", "floor", "strong")}
    return dict(**scores, scores=n, stages=n.reshape(-1, 6).sum(0), median=np.median(n),
                through=[(n >= k).sum() for k in (1, 2, 3, 4, 8)], gains=d.clip(min=0).sum(),
                losses=(-d).clip(min=0).sum(), groups=groups, omit=d.sum()-groups.max(),
                displaced=[r["seed"] for i, r in enumerate(rows) if n[i] == 0 and baseline[i] > 0],
                governed=[r["seed"] for r in rows if r["choice"][role]["action"] == "governed"],
                changed=[r["seed"] for r in rows if r["choice"][role]["action"] == "governed"
                         and r["first"] is not None],
                movement=continuity(records, "motion"), matched=continuity(records, "matched"))


def passes(stats):
    a, b = stats["landing"], stats["peak"]
    ma, mb = [x["matched"]["measured"] for x in (a, b)]
    return bool(all(b["n"] > t["n"] for k, t in stats.items() if k != "peak")
                and b["omit"] >= 2 and not b["displaced"] and b["floor"] >= a["floor"]
                and b["strong"] >= a["strong"] and mb["rapid"] <= ma["rapid"]
                and mb["jerk_per_speed"] <= ma["jerk_per_speed"] and abs(mb["speed"]/ma["speed"]-1.) <= .05)


def main():
    files = inputs()
    plan = pair.read(ROOT/"generation.json.gz")
    assert films.src.pins(list(map(Path, plan["pins"]))) == plan["pins"]
    params, _ = films.records("original", files)
    fit = governor.screen.weights()
    rows, holds = [], []
    with pair.runtime() as (play, sim):
        for g in range(8):
            path = base.ROOT/f"check-{g}.json.gz"
            files.append(path)
            report = pair.read(path)
            assert films.src.pins(list(map(Path, report["pins"]))) == report["pins"]
            for item in report["rows"]:
                i = len(rows)
                rows.append(one(i, files, params[i], item, plan["first"][i], fit, play, sim))
            print(g, len(rows), pair.cpu(), flush=True)
    assert len(rows) == 48
    for i in range(48, 52):
        row, proof, _ = fresh(i, fit, files)
        assert row["level"] is None and not any(t["started"] for t in row["trace"])
        assert screen.available(row)[1]["peak"] is None
        holds.append(dict(seed=row["seed"], proof=proof))
    assign(rows)
    stats = {k: summary(rows, k) for k in reader.ROLES}
    for role, d in stats.items():
        print(role, len(d["governed"]), d["n"], d["floor"], d["strong"], d["gains"], d["losses"],
              d["matched"]["measured"]["rapid"], d["stages"])
    base.write(ROOT/"play.json.gz", dict(pins=films.src.pins(files), rows=rows, holds=holds, stats=stats,
               passes=passes(stats), cpu=pair.cpu()))


if __name__ == "__main__":
    main()

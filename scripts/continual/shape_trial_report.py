"""CL1758. Summaries use one vote per setup. Replay shifts are sensitivity checks."""
from hashlib import sha256
import gzip
import json
from pathlib import Path
from statistics import mean


ROOT = Path("artifacts/cl1758_shape_trial")
SCORES = ("hits", "high", "floor", "strong")
SIDES = ("issued", "measured")


def read(name):
    return json.loads(gzip.decompress((ROOT/name).read_bytes()))


def grade(phases):
    a, b = phases
    assert len(a) == len(b) == 13 and all(0 <= x <= y for x, y in zip(b, a, strict=True))
    return dict(zip(SCORES, (a[6], b[6], min(a), min(b)), strict=True))


def outcome(scores):
    total = {k: sum(s[k] for s in scores) for k in SCORES}
    reach = {k: [sum(s[k] >= n for s in scores) for n in (1, 2, 3, 4, 8)] for k in SCORES}
    return dict(total=total, reach=reach)


def pair(rows, name, score):
    a = [r["actual"]["shape"][score] for r in rows]
    b = [r["actual"][name][score] for r in rows]
    d = [x-y for x, y in zip(a, b, strict=True)]
    return dict(gained=sum(max(i, 0) for i in d), lost=sum(max(-i, 0) for i in d),
                omit_best=sum(d)-max(d), omit_worst=sum(d)-min(d),
                opening_gains=sum(x > 0 == y for x, y in zip(a, b, strict=True)),
                opening_losses=sum(y > 0 == x for x, y in zip(a, b, strict=True)),
                changed=[r["seed"] for r, v in zip(rows, d, strict=True) if v])


def motion(rows, name, field):
    records = [r["actual"][name][field] for r in rows if r["actual"][name][field]]
    return {side: dict(rapid=sum(r[side]["fast"] for r in records),
                       speed=mean(r[side]["speed"] for r in records),
                       jerk_per_speed=mean(r[side]["jerk_per_speed"] for r in records))
            for side in SIDES}


def update_counts(row, name):
    f = row["actual"][name]["film"]
    tape = f["tape"]
    changed = [a[1:4] != b[1:4] for a, b in zip(tape, tape[1:])]
    events = [] if name == "frozen" or f["start"] is None else [
        k for k in range(f["start"]+1, len(tape))
        if any(changed[max(f["start"]-1, k-9):k-1])]
    assert len(events) == row["proof"][name]["updates"]
    return sum(k < f["stop"] for k in events)


def actor(rows, name):
    actual = [r["actual"][name] for r in rows]
    fixed = [grade(r["fixed_images"][name]["phases"]) for r in rows]
    scores = [grade(r["phases"]) for r in actual]
    for r, score in zip(actual, scores, strict=True):
        assert all(r[k] == score[k] for k in SCORES)
    forecast = [r["forecast"][name] for r in rows if r["forecast"] is not None]
    errors = [mean(v) for v in forecast]
    gain = [mean(r["forecast"][name])-mean(r["forecast"]["shape"])
            for r in rows if r["forecast"] is not None]
    changes = [r["first_change"] for r in actual if r["first_change"] is not None]
    ends = [r["end"] for r in actual if r["end"]]
    matched = [r["actual"][name]["end"]["travel"] for r in rows
               if all(a["end"] for a in r["actual"].values())]
    proof = [r["proof"][name] for r in rows]
    assert all(r["actuator"] == 146 and not r.get("legacy") for r in proof)
    return dict(**outcome(scores), fixed=outcome(fixed),
                fixed_mismatches={k: [r["seed"] for r, a, b in zip(rows, scores, fixed, strict=True)
                                      if a[k] != b[k]] for k in SCORES},
                blocks=[outcome(scores[i:i+4])["total"] for i in range(0, 12, 4)],
                vs_shape={k: pair(rows, name, k) for k in SCORES},
                forecast=dict(setups=len(errors), intervals=sum(map(len, forecast)),
                              first=mean(v[0] for v in forecast), mae=mean(errors),
                              shape_reduction=mean(gain)/mean(errors),
                              shape_better=sum(d > 0 for d in gain),
                              omit_best=(sum(gain)-max(gain))/(len(gain)-1)),
                first_changes=[changes.count(i) for i in range(3)]+[sum(c > 2 for c in changes)],
                identical=len(rows)-len(changes),
                updates=sum(r["updates"] for r in proof),
                active_updates=sum(update_counts(r, name) for r in rows),
                decisions=sum(r["decisions"] for r in proof),
                removed=sum(r["removed"] for r in proof),
                full=motion(rows, name, "full"), common=motion(rows, name, "motion"),
                stops=len(ends), extended=sum(r["extended"] > 0 for r in ends),
                travel=max(v["travel"] for v in ends), matched=len(matched),
                matched_travel=max(matched))


def series(views, variant):
    part = [v[variant] for v in views]
    return dict(observed=sum(len(v["increment"]) for v in part),
                one=mean(v["increment"][0] for v in part),
                increment=mean(mean(v["increment"]) for v in part),
                displacement=mean(mean(v["displacement"]) for v in part),
                gained=sum(mean(v[variant]["increment"]) < mean(v["frozen"]["increment"])
                           for v in views))


def prefix(records, side):
    views = [r[side]["proposals"] for r in records]
    moved = [v for v, r in zip(views, records, strict=True)
             if r["common_prefix"] and v["frozen"]["step"] != v["updated"]["step"]]
    return dict(all={m: series(views, m) for m in views[0]},
                changed={m: series(moved, m) for m in views[0]}, n_changed=len(moved))


def summarize(data, feedback):
    rows, records = data["attempts"], feedback["records"]
    assert [r["seed"] for r in rows] == [r["seed"] for r in records] == list(range(175801, 175813))
    assert [r["seed"] for r in data["holds"]] == [175813, 175814]
    return dict(activations=sum(r["started"] for r in data["holds"]),
                common=sum(r["common"] for r in rows),
                shared=sum(r["common_prefix"] for r in records),
                actors={name: actor(rows, name) for name in data["names"]},
                prefix={name: prefix(records, name) for name in ("frozen", "shape")})


def main():
    paths = [ROOT/"results.json.gz", ROOT/"prefix.json.gz", Path(__file__).resolve().relative_to(Path.cwd())]
    summary = summarize(*(read(f.name) for f in paths[:2]))
    summary["pins"] = {str(f): sha256(f.read_bytes()).hexdigest() for f in paths}
    with (ROOT/"summary.json").open("x") as f:
        json.dump(summary, f, allow_nan=False, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()

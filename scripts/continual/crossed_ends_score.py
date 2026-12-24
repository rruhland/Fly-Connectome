"""CL836. Reissue public packets and assess paired outcomes through termination."""
from collections import Counter
import json
from pathlib import Path
from statistics import median
from time import process_time
from unittest.mock import patch

from . import crossed_ends as run, crossed_desk_score as audit

ROOT, study, sim = run.ROOT, run.study, run.sim
FIELDS = ("accepted", "second", "pair", "triple", "active", "band", "eight", "longest")


def counts(row):
    flags = row["active"]
    return dict(accepted=int(row["gate"] is not None), second=int(any(flags[1:2])),
                pair=int(flags[1:3] == [True, True]), triple=int(row["triple"]),
                active=sum(flags), band=sum(ok and abs(hit[1] - 160) <= 20
                                            for ok, hit in zip(flags, row["contacts"], strict=True)),
                eight=int(row["longest"] >= 8), longest=row["longest"])


def strongest(rows):
    return min(rows, key=lambda r: (-r["longest"], r["seed"]))["seed"]


def summary(rows):
    totals = [counts(r) for r in rows]
    def total(k):
        return sum(t[k] for t in totals)
    return dict(n=len(rows), misses=len(rows)-total("accepted"), second=total("second"),
                pair=total("pair"), triple=total("triple"), all_active=total("active"),
                target_hits=total("band"), eight=total("eight"),
                median_run=median(t["longest"] for t in totals),
                best=max(t["longest"] for t in totals), best_seed=strongest(rows),
                ends=dict(Counter(r["end"] or "open" for r in rows)))


def compare(visual, comparator, common):
    rows = []
    for v, c in zip(visual, comparator, strict=True):
        assert all(v[k] == c[k] for k in ("seed", "group", "flex", "angle", "level", "sign"))
        a, b = counts(v), counts(c)
        rows.append(dict(seed=v["seed"], group=v["group"], flex=v["flex"],
                         **{k: a[k] - b[k] for k in FIELDS}))

    def effect(k):
        net = sum(r[k] for r in rows)
        best = max(rows, key=lambda r: (r[k], -r["seed"]))
        groups = [sum(r[k] for r in rows if r["group"] == g) for g in range(6)]
        return dict(net=net, gains=[r["seed"] for r in rows if r[k] > 0],
                    losses=[r["seed"] for r in rows if r[k] < 0],
                    rigid=sum(r[k] for r in rows if not r["flex"]),
                    flex=sum(r[k] for r in rows if r["flex"]),
                    omit_seed=best["seed"], drop_best=net - best[k],
                    by_group=groups, drop_best_group=net - max(groups),
                    without_common=sum(r[k] for r in rows if r["seed"] != common))
    return dict(records=rows, **{k: effect(k) for k in FIELDS})


def grade(groups):
    common = strongest([r for rows in groups.values() for r in rows])
    scores, trimmed, split = {}, {}, {}
    for role, rows in groups.items():
        assert len(rows) == len({r["seed"] for r in rows}) == 18
        assert all(r["end"] is not None for r in rows)
        own = strongest(rows)
        scores[role] = summary(rows)
        trimmed[role] = dict(without_common=summary([r for r in rows if r["seed"] != common]),
                             without_best=summary([r for r in rows if r["seed"] != own]))
        split[role] = {"flex" if f else "rigid": summary([r for r in rows if r["flex"] == f])
                       for f in (False, True)}
    effects = {k: compare(groups["body"], groups[k], common) for k in ("learn", "frozen")}
    return dict(omitted=common, scores=scores, trimmed=trimmed, by_tool=split, effects=effects)


def append_tails(row, hashes):
    previous = row
    stages = []
    for seconds, path, updated in run.extended(row):
        hashes[str(path)] = run.digest(path)
        before, after = previous["contacts"], updated["contacts"]
        classify = run.long_offer_score.base.active
        changed = [i+1 for i, (a, b) in enumerate(zip(before, after)) if classify(a) != classify(b)]
        stages.append(dict(seconds=seconds, end=updated["end"], contacts=len(after), amended=changed,
                           frames_added=len(updated["detections"]) - len(previous["detections"])))
        previous = updated
    assert previous["end"] is not None
    return previous, stages


def measure(view, info, group):
    notes = [t["readout"] for t in view["trace"] if t["readout"]]
    changed = sum(any(w != [0., .25, .5, .25, 0., 0., 0., 0.] for w in a["weights"]) for a in notes)
    assert view["role"] != "frozen" or not changed
    metrics = audit.prior.audit.panel_score.metrics(view)
    metrics["threshold_from_target"] = metrics["motion"]
    metrics["motion"] = audit.prior.measured_motion(view)
    return dict(metrics, group=group, offer=view["offer"], updates=changed, **info)


def report():
    import cv2
    cv2.setNumThreads(1)
    original = run.check_source()
    assert json.loads(run.OBS.read_text()) == json.loads(json.dumps(study.collect()))
    hashes = dict(original["hashes"])
    for p in (run.SOURCE, ROOT / "PROTOCOL.md", Path(__file__), Path(run.__file__),
              Path(study.__file__), Path(audit.__file__), study.study.image.ROOT / "results.json",
              *(Path(f"scripts/continual/{name}.cjs") for name in ("fixed_direction", "body_level", "drive_gain"))):
        hashes[str(p.resolve().relative_to(Path.cwd()))] = run.digest(p)
    groups = {k: [] for k in run.ROLES}
    waits = {k: [] for k in run.ROLES}
    extensions = []
    with sim.play.engine(study.fixed.SCRIPT) as engine:
        for group in range(6):
            with study.view(group):
                for args, old in run.cases(group):
                    role = old["role"]
                    if role == "body":
                        visual_prefix = old["prefix"]
                    if role == "frozen":
                        assert visual_prefix == old["prefix"]
                    assert role != "learn" or old["estimate"] == 0.
                    row, stages = (old, []) if old["level"] is None else append_tails(old, hashes)
                    last = row["trace"][-1]["i"]
                    with patch.object(sim.motor.long_offer, "LAST", last):
                        view, info = audit.prior.verify(row, *args, study.policy(engine, role))
                    if row["level"] is None:
                        waits[role].append(dict(seed=row["seed"], allowed=any(t["started"] for t in view["trace"]),
                                                wrote=any(any(t["issued"]) for t in view["trace"]), **info))
                        continue
                    current = measure(view, info, group)
                    source = original["groups"][role][len(groups[role])]
                    assert source["seed"] == current["seed"]
                    if not stages:
                        assert source == current
                    else:
                        extensions.append(dict(seed=row["seed"], role=role, stages=stages,
                                               before=counts(source), after=counts(current),
                                               last_hit=row["contacts"][-1]["time"]))
                    groups[role].append(dict(current, horizon=(last + 1) / 30))
    assert waits == original["waits"] and all(len(w) == 6 for w in waits.values())
    assert len(extensions) == 13
    return dict(grade(groups), groups=groups, waits=waits, extensions=extensions,
                before={k: summary(rows) for k, rows in original["groups"].items()}, hashes=hashes)


if __name__ == "__main__":
    start = process_time()
    data = report()
    (ROOT / "results.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    for k, s in data["scores"].items():
        print(k, s)
    print("Python CPU", process_time() - start)

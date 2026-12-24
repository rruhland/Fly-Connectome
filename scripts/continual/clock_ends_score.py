"""CL847. Independently replay the chronology, public commands and matched holds."""
import json
from pathlib import Path
import resource
import subprocess
from time import process_time
from unittest.mock import patch

from . import clock_ends as run, crossed_ends_score as full, clock_rebound as hold

ROOT, study, sim = run.ROOT, run.study, run.sim
CONTRASTS = {"local": ("body", "constant"), "carry": ("body", "constant", "local", "frozen")}


def grade(groups):
    common = full.strongest([r for rows in groups.values() for r in rows])
    scores, trimmed, split, effects = {}, {}, {}, {}
    for role, rows in groups.items():
        assert len(rows) == len({r["seed"] for r in rows}) == 12
        assert all(r["end"] is not None for r in rows)
        own = full.strongest(rows)
        scores[role] = full.summary(rows)
        trimmed[role] = dict(without_common=full.summary([r for r in rows if r["seed"] != common]),
                             without_best=full.summary([r for r in rows if r["seed"] != own]))
        split[role] = {"flex" if f else "rigid": full.summary([r for r in rows if r["flex"] == f])
                       for f in (False, True)}
    for role, refs in CONTRASTS.items():
        effects[role] = {}
        for ref in refs:
            effect = full.compare(groups[role], groups[ref], common)
            # CL845 has four rooms, unlike CL836's six.
            for field in full.FIELDS:
                e = effect[field]
                e["by_group"] = [sum(r[field] for r in effect["records"] if r["group"] == g)
                                 for g in study.SETTINGS]
                e["drop_best_group"] = e["net"] - max(e["by_group"])
            effects[role][ref] = effect
    return dict(omitted=common, scores=scores, trimmed=trimmed, by_tool=split, effects=effects)


def append(row, hashes):
    stages = []
    classify = run.base.long_offer_score.base.active
    for seconds, path, updated in run.extended(row):
        hashes[str(path)] = run.base.digest(path)
        before, after = row["contacts"], updated["contacts"]
        changed = [i+1 for i, (a, b) in enumerate(zip(before, after)) if classify(a) != classify(b)]
        stages.append(dict(seconds=seconds, end=updated["end"], contacts=len(after), amended=changed,
                           frames_added=len(updated["detections"]) - len(row["detections"])))
        row = updated
    assert row["end"] is not None, (row["seed"], row["role"], "still censored")
    return row, stages


def rebound(rows):
    held = {k: {r["seed"]: r for r in rows if r["role"] == k and r["status"] == "hold"}
            for k in run.ROLES}
    common = sorted(set.intersection(*(set(v) for v in held.values())))
    scores = {}
    for source in ("assigned", "quiet"):
        phases = {}
        for role, records in held.items():
            def pick(r):
                key = hold.ASSIGNED[r["sign"]] if source == "assigned" else source
                return r["motion"][key]["full"]
            phases[role] = {s: pick(records[s]) for s in common}
        summary = {role: hold.describe(items) for role, items in phases.items()}
        effects = {role: {ref: hold.comparison(phases[role], phases[ref]) for ref in refs}
                   for role, refs in CONTRASTS.items()}
        scores[source] = dict(summary=summary, effects=effects)
    return dict(rows=rows, common=common, eligible={k: sorted(v) for k, v in held.items()}, scores=scores)


def report():
    import cv2
    cv2.setNumThreads(1)
    original = run.check_source()
    hashes = dict(original["hashes"])
    for path in (run.prior.RESULT, ROOT / "PROTOCOL.md", Path(__file__), hold.SCRIPT,
                 *(Path(mod.__file__) for mod in (run, run.prior, study, study.control, full, run.base, hold)),
                 *(Path(f"scripts/continual/{name}.cjs") for name in (study.control.SCRIPT, "first_desk"))):
        hashes[str(path.resolve().relative_to(Path.cwd()))] = run.base.digest(path)
    groups = {k: [] for k in run.ROLES}
    waits = {k: [] for k in run.ROLES}
    extensions, holds = [], []
    with subprocess.Popen(["node", str(hold.SCRIPT)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          text=True) as actuator:
        for g in study.SETTINGS:
            with study.replay(g) as (engine, jobs):
                for (old, args, _), job in zip(run.cases(g), jobs, strict=True):
                    assert args == job
                    role = old["role"]
                    row, stages = (old, []) if old["level"] is None else append(old, hashes)
                    last = row["trace"][-1]["i"]
                    with patch.object(sim.motor.long_offer, "LAST", last):
                        view, info = study.prior.verify(row, *args, study.panel.policy(engine, role))
                    if row["level"] is None:
                        waits[role].append(dict(seed=row["seed"], allowed=any(t["started"] for t in view["trace"]),
                                                wrote=any(any(t["issued"]) for t in view["trace"]), **info))
                        continue
                    if role == "body":
                        base = row
                    changed = None
                    for t, b in zip(row["trace"], base["trace"]):
                        assert t["obs"] == b["obs"] and t["measured"] == b["measured"]
                        if t["issued"] != b["issued"]:
                            changed = t["i"]
                            break
                    holds.append(hold.audit(row, actuator))
                    current = full.measure(view, info, g)
                    current.pop("threshold_from_target")
                    updates = current.pop("updates")
                    current["first_change"] = changed
                    source = original["groups"][role][len(groups[role])]
                    assert source["seed"] == current["seed"] and source["gate"] == current["gate"]
                    assert current["first_change"] == source["first_change"]
                    if not stages:
                        assert current == source
                    else:
                        extensions.append(dict(seed=row["seed"], role=role, stages=stages,
                                               before=full.counts(source), after=full.counts(current),
                                               last_hit=row["contacts"][-1]["time"]))
                    groups[role].append(dict(current, horizon=(last + 1) / 30, updates=updates))
    assert actuator.returncode == 0
    assert waits == original["waits"] and all(len(w) == 4 for w in waits.values())
    assert len(extensions) == 20
    return dict(grade(groups), groups=groups, waits=waits, extensions=extensions, rebound=rebound(holds),
                before={k: full.summary(rows) for k, rows in original["groups"].items()}, hashes=hashes)


if __name__ == "__main__":
    start = process_time()
    data = report()
    (ROOT / "results.json").write_text(json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n")
    for k, s in data["scores"].items():
        print(k, s)
    child = resource.getrusage(resource.RUSAGE_CHILDREN)
    print("Python CPU", process_time() - start, "child CPU", child.ru_utime + child.ru_stime)

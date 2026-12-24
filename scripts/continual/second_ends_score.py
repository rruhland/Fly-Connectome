"""CL826. Verify continuous extensions, count every original offer exactly once."""
from collections import Counter
from itertools import groupby
import json
from pathlib import Path
from statistics import median
from time import process_time
from unittest.mock import patch

from . import long_offer_score, second_ends as study, tool_update_score as audit

ROOT, sim = study.ROOT, study.sim


def result(seed, end, active, rises):
    streak = max((sum(group) for flag, group in groupby(active) if flag), default=0)
    return dict(seed=seed, end=end, active=active, longest=streak,
                pair=active[1:3] == [True] * 2, through_four=active[1:4] == [True] * 3,
                band=sum(ok and abs(mm - 160) <= 20 for ok, mm in zip(active, rises, strict=True)))


def measured(row):
    hits = row["contacts"]
    return result(row["seed"], row["end"], [h["speed"] > .05 and h["rise"] >= .045 for h in hits],
                  [1000 * h["rise"] for h in hits])


def crosscheck(row, metrics):
    actual = measured(row)
    assert actual == result(metrics["seed"], metrics["end"], metrics["active"],
                            [h[1] for h in metrics["contacts"]])
    assert (actual["longest"], actual["through_four"]) == (metrics["longest"], metrics["triple"])
    return actual


def finish(run, group, original, hashes):
    parent, _, level, camera, room = study.case(group, original)
    row = original
    seed, role = row["seed"], row["role"]
    checkpoints = []
    for horizon in (8, 30):
        path = study.path(role, seed, horizon)
        hashes[str(path)] = study.digest(path)
        tail = sim.play.read(path)
        complete = long_offer_score.join(row, tail)
        assert study.complete_offer.compare(row, complete) == tail
        assert complete["trace"][-1]["i"] == horizon * 30 - 1
        checkpoints.append(dict(horizon=horizon, **measured(complete)))
        row = complete
        if row["end"] is not None:
            break
    with (study.second_drop.scenes.view(camera, room), sim.play.engine(run.SCRIPT) as engine,
          patch.object(sim.motor.long_offer, "LAST", horizon * 30 - 1)):
        view = audit.audit.verify(parent, row, level, role, study.controller(run, engine, parent))
        final = crosscheck(row, audit.scoring.panel_score.metrics(view))
    amended = [i+1 for i, (a, b) in enumerate(zip(measured(original)["active"], final["active"]))
               if a != b]
    detail = dict(seed=seed, parent=parent["seed"], role=role, before=measured(original),
                  checkpoints=checkpoints, amended=amended, last_hit=row["contacts"][-1]["time"],
                  new_frames=len(row["detections"]) - len(original["detections"]),
                  new_reads=len(row["trace"]) - len(original["trace"]))
    print(seed, role, horizon, final["end"], final["longest"], amended, flush=True)
    return final, detail


def best(rows):
    return min(rows, key=lambda r: (-r["longest"], r["seed"]))["seed"]


def summary(rows):
    return dict(n=len(rows), ends=dict(Counter(r["end"] or "open" for r in rows)),
                pair=sum(r["pair"] for r in rows), through_four=sum(r["through_four"] for r in rows),
                active=sum(sum(r["active"]) for r in rows), band=sum(r["band"] for r in rows),
                median=median(r["longest"] for r in rows),
                best=max(r["longest"] for r in rows), best_seed=best(rows))


def grade(before, after, extensions):
    omit = best([r for rows in after.values() for r in rows])
    scores = {}
    for role, rows in after.items():
        assert len(rows) == 24 and len({r["seed"] for r in rows}) == 24
        assert [r["seed"] for r in rows] == [r["seed"] for r in before[role]]
        def changed(k):
            return [a["seed"] for a, b in zip(rows, before[role], strict=True) if a[k] != b[k]]
        own = best(rows)
        scores[role] = dict(before=summary(before[role]), full=summary(rows), own_omit=own,
                            without_common=summary([r for r in rows if r["seed"] != omit]),
                            without_best=summary([r for r in rows if r["seed"] != own]),
                            changed_pairs=changed("pair"), changed_fourths=changed("through_four"))
    opened = sum(s["before"]["ends"].get("open", 0) for s in scores.values())
    at_eight = sum(e["checkpoints"][0]["end"] is None for e in extensions)
    unfinished = sum(s["full"]["ends"].get("open", 0) for s in scores.values())
    assert opened == len(extensions) == 18
    assert at_eight == sum(len(e["checkpoints"]) == 2 for e in extensions)
    return dict(omitted=omit, scores=scores, open_two=opened, open_eight=at_eight, censored=unfinished)


def report():
    import cv2
    cv2.setNumThreads(1)
    before = {role: [] for role in study.ROLES}
    after = {role: [] for role in study.ROLES}
    waits = Counter()
    extensions, hashes, references = [], {}, {}
    for path in (ROOT / "PROTOCOL.md", Path(__file__), Path(study.__file__)):
        hashes[str(path.resolve().relative_to(Path.cwd()))] = study.digest(path)
    scene = study.second_drop.study
    parents = json.loads((scene.ROOT / "results.json").read_text())["hashes"]
    for group in range(4):
        source = scene.path("bank", group)
        hashes[str(source)] = study.digest(source)
        assert hashes[str(source)] == parents[str(source)]
    for run in study.RUNS:
        controller = Path(f"scripts/continual/{run.SCRIPT}.cjs")
        hashes[str(controller)] = study.digest(controller)
        scores = json.loads((run.ROOT / "results.json").read_text())
        for role in run.ROLES:
            references[role] = {r["seed"]: r for r in scores["groups"][role]}
    for run, group, row in study.sources(hashes):
        role = row["role"]
        if row["level"] is None:
            assert not any(t["started"] or t["issued"] != row["origin"] for t in row["trace"])
            waits[role] += 1
            continue
        current = crosscheck(row, references[role][row["seed"]])
        before[role].append(current)
        if current["end"] is None:
            current, info = finish(run, group, row, hashes)
            extensions.append(info)
        after[role].append(current)
    assert len(waits) == len(before) == 14 and set(waits.values()) == {4}
    return dict(grade(before, after, extensions), waits=dict(waits),
                extensions=extensions, groups=after, hashes=hashes)


if __name__ == "__main__":
    start = process_time()
    data = report()
    (ROOT / "results.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print("Python CPU", process_time() - start)

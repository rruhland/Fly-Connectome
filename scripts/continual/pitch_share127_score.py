"""Reissue every active decision and measurement and regrade each unique trajectory."""
from dataclasses import asdict
import gzip
import json
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

import numpy as np

from . import motion_school122_verify as check, motion_school122_score as grade
from . import pitch_share127_panel as panel
from .pitch_share127_panel import active, prior, physics, sim, motor, fit, ROOT, ROLES

WINDOWS = dict(all=(0, 8), first=(0, 1), second=(1, 2), later=(1, 8), initial=(0, 4),
               changed=(4, 6), restored=(6, 8))


def sharp(q):
    v = np.diff(np.rint(q), axis=0)
    return ((np.minimum(abs(v[:-1]), abs(v[1:])) >= 2) &
            (v[1:]*v[:-1] < 0)).sum(axis=0).tolist()


def metric(params, law, row):
    if row["record"] is None:
        return dict(scores=[0]*3, cut=0, active=False, motion=np.zeros((2, 4)), axes=np.zeros((2, 5, 4)),
                    active_s=0., held=0., hold_turns=[0]*3, rapid=[0]*3, issued=[0]*3,
                    steps=[], start=None, q=[], contacts=[], commands=[], sense=0)
    world = physics.Field(params, law=law)
    with patch.object(physics, "Field", lambda *a, **kw: world):
        result = check.response(params, law, row)
    attempt = active.reader.parse(row["record"])
    moving = [r for r in row["record"]["exchanges"] if r["wrote"] or r.get("retained")]
    q = [active.base.counts(r["q"], moving[0]["q"])[1:4] for r in moving]
    refs = [active.base.counts(r["issued"], moving[0]["ref"])[1:4] for r in moving]
    duration = max(0., moving[-1]["sampled"]-moving[0]["sampled"]) if moving else 0.
    observed = sharp(q) if q else [0]*3
    requested = sharp([(0, 0, 0)]+refs)
    full = world.samples[:world.count+1]
    end = row["until"] if moving else 0.
    held = full[full[:, 0].searchsorted(end+np.arange(16)/30.+1e-10, side="right")-1, 2:5]
    dense = full[1:1+row["markers"]]
    hits = check.c.contacts(dense)
    heights = check.lift.common_heights(dense, check.c)
    cutoff = dense
    if row["end"] == "Timing discontinuity":
        cutoff = dense[dense[:, 0] <= moving[-1]["ack"]]
    clipped = check.lift.streak(check.c.contacts(cutoff), check.lift.common_heights(cutoff, check.c), .045)
    contacts = [[float(v[0]), float(x[1])] for v, x in zip(hits[:5], heights[:5], strict=True)]
    return dict(result, cut=clipped, active=bool(moving), motion=row["motion"], active_s=duration,
                held=row["held"], hold_turns=sharp(held), rapid=observed, issued=requested, steps=attempt.steps,
                start=row["start"], q=q, contacts=contacts, commands=refs, sense=len(moving))


def audit(mode, i, files):
    path = panel.path(mode, i)
    files.add(path)
    blob = json.load(gzip.open(path))
    assert blob["mode"] == mode and blob["i"] == i and blob["pins"] == panel.pins()
    params, _, config = panel.room(mode, i)
    groups = {k: [] for k in ROLES}
    state = {k: panel.Session() for k in ROLES}
    parent = prior.settings()
    old = None
    if mode in ("desk", "mjpg"):
        source = prior.ROOT/f"{'proxy' if mode=='desk' else 'mjpg'}-{i}.json.gz"
        files.add(source)
        old = json.load(gzip.open(source))["groups"]["ready"]
    if mode == "delayed":
        source = panel.base.path("delayed", i)
        files.add(source)
        data = json.load(gzip.open(source))["trials"]
        old = [r["paths"][r["roles"]["earlier"]["index"]] for r in data]
    counts = dict(paths=0, reads=0, motion=0, updated=0)
    for j, pair in enumerate(blob["trials"]):
        scores = {}
        for role in ROLES:
            point = pair["roles"][role]
            idx = point["index"]
            row = pair["paths"][idx]
            if old is not None and role == "prior":
                assert row == {k: old[j][k] for k in row}
            if idx not in scores:
                scores[idx] = metric(params[j], config[j][0], row)
                counts["paths"] += 1
            owner = state[role]
            assert point["before"] == json.loads(json.dumps(asdict(owner)))
            updated = owner
            if row["record"]:
                policy = owner.issue(role, parent)
                actors = []
                def capture(model, curve):
                    actors.append(motor.Actor(model, curve))
                    return actors[-1]
                with patch.object(active, "Actor", capture):
                    checked = active.replay(row["record"], policy, owner.curve)
                sim.verify(checked)
                assert len(actors) == 1
                counts["reads"] += len(checked.proposals)
                counts["motion"] += sum(x.enabled for x in checked.proposals)
                if role != "blind":
                    accepted = checked.attempt.eligible and role not in ("frozen", "prior", "fixed", "reset")
                    memory = actors[0].load.evidence if accepted else owner.history
                    updated = panel.Session(checked.memory, memory)
                    counts["updated"] += int(memory != owner.history)
            assert point["after"] == json.loads(json.dumps(asdict(updated)))
            state[role] = updated
            groups[role].append(dict(scores[idx], i=i, j=j, index=idx,
                    evidence=owner.history.estimate(), learned=updated.history != owner.history))
        assert len(scores) == len(pair["paths"])
    return groups, counts, blob["cpu"]


def summary(rows):
    def at(lo, hi):
        return [row for row in rows if lo <= row["j"] < hi]
    def mean(k):
        return np.mean([r[k] for r in rows], axis=0).tolist()
    def total(k):
        return np.sum([r[k] for r in rows], axis=0).tolist()
    def clearance(number):
        seen = [r["contacts"][number-1] for r in rows if len(r["contacts"]) >= number]
        return dict(n=len(seen), median=np.median(seen, axis=0).tolist() if seen else None)
    def hold():
        return dict(mean=mean("held"), worst=max(r["held"] for r in rows))
    return dict(windows={k: grade.count(at(*ix)) for k, ix in WINDOWS.items()},
                small=grade.count(rows, 0), large=grade.count(rows, 2),
                cut=grade.count([dict(r, scores=[None, r["cut"]]) for r in rows]),
                motion=mean("motion"), axes=mean("axes"), held=hold(), active_s=total("active_s"),
                rapid=total("rapid"), issued=total("issued"), held_sharp=total("hold_turns"),
                rapid_s=(np.array(total("rapid"))/max(.01, total("active_s"))).tolist(),
                second=clearance(2), third=clearance(3), fourth=clearance(4),
                samples=total("sense"), updated=total("learned"),
                evidence=[r["evidence"] for r in rows])


def paired(new, old):
    rows = []
    for a, b in zip(new, old, strict=True):
        assert (a["i"], a["j"]) == (b["i"], b["j"])
        moved = check.align(a, b)
        if moved:
            rows.append(dict(i=a["i"], j=a["j"], **moved, new=a["scores"], before=b["scores"],
                             now=a["contacts"], earlier=b["contacts"]))
    def y(x):
        return np.array([r["scores"][1] for r in x]).reshape(-1, 8)
    return dict(issued=len(rows), measured=sum(r["measured"] is not None for r in rows),
                **{k: panel.screen.effects(y(new), y(old), level)
                   for k, level in zip(("opening", "pair", "triple", "four", "total"), (1, 2, 3, 4, 0))},
                changes=rows)


def test(data, effects):
    a, b = data["carry"], data["prior"]
    c = effects["prior"]
    return (c["pair"]["net"] > 0 and c["opening"]["net"] >= 0 and
            a["motion"][1][2] <= b["motion"][1][2] and a["rapid_s"][0] <= b["rapid_s"][0] and
            any(a["windows"]["later"]["reached"][k] > data["reset"]["windows"]["later"]["reached"][k]
                for k in (1, 2)))


def score(mode):
    start = process_time()
    files = {Path(__file__), Path(check.__file__), Path(grade.__file__)}
    groups = {k: [] for k in ROLES}
    cpu, count = 0., {}
    for i in range(panel.ROOMS[mode]):
        items, c, t = audit(mode, i, files)
        cpu += t
        for k, v in c.items():
            count[k] = count.get(k, 0)+v
        for role, rows in items.items():
            groups[role].extend(rows)
        print(mode, i, count, round(process_time()-start, 2), flush=True)
    data = {k: summary(r) for k, r in groups.items()}
    comparisons = {k: paired(groups["carry"], v) for k, v in groups.items() if k != "carry"}
    assert not any(c["j"] == 0 for c in comparisons["reset"]["changes"])
    for role, z in data.items():
        print(mode, role, z["windows"]["all"]["reached"], z["rapid"], round(z["motion"][1][2]),
              round(z["held"]["mean"], 2), flush=True)
    fit.src.write(ROOT/(mode+".json"), dict(counts=data, paired=comparisons,
                  promising=test(data, comparisons), files=fit.src.pin(files), audit=count,
                  generation=cpu, cpu=process_time()-start))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run with assertions")
    for group in sys.argv[1:]:
        score(group)

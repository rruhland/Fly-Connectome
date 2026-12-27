"""CL1853. Evaluate the same history rules with four drops and changed preparation."""
import json
from pathlib import Path

import numpy as np

from . import visible_clearance_challenge as study
from .visible_clearance_challenge import ROOT, FOLDER, original, old, pair, governor, films, sessions
from .visible_clearance_score import base, screen, reader, verify


def extract(i, files):
    a = sessions.source("varied", i, "reset")
    b = FOLDER/f"active-{i}.json.gz"
    files.extend([a, b])
    u, v = [pair.read(path)[0] for path in (a, b)]
    assert u["seed"] == v["seed"] == 182001+i
    k, x = screen.available(u)
    z, y = screen.available(v)
    np.testing.assert_array_equal(k, z)
    return (k, dict(landing=x, governed=y)), (u, v)


def choices(inputs, width):
    assert len(inputs) % width == 0
    out = []
    for j in range(0, len(inputs), width):
        batch = inputs[j:j+width]
        decisions = {role: original.select(batch, role) for role in reader.ROLES}
        out.extend([{role: d[i] for role, d in decisions.items()} for i in range(width)])
    return out


def verify_one(i, records, files, params, ref, play, sim, fit):
    a, b = records
    p, state = np.array(params["params"]), np.array(params["state"])
    assert params["seed"] == ref["seed"] == a["seed"]
    first = original.prefix(a, b)
    with study.config(i, fit):
        r, proof, _, saved = old.verify(i, "active", files)
        assert not proof["removed"] and r == b
        np.testing.assert_array_equal(saved, state)
        np.testing.assert_array_equal(old.audit.initial(a)["table"], state)
        law = np.array(json.loads(base.player.FIT.read_bytes())["w"])[None]
        checked = base.checkup.check_motor(i, "active", a, p, state, law, play, sim)
        governed = verify.reconstruct(i, "governed", b, state, p, fit, play, sim)
    for k in ("phases", "high_phases"):
        np.testing.assert_array_equal(checked[k], ref["reset"][k])
    stop = min(next((j for j, t in enumerate(r["trace"][16:]) if t["stopped"]), 59) for r in (a, b))
    starts = [next((j for j, t in enumerate(r["trace"][16:]) if t["started"]), None) for r in (a, b)]
    assert starts[0] == starts[1]
    return dict(seed=a["seed"], first=first, proof=proof, landing=original.record(a, checked, stop),
                governed=original.record(b, governed, stop))


def rollup(rows, role, width):
    records = [r[r["choice"][role]["action"]] for r in rows]
    n = np.array([r["n"] for r in records])
    baseline = np.array([r["landing"]["n"] for r in rows])
    delta = n-baseline
    groups = delta.reshape(-1, width).sum(1)
    restore = delta[width-1::width]
    indices = [i for i, r in enumerate(rows) if r["choice"][role]["action"] == "governed"]
    counts = {k: sum(r[k] for r in records) for k in ("n", "high", "rises", "floor", "strong")}
    return dict(**counts, scores=n, stages=n.reshape(-1, width).sum(0), median=np.median(n),
                through=[(n >= k).sum() for k in (1, 2, 3, 4, 8)], gains=delta.clip(min=0).sum(),
                losses=(-delta).clip(min=0).sum(), groups=groups, omit=delta.sum()-groups.max(),
                restoration=restore, omit_restoration=restore.sum()-restore.max(),
                displaced=[r["seed"] for i, r in enumerate(rows) if n[i] == 0 and baseline[i] > 0],
                governed=[rows[i]["seed"] for i in indices],
                changed=[rows[i]["seed"] for i in indices if rows[i]["first"] is not None],
                movement=original.continuity(records, "motion"), matched=original.continuity(records, "matched"))


def main():
    files = [*study.inputs(), Path(__file__)]
    public, episodes = zip(*(extract(i, files) for i in range(24)), strict=True)
    selected = choices(public, 4)
    # Neither score nor any metadata from the alternative trajectory enters a choice.
    params, _ = films.records("varied", files)
    fit = governor.screen.weights()
    rows, selected_marks = [], []
    with pair.runtime() as (play, sim), screen.audit.runtime() as physical:
        for g in range(6):
            path = sessions.ROOT/f"varied-check-{g}.json.gz"
            files.append(path)
            data = pair.read(path)
            assert films.src.pins(list(map(Path, data["pins"]))) == data["pins"]
            for ref in data["rows"]:
                i = len(rows)
                assert ref["i"] == i
                record = verify_one(i, episodes[i], files, params[i], ref, play, sim, fit)
                record.update(choice=selected[i], key=public[i][0])
                rows.append(record)
                chosen = selected[i]["peak"]["action"]
                episode = episodes[i][int(chosen == "governed")]
                selected_marks.append(dict(group=g, seed=record["seed"], optical=record[chosen]["optical"],
                                           peak=screen.grade(episode, np.array(params[i]["params"]), physical)))
            print(g, pair.cpu(), flush=True)
    stats = {k: rollup(rows, k, 4) for k in reader.ROLES}
    for k, d in stats.items():
        print(k, len(d["governed"]), d["n"], d["floor"], d["strong"], d["stages"])
    ok = (stats["peak"]["omit_restoration"] > 0 and stats["peak"]["stages"][-1] >
          max(stats[k]["stages"][-1] for k in ("landing", "recent")))
    cost = sum(t["proof"]["cpu"] for t in rows)
    base.write(ROOT/"transfer.json.gz", dict(rows=rows, stats=stats, success=bool(ok), marks=selected_marks,
               observed=screen.changes(selected_marks, "peak"), pins=films.src.pins(files),
               cpu=pair.cpu(), simulation=cost))


if __name__ == "__main__":
    main()

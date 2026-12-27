"""CL1843. Separate transfer of a preparation from what the next movement taught."""
from pathlib import Path

import numpy as np

from . import kernel_recall as recall, arm_kernel as model

ROOT = Path("artifacts/cl1843_response_split")
ROLES = ("ready", "association", "prior", "innovation", "swap", "complete", "late",
         "foreign_prior", "foreign_innovation")


def donor(group, present, required):
    """Choose cyclically among donors containing every required earlier measurement."""
    count = len(present)
    for off in range(1, count):
        d = (group+off)%count
        if all(present[d][j] for j in required):
            return d
    raise ValueError("No complete donor")


def entry(state, movement):
    key, fitted = recall.record(state, movement)
    return key, fitted, state[:24].reshape(3, 8).copy()


def estimate(state, bank, role, other=None):
    ready = state[:24].reshape(3, 8)
    weights = recall.weights(state, [(key, full) for key, full, _ in bank])
    if role == "ready":
        return state.copy(), weights*0., 0.
    if role in ("swap", "complete", "late"):
        values = [full for _, full, _ in other]
    elif role == "foreign_prior":
        values = [p if full is not None else None for _, full, p in other]
    elif role == "foreign_innovation":
        values = [ready+(full-p) if full is not None else None for _, full, p in other]
    elif role == "prior":
        values = [prior if full is not None else None for _, full, prior in bank]
    elif role == "innovation":
        values = [ready+(full-prior) if full is not None else None for _, full, prior in bank]
    elif role == "association":
        values = [full for _, full, _ in bank]
    else:
        raise ValueError(role)
    missing = sum(w for w, x in zip(weights, values, strict=True) if x is None)
    if role != "swap" and missing:
        raise ValueError("Missing donor movement")
    return model.combine(state, values, weights), weights, float(missing)


def panel_forecasts(rows, width, study):
    buckets = dict(all=range(width), first=[0], changed=[width//2], restored=[width-1],
                   repeat=([1, 2, 4] if width == 6 else [1]))
    buckets["familiar"] = [*buckets["repeat"], *buckets["restored"]]
    summary = {}
    for name, slots in buckets.items():
        keep = [r for r in rows if r["i"]%width in slots and r["errors"]]
        summary[name] = dict(n=len(keep), roles={
            k: dict(horizons=[study.mae(keep, k, h=h) for h in range(3)],
                    by_step=[study.mae(keep, k, at=i) for i in range(5)]) for k in ROLES})
    familiar = summary["familiar"]
    keep = [r for r in rows if r["i"]%width in buckets["familiar"] and r["errors"]]
    gains = []
    for g in range(len(rows)//width):
        part = [r for r in keep if r["i"]//width == g]
        if part:
            gains.append(study.mae(part, "ready")-study.mae(part, "innovation"))
    mae = {k: r["horizons"][1] for k, r in familiar["roles"].items()}
    summary.update(gains=gains, passed=bool(sum(gains) > max(gains)
                   and mae["innovation"] < .9*mae["ready"] and mae["innovation"] < mae["prior"]))
    return summary


def choose(state, bank, others, fixed, g, own):
    present = [[full is not None for _, full, _ in hist] for hist in others]
    required = [j for j, (_, full, _) in enumerate(bank["ready"]) if full is not None]
    ids = dict(complete=donor(g, present, required), swap=(g+1)%len(others), late=fixed)
    answers = {}
    for role in ROLES:
        history = bank[role] if own else bank["ready"]
        source = "complete" if role.startswith("foreign_") else role
        other = others[ids[source]] if source in ids else None
        answers[role] = estimate(state, history, role, other)
    if not own:
        np.testing.assert_allclose(answers["association"][0]-state,
            (answers["prior"][0]-state)+(answers["innovation"][0]-state), atol=1.e-12, rtol=0)
        np.testing.assert_allclose(answers["complete"][0]-state,
            (answers["foreign_prior"][0]-state)+(answers["foreign_innovation"][0]-state),
            atol=1.e-12, rtol=0)
    return answers, ids


def film(study, e, raw, guesses, play, simulate):
    pair = study.pair
    initial = np.stack([guesses[k][0] for k in ROLES])
    x = np.repeat(e["landing"][None], len(ROLES), axis=0)
    u, q = play(e["p"][0], e, x, initial.copy(), detail=True)
    study.action.record(e, u, q[:, :, :3], simulate, raw)
    n, h = pair.common.grade(simulate, e, u)
    if e["frames"]:
        cost, turns, issued, tail = pair.common.base.motion.motion(e, q[:, :, :3], u)
    else:
        cost, turns, issued, tail = np.zeros((4, len(u)))
    results, learned = {}, {}
    for j, role in enumerate(ROLES):
        m = study.replay(e, u, q, j)
        learned[role] = entry(e["state"], m)
        if j == 0 and m is not None:
            obs = study.score.move(raw)
            np.testing.assert_array_equal(obs.u, m.u)
            np.testing.assert_array_equal(obs.q, m.q)
        indices = np.flatnonzero((u[j] != u[0]).any(1))
        t = raw["trace"][16+int(indices[0])]["obs"]["now"] if len(indices) else None
        before = [int(t is not None and a < len(raw["contacts"]) and t < raw["contacts"][a]["time"])
                  for a in range(2)]
        results[role] = dict(first=t, n=int(n[6, j]), high=int(h[6, j]), floor=int(n[:, j].min()),
                             strong=int(h[:, j].min()), turns=int(turns[j]), issued=int(issued[j]),
                             cost=float(cost[j]), tail=float(tail[j]), before=before,
                             weights=guesses[role][1], response=recall.response(initial[j]))
    return results, learned


def evaluate(study, name, ref, files, play, simulate):
    groups, width = study.SIZE[name]
    captured, _ = study.records(name, files)
    # For 'late' only, take one donor with every measured slot, even later slots.
    availability = [[bool(r["errors"]) for r in ref[g*width:(g+1)*width]] for g in range(groups)]
    fixed = [donor(g, availability, range(width)) for g in range(groups)]
    banks = [{k: [] for k in ROLES} for _ in range(groups)]
    rows = []
    for t in range(width):
        pending = []
        other = [b["ready"] for b in banks]
        for g in range(groups):
            i = g*width+t
            r = study.action.read(name, i, files)
            e = study.build(name, i, r, captured[i])
            state = e["state"]
            m = study.score.move(r)
            pred, donors = choose(state, banks[g], other, fixed[g], g, False)
            errors = {k: model.errors(m, pred[k][0]) for k in ROLES} if m is not None else {}
            act, _ = choose(state, banks[g], other, fixed[g], g, True)
            scores, learned = film(study, e, r, act, play, simulate)
            assert r["seed"] == ref[i]["seed"] and bool(errors) == bool(ref[i]["errors"])
            for k in ROLES[1:]:
                np.testing.assert_array_equal(act[k][1], pred["association"][1])
            for k in ("ready", "association", "swap"):
                old = ref[i]["play"][k]
                for field, value in scores[k].items():
                    if field in ("weights", "response"):
                        np.testing.assert_array_equal(value, old[field])
                    else:
                        assert value == old[field], (i, k, field)
                if errors:
                    assert errors[k] == ref[i]["errors"]["selected" if k == "association" else k]
            pending.append(learned)
            rows.append(dict(i=i, seed=r["seed"], donors=donors, errors=errors, play=scores,
                             mass=float(pred["association"][1].sum()), omitted=pred["swap"][2]))
        for hist, learned in zip(banks, pending, strict=True):
            for k in ROLES:
                hist[k].append(learned[k])
    rows.sort(key=lambda r: r["i"])
    stats = panel_forecasts(rows, width, study.score)
    outcomes = {}
    for k in ROLES:
        vals = [r["play"][k] for r in rows]
        delta = np.array([v["n"]-r["play"]["ready"]["n"] for v, r in zip(vals, rows)])
        outcomes[k] = dict(**{key: sum(v[key] for v in vals) for key in
                             ("n", "high", "floor", "strong", "turns", "issued")},
                           gains=int(np.maximum(delta, 0).sum()), losses=int(np.maximum(-delta, 0).sum()),
                           displaced=sum(v["n"] == 0 and r["play"]["ready"]["n"] > 0
                                         for v, r in zip(vals, rows)),
                           before=np.sum([v["before"] for v in vals], axis=0))
    print(name, stats["passed"], {k: x["horizons"][1] for k, x in stats["familiar"]["roles"].items()},
          outcomes, study.pair.cpu(), flush=True)
    return dict(rows=rows, forecasts=stats, outcomes=outcomes)


def main():
    from . import kernel_recall_film as study
    source = study.ROOT/"results.json.gz"
    files = [*study.inputs(), source, Path(__file__), ROOT/"PROTOCOL.md", ROOT/"EXCHANGE.md"]
    d = study.pair.read(source)
    assert study.src.pins(list(map(Path, d["pins"]))) == d["pins"]
    with study.pair.runtime() as (play, simulate):
        panels = {name: evaluate(study, name, data["rows"], files, play, simulate)
                  for name, data in d["panels"].items()}
    study.base.write(ROOT/"results.json.gz", dict(panels=panels, pins=study.src.pins(files)))
    print(study.pair.cpu())


if __name__ == "__main__":
    main()

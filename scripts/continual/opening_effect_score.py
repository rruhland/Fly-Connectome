"""CL1723. Evaluate the frozen opening readout on separate camera histories."""
from pathlib import Path

import numpy as np

from . import opening_effect_fit as fit
from .opening_effect_fit import actor, source, ROOT, MENU


def batches(base, files):
    constants = base.acquire.learned()
    for panel, driver in base.film.PANELS.items():
        for g, h in enumerate(base.film.histories(files, panel)):
            f = driver.ROOT / f"tree-{g}.json.gz"
            files.append(f)
            raw = source.read(f)[:-1]
            cases = [base.case(e, r, None, j, constants)
                     for j, (e, r) in enumerate(zip(h, raw, strict=True))]
            yield panel, g, -1, cases, raw
    for g, a, cases in base.episodes(files, False):
        panel = cases[0][0]["panel"]
        raw = source.read(base.film.PANELS[panel].ROOT / f"tree-{g}.json.gz")[:-1]
        yield panel, g, a, cases, raw


def diagnostics(sim, play, base, state, case, feature, model, action):
    """Retrospective grade only. The actor's state never receives this branch."""
    e, p, x, _, _ = case
    if feature is None:
        return None, None
    m = np.repeat(state[:1], len(MENU), axis=0)
    u, _ = play(p, e, actor.rates(x, range(len(MENU))), m)
    base.motor.check_commands(e, u)
    h = sim(p, u)
    result = {}
    for key, y in fit.labels(h).items():
        mask = np.isfinite(y)
        if not mask[0]:
            result[key] = None
            continue
        weights = model["fitted"][key]
        base_pred = float(feature @ np.array(weights["base"]))
        pred = np.array(weights["delta"]) @ feature
        target = y - y[0]
        available = mask.copy()
        available[0] = False
        assert available.any()
        result[key] = dict(actual=y[0], predicted=base_pred,
                           error=float(abs(pred[available] - target[available]).mean()),
                           zero=float(abs(target[available]).mean()), n=int(available.sum()),
                           chosen=float(target[action]) if mask[action] else None,
                           expected=float(pred[action]))
    result["hits"] = int(source.counts(h[action], e["deadline"]))
    result["baseline"] = int(source.counts(h[0], e["deadline"]))
    return result, u[action]


def evaluate(base, play, sim, model, panel, g, a, cases, raw):
    state = base.run.start(len(actor.ROLES))
    policy = np.array(model["policy"])
    for j, (case, record) in enumerate(zip(cases, raw, strict=True)):
        e, p, x, _, signal = case
        assert e["r"]["seed"] == record["seed"]
        feature = fit.context(record["trace"], e, signal)
        indices = actor.decide(feature, model, policy)
        receipt, matched = diagnostics(sim, play, base, state, case, feature, model, indices[1])
        u, q = play(p, e, actor.rates(x, indices), state)
        base.motor.check_commands(e, u)
        if a < 0:
            np.testing.assert_array_equal(u[0], e["tape"])
        if j == 0 and matched is not None:
            np.testing.assert_array_equal(u[1], matched)
        if feature is not None:
            assert np.all(u[:, :e["r"]["start"]] == u[0, :e["r"]["start"]])
        h = [sim(base.timing.desynchronize(p, t), u) for t in (0, -6, 6)]
        n, high = [source.counts(h[0], e["deadline"], mm) for mm in (45, 50)]
        floor = np.minimum.reduce([source.counts(y, e["deadline"]) for y in h])
        if receipt:
            assert receipt["baseline"] == n[0]
        if a < 0:
            expected = np.array(e["r"]["expected"]).reshape(-1, 5)
            observed = h[0][0]
            present = observed[:, 3] > 0
            np.testing.assert_allclose(observed[present][:, [0, 1, 3, 4]], expected[:, [0, 1, 3, 4]],
                                       atol=1e-7, rtol=0)
        turns, issued, tail = (base.motion.motion(e, q, u)[1:] if feature is not None
                               else [np.zeros(len(u))] * 3)
        yield dict(seed=e["r"]["seed"], panel=panel, room=(panel, g), arm=a, offer=j,
                   level=p[109], active=bool(e["frames"]), indices=indices, diagnostic=receipt,
                   feature=feature.tolist() if feature is not None else None,
                   hits=n.tolist(), floor=floor.tolist(), high=high.tolist(),
                   turns=turns.tolist(), issued=issued.tolist(), tail=tail.tolist(),
                   pitch=u[:, :, 1:4].astype(int).tolist(),
                   changed=(u != u[:1]).any((1, 2)).tolist())


def effects(rows):
    out = {}
    for k in actor.SCALES:
        d = [r["diagnostic"][k] for r in rows if r["diagnostic"] and r["diagnostic"][k]]
        selected = [r for r in d if r["chosen"] is not None]
        true = np.array([r["chosen"] for r in selected])
        pred = np.array([r["expected"] for r in selected])
        out[k] = dict(n=len(d), baseline=float(np.mean([abs(r["actual"]) for r in d])),
                      forecast=float(np.mean([abs(r["actual"] - r["predicted"]) for r in d])),
                      masks=sum(r["n"] for r in d),
                      all_zero=float(np.mean([r["zero"] for r in d])),
                      all_effect=float(np.mean([r["error"] for r in d])),
                      chosen=len(selected), nonzero=int((true != 0).sum()), correct=int((pred * true > 0).sum()),
                      chosen_zero=float(np.mean(abs(true))), chosen_effect=float(np.mean(abs(true - pred))))
    return out


def report(rows):
    groups = sorted(set(tuple(r["room"]) for r in rows))
    output = {}
    for i, name in enumerate(actor.ROLES):
        z = {}
        for metric in ("hits", "high", "floor"):
            n = np.array([r[metric][i] for r in rows])
            old = np.array([r[metric][0] for r in rows])
            d = n - old
            by_group = [int(sum(v for v, r in zip(d, rows, strict=True) if tuple(r["room"]) == g)) for g in groups]
            z[metric] = dict(total=int(n.sum()), gain=int(d.clip(min=0).sum()), lost=int(-d.clip(max=0).sum()),
                             first=sum(r[metric][i] for r in rows if r["offer"] == 0),
                             weak=sum(r[metric][i] for r in rows if r["level"] <= .7),
                             reached=[int((n >= j).sum()) for j in (1, 2, 3, 4, 8)],
                             by_group=by_group, omit=[int(d.sum()) - v for v in by_group])
        z.update(turns=sum(int(r["turns"][i]) for r in rows), issued=sum(int(r["issued"][i]) for r in rows),
                 worst=max(r["tail"][i] for r in rows))
        output[name] = z
    return output


def main():
    from . import delay_readout as base
    f = ROOT / "fit.json.gz"
    fit_data = source.read(f)
    assert source.pins(map(Path, fit_data["pins"])) == fit_data["pins"]
    files = [f, Path(__file__), Path(base.film.__file__), *map(Path, fit_data["pins"])]
    trained = {r["seed"] for r in source.read(ROOT.parent / "cl1721_steering_room/results.json.gz")["rows"]}
    data = {"original": [], "switch": []}
    with base.run.runtime() as play, fit.physics() as sim:
        for panel, g, a, cases, raw in batches(base, files):
            data["original" if a < 0 else "switch"].extend(
                evaluate(base, play, sim, fit_data["model"], panel, g, a, cases, raw))
    for key, n in (("original", 48), ("switch", 96)):
        assert len(data[key]) == len({(r["seed"], r["arm"]) for r in data[key]}) == n
        assert trained.isdisjoint(r["seed"] for r in data[key])
    report_data = dict(data=data, roles=actor.ROLES, stats={k: report(r) for k, r in data.items()},
                       effects={k: effects(r) for k, r in data.items()}, cpu=base.ref.job.cpu(), pins=source.pins(files))
    fit.write("results.json.gz", report_data)
    print(report_data["cpu"])


if __name__ == "__main__":
    main()

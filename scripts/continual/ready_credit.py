"""CL1745. Isolate the response learned before Ready from evidence acquired in Ready."""
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


ROOT = Path("artifacts/cl1745_ready_credit")
LOCK = "7fdb2316b994cb535f95cdb0b4376d1074d6d4c5d396b75eecaeb9d5632cb34b"
MARGIN = Path("artifacts/cl1741_timing_margin/results.json.gz")
STEP = 360. / 4096
PANELS = (1680, 1684, 1693, 1726, 1737)
ROLES = ("cold", "narrow", "broad", "cold_ready", "narrow_ready", "broad_ready",
         "mean_ready", "cov_ready", "generic", "same", "same_ready", "other_ready",
         "cold_frozen", "broad_frozen")
PAIRS = {
    "broad_ready": ("cold_ready", "narrow_ready", "broad", "mean_ready", "cov_ready",
                    "generic", "broad_frozen"),
    "same_ready": ("broad_ready", "other_ready", "same"),
    "cold_ready": ("cold", "cold_frozen"),
    "narrow_ready": ("narrow",),
    "broad": ("cold", "narrow"),
    "same": ("broad",),
}


def design(commands, readings):
    """Position observations, each following the preceding issued command."""
    u, q = np.asarray(commands, float), np.asarray(readings, float)
    if (u.shape != q.shape or u.ndim != 2 or u.shape[1] != 3 or len(u) < 1 or
            not all(np.isfinite(x).all() and (np.rint(x) == x).all() for x in (u, q))):
        raise ValueError("Expected matching whole-count pitch positions")
    xs, ys = [np.empty((0, 24))], [np.empty(0)]
    for k in range(3):
        j = np.flatnonzero(np.diff(u[:, k]))
        if len(j):
            window = slice(j[0]+1, j[-1]+10)
            motion = np.pad(u[:, k]-u[0, k], (7, 0))
            taps = np.lib.stride_tricks.sliding_window_view(motion, 8)[window, ::-1]
            x = np.zeros((len(taps), 24))
            x[:, 8*k:8*(k+1)] = taps
            xs.append(x)
            ys.append(q[window, k]-q[0, k])
    return np.vstack(xs), np.concatenate(ys)


def condition(prior, x, y):
    """Keep posterior precision in the active observer's degree units."""
    if not len(y):
        return prior.copy()
    w, cov = prior[:24], prior[24:].reshape(24, 24)
    precision = np.linalg.inv(cov)
    post = np.linalg.inv(precision + STEP**2 * (x.T @ x))
    mean = w + post @ (STEP**2 * (x.T @ (y-x@w)))
    return np.r_[mean, post.ravel()]


def ready(row):
    prep = row["prefix"]["prep"]
    u = np.array([t["issued"][1:4] for t in [row["idle"][-1], *prep[:-1]]]) / STEP
    q = np.array([t["encoder"][1:4] for t in prep]) / STEP
    assert len(u) == 60 and abs(np.diff(u, axis=0)).max() <= 2
    return u, q


def initialize(base, priors, constants, u, q, same, other):
    cold, narrow, broad = priors
    x, y = design(u, q)
    def update(state):
        return condition(state, x, y)
    mean = np.r_[broad[:24], cold[24:]]
    cov = np.r_[cold[:24], broad[24:]]
    generic = base.initial(u, q, constants)[4]
    local = base.previous.learn(broad, same)
    wrong = base.previous.learn(broad, other)
    bank = np.stack([cold, narrow, broad, update(cold), update(narrow), update(broad),
                     update(mean), update(cov), generic, local, update(local), update(wrong)])
    return np.vstack((bank, bank[[3, 5]]))


def errors(weights, du, enc):
    """One common opening with no updates. Predict in encoder counts."""
    velocity = np.diff(enc, axis=0)
    if len(du) != len(velocity) or not 1 <= len(du) <= 5:
        raise ValueError("Expected 1 to 5 writes followed by receipts")
    taps = np.lib.stride_tricks.sliding_window_view(
        np.pad(du, ((7, 0), (0, 0))), 8, axis=0)[:, :, ::-1]
    estimate = np.einsum("mjk,tjk->mtj", weights.reshape(-1, 3, 8), taps)
    return abs(estimate - velocity).mean(axis=2)


def compare_prefix(a, b, k, stop, cmd, pos):
    idx = np.flatnonzero((cmd[a] != cmd[b]).any(axis=1))
    if idx.size:
        t = idx[0]
        assert k <= t < stop
        np.testing.assert_array_equal(pos[a, :t+1], pos[b, :t+1])
        return int(t-k)
    return None


def replay(base, play, sim, e, row, p, bank, standard):
    """Separate chronological reconstitution from independent single-attempt arms."""
    film = e["r"]
    x = np.repeat(base.fit.baseline(e)[None], len(bank), axis=0)
    recorded, positions = play(p, e, x[:1], standard)
    np.testing.assert_array_equal(recorded[0], e["tape"], err_msg=str(film["seed"]))
    saved = np.array([r["encoder"] for r in row["trace"][16:]]) / STEP
    np.testing.assert_array_equal(np.floor(positions[0]/STEP + .5), saved)
    actual = sim(p, recorded, e["setup"])[0]
    np.testing.assert_allclose(actual[actual[:, 3] > 0, :5], np.array(film["expected"]).reshape(-1, 5),
                               rtol=0., atol=1.e-7)
    k, stop = film["start"], e["stop"]
    opening = None
    if k is not None:
        end = min(k+5, stop, len(saved)-1)
        du = np.diff(recorded[0, k-1:end, 1:4], axis=0)
        enc = saved[k:end+1]
        opening = dict(du=du, enc=enc, mae=errors(bank[:, :24], du, enc))
    moving = play(p, e, x[:-2], bank[:-2])
    fixed = play(p, e, x[-2:], bank[-2:], learning="fixed")
    u, q = (np.vstack(pair) for pair in zip(moving, fixed, strict=True))
    if film["offer"] == 0:
        np.testing.assert_array_equal(u[2], recorded[0])
    if stop < u.shape[1] or k is None:
        base.fit.motor.check_commands(e, u)
    else:
        # CL1684 ends one active film without a stop. No expiry cap on that last write.
        assert abs(u).max() <= 34 and abs(u[:, :, 1:4] - e["origin"]).max() <= 34
        assert abs(np.diff(u, axis=1)).max() <= 8
        assert np.all(abs(np.diff(u[:, k-2:stop, 1:4], n=2, axis=1)) <= e["x"][:, :1])
    shifts = np.stack([sim(base.fit.timing.desynchronize(p, t), u, e["setup"])
                       for t in range(-6, 7)])
    def score(mm):
        return np.stack([base.run.fit.prev.count(h, e["deadline"], mm) for h in shifts])
    n, high = score(45), score(50)
    diff = {f"{a}-{b}": compare_prefix(ROLES.index(a), ROLES.index(b), k, stop, u, q)
            for a, controls in PAIRS.items() for b in controls}
    tail_n = max(0, min(15, u.shape[1] - stop - 1))
    if k is None:
        assert not n.any()
        turns, issued, tail = [np.zeros(len(bank), int)] * 3
    else:
        turns, issued, tail = base.motion.motion(e, q, u)[1:]
    return dict(seed=film["seed"], offer=film["offer"], group=film["group"], start=k, stop=stop,
                hits=n[6], high=high[6], floor=n.min(0), strong=high.min(0), phases=n, high_phases=high,
                tail=tail, tail_n=tail_n, turns=turns, issued=issued, pitch=u[:, :, 1:4].astype(int),
                opening=opening, divergence=diff)


def streams(base, files):
    cache = base.films.film.CACHE
    raw, latest, margin = [json.loads(gzip.decompress(p.read_bytes()))
                           for p in (cache, base.films.CACHE, MARGIN)]
    files.extend([cache, base.films.CACHE, MARGIN])
    for data in (raw, latest, margin):
        assert base.src.pins(list(map(Path, data["pins"]))) == data["pins"]
    for panel in PANELS:
        if panel <= 1684:
            key = "shared" if panel == 1680 else "replica"
            films = raw["panels"][key]
            paths = [base.films.film.PANELS[key].ROOT / f"tree-{g}.json.gz" for g in range(4)]
        elif panel == 1693:
            films = latest["rows"]
            paths = [base.films.sim.path(g, "erase") for g in range(4)]
        else:
            name = "cl1726_adaptive_level" if panel == 1726 else "cl1737_timing_transfer"
            films = [r["prior"]["film"] for r in margin["rows"]["1736" if panel == 1726 else "1737"]]
            paths = [ROOT.parent / name / f"prior-{g}.json.gz" for g in range(4)]
        assert len(films) == 24
        files.extend(paths)
        for g, path in enumerate(paths):
            releases = json.loads(gzip.decompress(path.read_bytes()))
            assert len(releases) == 7
            for j, row in enumerate(releases[:-1]):
                film = films[6*g+j]
                assert (film["seed"], film["group"], film["offer"]) == (row["seed"], g, j)
                other = films[6*((g+1) % 4)+j]
                yield panel, film, row, np.array(other["params"])


def generate():
    from . import ready_from_table as base, body_diversity as source, stroke_order
    from . import pair_leverage

    protocol = ROOT / "PROTOCOL.md"
    assert sha256(protocol.read_bytes()).hexdigest() == LOCK
    population = base.ROOT / "results.json.gz"
    files = [Path(__file__), protocol, MARGIN, population, base.fit.FIT, base.table.table.TEST,
             *base.run.sources(), *(Path(m.__file__) for m in (
                 base, base.previous, base.fit, base.fit.timing, base.fit.motor, base.fit.prior,
                 base.films, base.films.film, base.table.study, base.table.phase, base.table.table,
                 base.table.table.windows, base.table.table.motor, base.motion, pair_leverage,
                 source, source.source, stroke_order))]
    prior_data = json.loads(base.run.brake.response.PRIOR.read_bytes())
    priors = []
    for name in ("cold", "narrow", "broad"):
        state = source.prior(prior_data, name)
        priors.append(np.r_[state["mean"], np.asarray(state["P"]).ravel()])
    assert prior_data["broad"]["count"] == prior_data["narrow"]["count"]
    np.testing.assert_array_equal(priors[2], base.run.start(1)[0])
    table = base.table.table
    games, missing = table.requests(table.TEST)
    reference = json.loads(gzip.decompress(population.read_bytes()))
    constants = (np.array(reference["mean"]), np.array(reference["covariance"]))
    practice = [[(n, pid, stroke_order.paired(t)[0]) for n, pid, t in game] for game in games[::2]]
    w = np.array(json.loads(base.run.BASE.read_bytes())["models"]["free"]["w"])
    rows = []
    with base.fit.runtime() as (play, sim):
        for panel, film, row, other in streams(base, files):
            g = film["group"]
            if film["offer"] == 0:
                standard = base.run.start(1)
            p = np.array(film["params"])
            e = base.films.film.example(film, row, "recent", w)
            e.update(p=[p], setup=base.fit.law.calibration("constant", p[109], 2., 0.))
            u, q = ready(row)
            same = base.table.study.table_receipts(p, practice[g])
            wrong = base.table.study.table_receipts(other, practice[g])
            probe = base.table.study.table_receipts(p, games[2*g+1])
            start = initialize(base, priors, constants, u, q, same, wrong)
            bank = start.copy()
            result = replay(base, play, sim, e, row, p, bank, standard)
            np.testing.assert_array_equal(bank[-2:], start[-2:])
            before, after = [np.array(base.previous.predict(m, probe))[:, 0] for m in (start, bank)]
            rows.append(dict(panel=panel, ready_u=u, ready_q=q, same=same, wrong=wrong,
                             probe=probe, initial=start[:, :24], final=bank[:, :24], before=before,
                             after=after, **result))
            if len(rows) % 24 == 0:
                print(panel, len(rows), flush=True)
    assert len(rows) == 120
    return dict(roles=ROLES, missing=missing, rows=rows, pins=base.src.pins(files))


def summarize(rows):
    """The common opening is scored once per started release, without exposure weighting."""
    openings = [np.asarray(r["opening"]["mae"]) for r in rows if r["opening"] is not None]
    first = np.mean([v[:, 0] for v in openings], axis=0)
    early = np.mean([v.mean(axis=1) for v in openings], axis=0)
    before, after = [np.array([r[key] for r in rows]) for key in ("before", "after")]
    fields = {key: np.array([r[key] for r in rows])
              for key in ("hits", "high", "floor", "strong", "turns", "issued")}
    tail = np.array([r["tail"] for r in rows if r["tail_n"]])
    scores, comparisons = {}, {}
    for j, role in enumerate(ROLES):
        y = fields["hits"][:, j]
        scores[role] = dict(first=first[j], early=early[j], before=before[:, j].mean(),
                            after=after[:, j].mean(), tail=tail[:, j].max(),
                            worse=(after[:, j] > before[:, j] + 1e-9).sum(),
                            reach=[(y >= n).sum() for n in (1, 2, 3, 4, 8)],
                            median=np.median(y), **{k: v[:, j].sum() for k, v in fields.items()})
    for a, controls in PAIRS.items():
        i = ROLES.index(a)
        for b in controls:
            j, key = ROLES.index(b), f"{a}-{b}"
            y, ref = fields["hits"][:, i], fields["hits"][:, j]
            d = y-ref
            diffs = [r["divergence"][key] for r in rows if r["divergence"][key] is not None]
            if any(r["divergence"][key] is None and delta != 0 for r, delta in zip(rows, d, strict=True)):
                raise ValueError("Matched commands must give matched grades")
            comparisons[key] = dict(
                reduction=1.-early[i]/early[j], changed=len(diffs), first_changed=diffs.count(0),
                gained=d.clip(min=0).sum(), lost=(-d).clip(min=0).sum(),
                new=((y > 0) & (ref == 0)).sum(), displaced=((y == 0) & (ref > 0)).sum(),
                gains=[r["seed"] for r, delta in zip(rows, d, strict=True) if delta > 0],
                losses=[r["seed"] for r, delta in zip(rows, d, strict=True) if delta < 0])
    return dict(n=len(rows), starts=len(openings), scores=scores, comparisons=comparisons)


def report(rows):
    out = {}
    for name, sample in (("first", [r for r in rows if r["offer"] == 0]), ("all", rows)):
        item = summarize(sample)
        item["panels"] = {str(p): summarize([r for r in sample if r["panel"] == p]) for p in PANELS}
        item["recent"] = summarize([r for r in sample if r["panel"] in PANELS[-2:]])
        item["omitted"] = {f"{p}-{g}": summarize([r for r in sample
                           if (r["panel"], r["group"]) != (p, g)]) for p in PANELS for g in range(4)}
        out[name] = item
    return out


def main():
    data = generate()
    data.update(report(data["rows"]))
    payload = json.dumps(data, default=lambda x: x.tolist(), allow_nan=False,
                         separators=(",", ":")).encode()
    with (ROOT / "results.json.gz").open("xb") as f:
        f.write(gzip.compress(payload, mtime=0))
    for name in ("first", "all"):
        for key, row in data[name]["scores"].items():
            print(name, key, round(row["early"], 4), row["hits"], row["strong"])


if __name__ == "__main__":
    main()

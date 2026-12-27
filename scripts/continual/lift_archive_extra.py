"""CL1759. Disjoint historical offers and fresh response assignments."""
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import lift_archive_films as films
from .lift_archive_films import fit, rule, screen

OUT = fit.ROOT/"extra.json.gz"


def stats(rows):
    with patch.object(screen, "ROLES", rule.ROLES):
        return screen.totals(rows)


def examples(study, assignment, files, constants, data):
    base = study.base
    rng = np.random.default_rng(175902)
    w = np.array(json.loads(base.run.BASE.read_bytes())["models"]["free"]["w"])
    cache = {}
    for archive in data:
        path, f = archive["path"], archive["film"]
        if path not in cache:
            cache[path] = screen.read(Path(path))
        row = cache[path][f["offer"]]
        assert row["seed"] == f["seed"]
        e = base.films.film.example(f, row, "recent", w)
        p = np.asarray(f["params"])
        e.update(setup=base.fit.law.calibration("constant", p[109], 2., 0.))
        x = base.fit.baseline(e)
        initial = study.source.state(row, "table", None, constants)
        yield "original", archive["panel"], e, p, x, initial
        for condition in ("fast", "slow"):
            alt = p.copy()
            arm = alt[31:58].reshape(3, 9)
            arm[:] = assignment.shape(rng, condition == "slow")*arm[:, -1:]
            u, q = base.evidence(alt, row, False)
            np.testing.assert_array_equal(u[:-1], study.ref.ready(row)[0])
            state = base.initial(u[:-1], q[:-1], constants)[4]
            yield condition, archive["panel"], e, alt, x, state


def check_history(base, play, sim, standard, e, p, x):
    original, _ = play(p, e, x[None], standard)
    np.testing.assert_array_equal(original[0], e["tape"])
    observed = sim(p, original, e["setup"])[0]
    expected = np.array(e["r"]["expected"]).reshape(-1, 5)
    np.testing.assert_allclose(observed[observed[:, 3] > 0, :5], expected, atol=1.e-7, rtol=0)
    return [int(base.run.fit.prev.count(observed[None], e["deadline"], mm)[0])
            for mm in (45, 50)]


def trial(study, play, sim, e, p, x, state, gains):
    base = study.base
    bank = np.repeat(state[None], len(rule.ROLES), axis=0)
    w = rule.policies(state, gains)
    z = fit.rates(x, w)
    live = play(p, e, z[:4], bank[:4])
    fixed = play(p, e, z[4:], bank[4:], learning="fixed")
    u, q = (np.concatenate(pair) for pair in zip(live, fixed, strict=True))
    np.testing.assert_array_equal(bank[4:], np.repeat(state[None], 2, axis=0))
    fast = rule.ready_speed(state) > rule.CENTER
    np.testing.assert_array_equal(u[[1, 2]], u[[3, 0] if fast else [0, 3]])
    fit.check(base, e, u)
    grades = fit.grades(base, sim, p, e, u, range(-6, 7))
    k, end = e["r"]["start"], e["stop"]
    m = []
    for i, tape in enumerate(u):
        np.testing.assert_allclose(base.run.audit.archive.measured(p, tape)[:-1, 1:4], q[i],
                                   atol=1e-8, rtol=0)
        m.append(None if k is None else base.run.audit.motion(p, tape, k, end))
        if m[-1] and end == len(tape):
            m[-1]["hold_deg"] = None
    return dict(seed=e["r"]["seed"], group=e["r"]["group"], offer=e["r"]["offer"],
                active=k is not None, stopped=end < len(e["tape"]), speed=rule.ready_speed(state),
                fast=fast, response=p[31:58], key=fit.key(state), indices=list(range(len(rule.ROLES))),
                first=[study.ref.compare_prefix(i, 0, k, end, u, q) for i in range(len(u))],
                pitch=u[:, :, 1:4].astype(int), phases=grades, motion=m)


def main():
    from . import strike_lookup as study, delay_readout as assignment
    base = study.base
    cpu = base.run.audit.archive.cpu_time
    assert sha256(Path(rule.__file__).read_bytes()).hexdigest() == films.LOCK
    gains = rule.load()
    raw = screen.read(films.OUT)
    assert base.src.pins(list(map(Path, raw["pins"]))) == raw["pins"]
    files = [Path(__file__), Path(rule.__file__), Path(fit.__file__), Path(films.__file__),
             Path(screen.__file__), Path(assignment.__file__), films.OUT, fit.FIT,
             study.source.TRAIN, base.fit.FIT, *base.run.sources(), *map(Path, raw["pins"]),
             *(Path(m.__file__) for m in (study, study.ref, study.source, base, base.fit,
               base.fit.timing, base.fit.prior, base.fit.motor, base.films, base.films.film))]
    rows = []
    with base.fit.runtime() as (play, sim):
        for cond, panel, e, p, x, state in examples(study, assignment, files, study.source.learned(),
                                                   raw["rows"]):
            original = None
            if cond == "original":
                if e["r"]["offer"] == 0:
                    standard = base.run.start(1)
                original = check_history(base, play, sim, standard, e, p, x)
            record = trial(study, play, sim, e, p, x, state, gains)
            rows.append(dict(panel=panel, condition=cond, historical=original, **record))
    splits = {s: [r for r in rows if r["condition"] == s] for s in ("original", "fast", "slow")}
    splits["paired"] = splits["fast"]+splits["slow"]
    assert all(len(splits[k]) == 48 for k in ("original", "fast", "slow"))
    assert [sum(r["historical"][0] for r in splits["original"] if r["panel"] == p)
            for p in (1705, 1709)] == [40, 27]
    summary = {}
    for name, subset in splits.items():
        parts = dict(all=subset, first=[r for r in subset if not r["offer"]],
                     later=[r for r in subset if r["offer"]])
        parts.update({str(k): [r for r in subset if r["panel"] == k] for k in (1705, 1709)})
        summary[name] = {k: stats(part) for k, part in parts.items()}
    fit.write(OUT, dict(rows=rows, roles=rule.ROLES, stats=summary,
                        pins=base.src.pins(files), cpu=cpu()))
    print(cpu())


if __name__ == "__main__":
    main()

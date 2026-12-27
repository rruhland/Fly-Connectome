"""CL1758. Verify the active histories, then reconstruct each launch for grading."""
from hashlib import sha256
import gzip
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from . import shape_trial as trial, shape_reference as refs
from . import prior_challenge as films, table_observer_score as audit
from . import readiness_margin as replay
from .shape_trial import ROOT, run, train


ALL = (*trial.MODES, *refs.MODES)


def incoming(row, constants):
    """Independent reconstitution of each public state from the common preparation."""
    u, q = films.primary.ready(row)
    naive = trial.previous.source.prior({}, "cold")
    raw = np.stack((np.r_[naive["mean"], np.array(naive["P"]).ravel()], run.start(1)[0]))
    states = audit.parts.initialize(train, u, q, raw, constants[1])
    # With the first tap constrained, fit the remaining seven coefficients only.
    x, y = films.primary.design(u, q)
    channels = np.flatnonzero(np.arange(24) % 8 != 0)
    a = x[:, channels]
    penalty = 7. / (32 * run.STEP**2)
    boundary = raw[0].copy()
    boundary[channels] += np.linalg.solve(a.T@a + penalty*np.eye(21), a.T@(y-x@raw[0, :24]))
    bank = dict(cold=states[0], shape=states[4], boundary=boundary, frozen=states[4],
                prior=raw[1], table=states[15])
    for name in ALL:
        reference = (refs if name in refs.MODES else trial).state(row, name)
        np.testing.assert_allclose(bank[name], reference, atol=1.e-12, rtol=0)
    return bank


def verify(i, name, files, constants):
    g = i % 4
    f = ROOT / f"cost-{name}-{i}.json"
    path = trial.path(i, name)
    rec = json.loads(f.read_bytes())
    assert audit.src.pins(list(map(Path, rec["pins"]))) == rec["pins"]
    original, = audit.read(path)
    assert original["seed"] == trial.FIRST+i and original["offer"] == 0
    assert original["angle"] == trial.profile(i)[0]
    assert original["level"] == trial.profile(i)[4]
    assert [len(e) for e in (original["warm"], original["idle"], original["prefix"]["prep"],
                             original["trace"])] == [1, 10, 60, 75]
    bank = incoming(original, constants)
    proof = audit.verify([original], name, bank[name])
    clock_path = audit.roster.ROOT/f"cost-flex-{g}.json"
    files.extend([f, path, clock_path])
    clock = json.loads(clock_path.read_bytes())["receipts"][0]
    with trial.config(i):
        with (audit.sim.config(), audit.sim.active.config(), audit.roster.config(),
              patch.object(audit.baseline, "OFFERS", [0])):
            frames, = rec["receipts"]
            audit.old.check_age(frames, clock, trial.profile(i)[3])
            audit.stop.timing.verify(original, frames, audit.gap.clock(g))
            proof["removed"] = audit.baseline.masks([original], rec["log"], g)
        with patch.object(audit.audit, "REPLAY", audit.check.replay_script(g)):
            proof["actuator"] = audit.audit.receipts([original], audit.roster.alternate(g))
            end, = audit.stop.settle([original], audit.roster.alternate(g))
    proof["vision"] = audit.check.validate(original, True)
    return original, proof, end, bank


def mechanical(i, common, constants):
    # CL1752 uses the table film to reconstruct the common start. Here use cold.
    source = SimpleNamespace(condition=lambda j, _, log: trial.condition(j, "cold", log),
                             curves=trial.curves)
    return films.mechanical_start(source, replay, constants, i, common)


def reissue(row, p, film, play, weights, bank):
    e = train.films.film.example(film, row, "recent", weights)
    x = np.repeat(train.fit.baseline(e)[None], len(bank), axis=0)
    u, q = play(p, e, x, np.stack(list(bank.values())))
    if "frozen" in bank:
        k = list(bank).index("frozen")
        u[k:k+1], q[k:k+1] = play(p, e, x[k:k+1], bank["frozen"][None].copy(), learning="fixed")
    owner = list(bank).index(film["player"])
    np.testing.assert_array_equal(u[owner], e["tape"])
    np.testing.assert_allclose(q[owner], np.array([t["measured"][1:4] for t in row["trace"][16:]]),
                               atol=1.e-8, rtol=0)
    if film["start"] is None or film["stop"] < len(e["tape"]):
        train.fit.motor.check_commands(e, u)
    else:
        # CL1745. An active final command has no stop-to-hold limit.
        assert abs(u).max() <= 34 and abs(u[:, :, 1:4]-e["origin"]).max() <= 34
        assert abs(np.diff(u, axis=1)).max() <= 8
        acc = np.diff(u[:, film["start"]-2:, 1:4], n=2, axis=1)
        assert np.all(abs(acc) <= e["x"][:, :1])
    return u


def phases(p, u, end, simulate):
    """Per-film timing shifts. No new visual evidence is generated at a shift."""
    setup = train.fit.law.calibration("constant", p[109], 2., 0.)
    n = []
    for k in range(-6, 7):
        h = simulate(train.fit.timing.desynchronize(p, k), u, setup)
        if not k:
            actual = h.copy()
        n.append([run.fit.prev.count(h, end, mm) for mm in (45, 50)])
    return actual, np.array(n).transpose(2, 1, 0)


def active(i, names, weights, constants, mechanics, play, simulate, files):
    rows, receipts, ends = {}, {}, {}
    for name in names:
        rows[name], receipts[name], ends[name], bank = verify(i, name, files, constants)
    common = rows["cold"]
    for r in rows.values():
        for key in ("prefix", "warm", "idle", "cue", "sign", "level", "angle", "release_z"):
            assert common[key] == r[key]
        for t, v in zip(common["trace"][:17], r["trace"][:17], strict=True):
            for key in ("issued", "encoder", "measured", "obs"):
                assert t[key] == v[key]
    p = mechanical(i, common, mechanics)
    forecast = audit.forecast(common, bank)
    shared = set.intersection(*(audit.audit.interval(r) for r in rows.values()))
    item = dict(index=i, seed=common["seed"], level=common["level"], proof=receipts,
                initial={k: b[:24] for k, b in bank.items()}, forecast=forecast,
                common=len(shared), actual={})
    for name, r in rows.items():
        f = films.film(i, p, r, name, replay.sim)
        launched = bank if name == "cold" else {name: bank[name]}
        u = reissue(r, p, f, play, weights, launched)
        h, n = phases(p, u, (p[107]+f["stop"])/30, simulate)
        np.testing.assert_allclose(h[0, h[0, :, 3] > 0, :5],
                                   np.array(f["expected"]).reshape(-1, 5), atol=1.e-7, rtol=0)
        if name == "cold":
            item["fixed_images"] = {m: dict(pitch=v[:, 1:4].astype(int), phases=a)
                                     for m, v, a in zip(launched, u, n, strict=True)}
        for j, mm in enumerate((45, 50)):
            assert audit.check.count(r, mm) == n[0, j, 6]
        act = audit.audit.interval(r)
        change = audit.check.check.difference(rows["shape"], r, True)
        start = min(act)-15 if act else None
        if change is not None:
            assert start is not None and change >= start
        item["actual"][name] = dict(
            hits=n[0, 0, 6], high=n[0, 1, 6], floor=n[0, 0].min(), strong=n[0, 1].min(),
            phases=n[0], film=f, first_change=None if change is None else change-start,
            length=len(act), motion=audit.audit.movement(r, shared),
            full=audit.audit.movement(r, act), end=ends[name])
    return item


def sources():
    return [ROOT / "PROTOCOL.md", ROOT / "REFERENCES.md", ROOT / "generation.sha256",
            ROOT / "references.sha256", Path(__file__), *trial.sources(), *run.sources(),
            replay.JS, replay.sim.CPP, replay.sim.FIT, replay.fork.CONTACT, replay.sim.base.SCRIPT,
            *(Path(m.__file__) for m in (trial, refs, films, films.primary, audit, audit.parts, audit.study,
               audit.check, audit.study.practice, audit.check.check, audit.check.job.law, audit.old,
               audit.stop, audit.stop.timing, audit.gap, audit.baseline, audit.audit, audit.audit.motion,
               audit.roster, replay, replay.sim, replay.sim.base, replay.sim.reach, train.films.film,
               train.fit, train.fit.motor, train.fit.prior, train.fit.timing))]


def main():
    for tag in ("generation", "references"):
        for line in (ROOT / f"{tag}.sha256").read_text().splitlines():
            digest, filename = line.split()
            assert sha256(Path(filename).read_bytes()).hexdigest() == digest
    files = sources()
    constants = trial.previous.learned()
    weights = np.array(json.loads(run.BASE.read_bytes())["models"]["free"]["w"])
    mechanics = replay.sim.constants()
    names = [k for k in ALL if trial.path(0, k).exists()]
    assert all(k in names for k in trial.MODES)
    attempts, controls = [], []
    values = audit.check.check.past.values
    files.append(Path(values.__file__))
    model = values.model(files)
    with patch.object(values, "model", lambda _: model), train.fit.runtime() as (play, simulate):
        for i in range(12):
            item = active(i, names, weights, constants, mechanics, play, simulate, files)
            attempts.append(item)
            print(i, [item["actual"][m]["hits"] for m in names], trial.base.gap.job.base.cpu(), flush=True)
        for i in (12, 13):
            row, proof, end, bank = verify(i, "shape", files, constants)
            assert row["level"] is None
            controls.append(dict(seed=row["seed"], proof=proof, started=any(t["started"] for t in row["trace"])))
    payload = dict(pins=audit.src.pins(files), names=names, attempts=attempts, holds=controls)
    encoded = json.dumps(payload, allow_nan=False, default=lambda x: x.tolist(), separators=(",", ":"))
    with (ROOT/"results.json.gz").open("xb") as f:
        f.write(gzip.compress(encoded.encode(), mtime=0))


if __name__ == "__main__":
    main()

"""CL1745 follow-up. Delete independent ingredients under CL1704 conditioning."""
from hashlib import sha256
from itertools import product
import gzip
import json
from pathlib import Path

import numpy as np

from . import ready_credit as main


ROOT = main.ROOT
LOCK = "baab7ea4e412653ff3e24a713d42e3967c5613e06cf86f940166e1402462318a"
PRIMARY = "08e3c0a7fe33ebe35273c13a1e8a62fc273386f67a1b13e7b9f3b610bfc6ceed"
BITS = tuple(product((0, 1), repeat=4))
ROLES = tuple("".join(map(str, bits)) for bits in BITS)
COMPARE = ("0000", "0111", "1011", "1101", "1110", "0010")


def initialize(base, u, q, raw, collection):
    """Bit order is mean, within-axis shape, Ready scale, active covariance."""
    cov = raw[:, 24:].reshape(2, 24, 24)
    local = np.stack([cov[:, k:k+8, k:k+8] for k in (0, 8, 16)], axis=1)
    norms = np.trace(local, axis1=2, axis2=3)
    trace = [norms[0] * main.STEP**2, np.trace(collection, axis1=1, axis2=2)]
    states = []
    for mean, shape, scale, active in BITS:
        variance = local[shape] * (trace[scale]/norms[shape])[:, None, None]
        w = base.condition(u, q, raw[mean, :24].reshape(3, 8), variance)
        states.append(np.r_[w.ravel(), raw[active, 24:]])
    return np.stack(states)


def one(base, play, sim, row, e, p, stored, raw, collection):
    assert stored["seed"] == row["seed"]
    u, q = main.ready(row)
    bank = initialize(base, u, q, raw, collection)
    generic = main.ROLES.index("generic")
    np.testing.assert_array_equal(bank[-1, :24], stored["initial"][generic])
    x = np.repeat(base.fit.baseline(e)[None], len(bank), axis=0)
    start, stop = stored["start"], stored["stop"]
    initial = bank[:, :24].copy()
    cmd, pos = play(p, e, x, bank)
    np.testing.assert_array_equal(cmd[-1, :, 1:4], stored["pitch"][generic])
    if start is None or stop < len(e["tape"]):
        base.fit.motor.check_commands(e, cmd)
    else:
        assert abs(cmd).max() <= 34 and abs(cmd[:, :, 1:4] - e["origin"]).max() <= 34
        assert abs(np.diff(cmd, axis=1)).max() <= 8
        assert np.all(abs(np.diff(cmd[:, start-2:stop, 1:4], n=2, axis=1)) <= e["x"][:, :1])
    mae = None
    if start is None:
        measures = [np.zeros(len(bank), int)]*3
    else:
        opening = stored["opening"]
        mae = main.errors(initial, opening["du"], opening["enc"])
        measures = base.motion.motion(e, pos, cmd)[1:]
    turn, issued, tail = measures
    results = []
    for t in range(-6, 7):
        h = sim(base.fit.timing.desynchronize(p, t), cmd, e["setup"])
        results.append([base.run.fit.prev.count(h, e["deadline"], mm) for mm in (45, 50)])
    n, hi = np.array(results).transpose(1, 0, 2)
    for key, values in (("phases", n), ("high_phases", hi)):
        np.testing.assert_array_equal(values[:, -1], np.array(stored[key])[:, generic])
    changed = [main.compare_prefix(-1, i, start, stop, cmd, pos) for i in range(len(bank))]
    return dict(seed=row["seed"], panel=stored["panel"], group=stored["group"], offer=stored["offer"],
                initial=initial, final=bank[:, :24], mae=mae, pitch=cmd[:, :, 1:4].astype(int),
                hits=n[6], high=hi[6], floor=n.min(0), strong=hi.min(0), phases=n, high_phases=hi,
                turns=turn, issued=issued, tail=tail, changed=changed,
                before=np.array(base.previous.predict(initial, stored["probe"]))[:, 0],
                after=np.array(base.previous.predict(bank, stored["probe"]))[:, 0])


def stats(rows):
    mae = np.mean([np.mean(r["mae"], axis=1) for r in rows if r["mae"] is not None], axis=0)
    hits = np.array([r["hits"] for r in rows])
    change = hits[:, -1:] - hits
    return dict(early=mae, gained=change.clip(min=0).sum(0), lost=(-change).clip(min=0).sum(0),
                displaced=((hits[:, -1:] == 0) & (hits > 0)).sum(0),
                **{k: np.sum([r[k] for r in rows], axis=0)
                   for k in ("hits", "high", "floor", "strong", "turns", "issued")})


def summarize(rows):
    full = stats(rows)
    recent = stats([r for r in rows if r["panel"] in main.PANELS[-2:]])
    omitted = [stats([r for r in rows if (r["panel"], r["group"]) != (p, g)])
               for p in main.PANELS for g in range(4)]
    return dict(**full, recent=recent, min_gain=np.min([x["hits"][-1]-x["hits"] for x in omitted], 0),
                min_reduction=np.min([1.-x["early"][-1]/x["early"] for x in omitted], 0))


def generate():
    from . import ready_from_table as base, body_diversity as source

    primary = ROOT / "results.json.gz"
    protocol = ROOT / "EXTENSION.md"
    assert sha256(primary.read_bytes()).hexdigest() == PRIMARY
    assert sha256(protocol.read_bytes()).hexdigest() == LOCK
    old = json.loads(gzip.decompress(primary.read_bytes()))
    files = list(map(Path, old["pins"]))
    assert base.src.pins(files) == old["pins"]
    files.extend([primary, protocol, Path(__file__)])
    priors = json.loads(base.run.brake.response.PRIOR.read_bytes())
    cold = source.prior(priors, "cold")
    raw = np.stack([np.r_[cold["mean"], np.array(cold["P"]).ravel()], base.run.start(1)[0]])
    collection = np.array(json.loads(gzip.decompress((base.ROOT/"results.json.gz").read_bytes()))["covariance"])
    w = np.array(json.loads(base.run.BASE.read_bytes())["models"]["free"]["w"])
    rows = []
    with base.fit.runtime() as (play, sim):
        for (_, film, row, _), stored in zip(main.streams(base, files), old["rows"], strict=True):
            p = np.array(film["params"])
            e = base.films.film.example(film, row, "recent", w)
            e.update(p=[p], setup=base.fit.law.calibration("constant", p[109], 2., 0.))
            rows.append(one(base, play, sim, row, e, p, stored, raw, collection))
    result = dict(roles=ROLES, rows=rows, first=summarize([r for r in rows if not r["offer"]]),
                  all=summarize(rows), pins=base.src.pins(files))
    payload = json.dumps(result, default=lambda x: x.tolist(), allow_nan=False,
                         separators=(",", ":")).encode()
    with (ROOT / "parts.json.gz").open("xb") as f:
        f.write(gzip.compress(payload, mtime=0))
    for role in (*COMPARE, "1111"):
        j = ROLES.index(role)
        print(role, *(round(result[k][s][j], 4) for k in ("first", "all") for s in ("early", "hits")))


if __name__ == "__main__":
    generate()

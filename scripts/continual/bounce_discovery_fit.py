"""CL1812. Offline award-only search. The player is independent of this simulator."""
import gzip
import json
from pathlib import Path

import numpy as np

from . import bounce_discovery as motor
from . import cycle_feedback_data as data

ROOT = Path("artifacts/cl1812_bounce_discovery")
PROTOCOL = "77a927f5ba9e5a0464af63dc6607432418440151bd932af7bffe481d06defce3"


def inputs():
    path = ROOT / "PROTOCOL.md"
    assert data.sha256(path.read_bytes()).hexdigest() == PROTOCOL
    return data.inputs() | {path, Path(motor.__file__), Path(__file__), Path(data.__file__)}


def save(name, files, **content):
    out = dict(**content, cpu=data.cpu(), pins=data.pins(files))
    raw = json.dumps(out, allow_nan=False, default=lambda v: v.tolist()).encode()
    with (ROOT / name).open("xb") as f:
        f.write(gzip.compress(raw, mtime=0) if name.endswith(".gz") else raw + b"\n")


def entry(e, detail):
    switch, clock = motor.clock(e["frames"])
    if switch is None:
        return None, None, None
    start = e["r"]["start"]
    j = start + switch
    w = motor.response(e["state"], e["tape"][start-1:j, 1:4], detail[start:j+1, 6:9])
    np.testing.assert_allclose(w[:, :3].sum(1), detail[j, 3:6], rtol=0., atol=1e-9)
    return switch, clock, w


def award(contacts, end):
    """Compare consecutive awards to ordinary. Raw impact state never reaches a player."""
    n = np.stack([data.engine.run.fit.prev.count(h, end, 45) for h in contacts])
    high = np.stack([data.engine.run.fit.prev.count(h, end, 50) for h in contacts])
    rises = data.motor.heights(contacts, end)
    value = .6*n + .25*high + .35*rises + .55*(n >= 1) + .5*np.maximum(n-2, 0)
    diff = value - value[:, :1]
    paired = .36*diff[0] + .24*diff.mean(0) + .40*(value.min(0)-value[:, 0].min())
    return paired + np.minimum(0., paired), n[0], n.min(0)


def evaluate(batch, weights, play, sim):
    values = []
    for e, switch, basis in batch:
        p, = e["p"]
        x = motor.controls(e["x0"], switch, basis, weights)
        x[0] = e["x0"]
        u, q = play(p, e, x, np.repeat(e["state"][None], len(weights), axis=0))
        data.common.validate(e, u)
        np.testing.assert_array_equal(u[0], e["tape"])
        contacts = np.stack([sim(law, u, e["setup"]) for law in e["times"]])
        gain, n, floor = award(contacts, e["deadline"])
        cost, measured, issued, _ = data.common.base.motion.motion(e, q, u)
        values.append(np.stack([gain-.65*(cost-cost[0]), n, floor, measured, issued]))
    result = np.sum(values, axis=0)
    result[0] -= .001 * len(batch) * np.mean(weights**2, axis=1)
    return result


def search(rows, generic, play, sim):
    batch = [(e, j, motor.design(c, w if generic is None else generic)) for e, j, c, w in rows]
    rng = np.random.default_rng(181201)
    best = mean = np.zeros(motor.N)
    scale = np.array([1., 3., 3., 4., 4., 2., 2., 1., 2., 1., 1., 1., .8, .8, .8])
    sigma = scale
    log = []
    for epoch in range(48):
        noise = rng.normal(size=(24, motor.N)) * sigma
        weights = np.vstack([np.zeros(motor.N), best, mean, mean+noise, mean-noise]).clip(-16., 16.)
        result = evaluate(batch, weights, play, sim)
        rank = np.argsort(-result[0, 1:], kind="stable") + 1
        elite = weights[rank[:8]]
        best = elite[0]
        mean = .25 * mean + .75 * elite.mean(0)
        sigma = np.maximum(.055*scale, .55*sigma + .45*elite.std(0))
        log.append(dict(epoch=epoch+1, ordinary=result[:, 0], best=result[:, rank[0]], cpu=data.cpu()))
        if epoch % 5 == 0 or epoch == 47:
            print("individual" if generic is None else "average", log[-1], flush=True)
    return dict(weights=best, log=log)


def main():
    files = inputs()
    batch, records = [], []
    with data.engine.runtime() as (play, sim):
        for key in data.FIRST:
            for f, row, _ in data.examples(key, files):
                e = data.prepare(key, f, row)
                detail = data.verify(e, row, play, sim)
                j, c, w = entry(e, detail)
                records.append(dict(seed=row["seed"], panel=key, switch=j, impulse=w))
                if j is not None:
                    p, = e["p"]
                    e["times"] = [data.fit.timing.desynchronize(p, k) for k in (0, -6, 6)]
                    batch.append((e, j, c, w))
        assert len(records) == 80
        print("Practice", len(batch), data.cpu(), flush=True)
        generic = np.mean([w for _, _, _, w in batch], axis=0)
        individual = search(batch, None, play, sim)
        average = search(batch, generic, play, sim)
    save("fit.json", files, individual=individual, average=average, generic=generic, records=records)


if __name__ == "__main__":
    main()

"""CL1818. Offline award and motion learning on CL1812 practice histories."""
from pathlib import Path
import json
import gzip

import numpy as np

from . import bounce_discovery_fit as old, cycle_reserve_motor as motor
from .bounce_discovery_fit import data, award

ROOT = Path("artifacts/cl1818_cycle_reserve")
DONOR = old.ROOT/"fit.json"
FIT = ROOT/"fit.json"


def save(name, files, **content):
    record = dict(**content, cpu=data.cpu(), pins=data.pins(files))
    raw = json.dumps(record, allow_nan=False, default=lambda v: v.tolist()).encode()
    with (ROOT/name).open("xb") as f:
        f.write(gzip.compress(raw, mtime=0) if name.endswith(".gz") else raw+b"\n")


def evaluate(batch, weights, play, sim):
    values = []
    for e, switch, basis, steer in batch:
        p, = e["p"]
        x = motor.controls(e["x0"], switch, basis, steer, weights)
        x[0] = e["x0"]
        u, q = play(p, e, x, np.repeat(e["state"][None], len(weights), axis=0))
        data.common.validate(e, u)
        np.testing.assert_array_equal(u[0], e["tape"])
        contacts = np.stack([sim(law, u, e["setup"]) for law in e["times"]])
        gain, n, floor = award(contacts, e["deadline"])
        cost, measured, issued, _ = data.common.base.motion.motion(e, q, u)
        j = e["r"]["start"] + switch
        d = np.diff(u[:, j-2:e["stop"], 1:4], axis=1)
        cap = ((abs(np.diff(d, axis=1))>=4) | (abs(d[:, 1:])>=8)).mean(axis=(1, 2))
        cost = 1.6*cost + .25*cap
        values.append(np.stack([gain-cost+cost[0], n, floor, measured, issued, cap]))
    return np.sum(values, axis=0)


def main():
    files = old.inputs() | {ROOT/"PROTOCOL.md", DONOR, Path(old.__file__), Path(__file__), Path(motor.__file__)}
    fit = json.loads(DONOR.read_bytes())
    assert data.pins(map(Path, fit["pins"])) == fit["pins"]
    generic = np.array(fit["generic"])
    batch, records = [], []
    with data.engine.runtime() as (play, sim):
        for key in data.FIRST:
            for f, row, _ in data.examples(key, files):
                e = data.prepare(key, f, row)
                data.verify(e, row, play, sim)
                j, _ = motor.rate.clock(e["frames"])
                records.append(dict(seed=row["seed"], panel=key, switch=j))
                if j is None:
                    continue
                clock, steer = motor.track(e["frames"], j)
                p, = e["p"]
                e["times"] = [data.fit.timing.desynchronize(p, k) for k in (0, -6, 6)]
                batch.append((e, j, motor.rate.design(clock, generic), steer))
        assert len(records) == 80 and len(batch) == 47
        print("Prepared", data.cpu(), flush=True)
        rng = np.random.default_rng(181801)
        best = mean = np.r_[fit["average"]["weights"], .8]
        scale = np.array([.4, 1.2, 1.2, 1., 1., .8, .8, .6, .6, .4, .35, .5, .3, .5, .5, .6])
        sigma = scale
        log = []
        for epoch in range(36):
            noise = rng.normal(size=(20, 16)) * sigma
            weights = np.vstack([best, best, mean, mean+noise, mean-noise]).clip(-16., 16.)
            weights[:, -1] = weights[:, -1].clip(.15, 3.)
            result = evaluate(batch, weights, play, sim)
            rank = np.argsort(-result[0, 1:], kind="stable") + 1
            elite = weights[rank[:6]]
            best = elite[0]
            mean = .25 * mean + .75 * elite.mean(0)
            sigma = np.maximum(.048*scale, .55*sigma + .45*elite.std(0))
            log.append(dict(epoch=epoch+1, ordinary=result[:, 0], best=result[:, rank[0]], cpu=data.cpu()))
            if epoch % 6 == 0 or epoch == 35:
                print(log[-1], flush=True)
    save("fit.json", files, weights=best, log=log, generic=generic, records=records)


if __name__ == "__main__":
    main()

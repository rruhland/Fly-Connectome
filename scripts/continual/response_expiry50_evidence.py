"""CL2050. Recover real public cue timing from earlier completed simulated trajectories."""
import argparse
from contextlib import nullcontext
from pathlib import Path
from time import process_time
from unittest.mock import patch
import numpy as np
from . import response_smooth43_live as old, response_smooth43_report as report
from .response_smooth43_live import live, dev

ROOT = Path("artifacts/cl2050_response_expiry")
COLUMNS = ("enabled", "fresh", "time", "age", "dt", "gap", "speed", "offset")


def observe(log, public_trace):
    array = np.zeros((60, len(COLUMNS)))
    trace = iter(public_trace)
    for k, (obs, req, _) in enumerate(log):
        if not req.enabled:
            continue
        cue = req.cue
        fresh = next(trace) == 0.
        array[k] = [True, fresh, obs.time, obs.time-cue.stamp, cue.dt,
                    cue.height, cue.speed, cue.lateral]
    assert next(trace, None) is None
    return array


def replay(body):
    histories, _ = report.read(body)
    params, theta = old.models()
    records = []
    for x in histories["unconditional"]:
        i, j = x["i"], x["j"]
        key = old.SEED+i
        p = old.launches(key, 8, body)[j]
        law = old.profile(key, body)
        actor = live.prior.player("curve")
        actor.restore(x["before"])
        steering, cues = live.coefficients("side")
        a = old.Session(actor.weights(), steering, actor.estimate().values(), cues=cues)
        a.attach(params, theta, "unconditional")
        a.noise = 0.
        a.vision = live.replay.Optics("paired")
        v = live.Camera(dev.lenses(i, j), a)
        backend = (nullcontext() if law is None else
                   patch.object(live.s, "c", old.delivery.Apparatus(law)))
        with backend:
            row, log, _ = live.s.run(p, a, v, details=True)
        assert a.trace == x["repetition"]
        for k in ("command", "start", "end"):
            assert row[k] == x[k]
        records.append(observe(log, a.trace))
    return np.stack(records).reshape(8, 24, 60, -1).transpose(1, 0, 2, 3)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    start = process_time()
    with patch.object(dev, "STUDY", old.SEED):
        data = np.stack([replay(body) for body in ("test", "desk")])
    path = ROOT/"cues.npy"
    if args.record and not path.exists():
        with path.open("xb") as stream:
            np.save(stream, data)
    np.testing.assert_array_equal(data, np.load(path, allow_pickle=False))
    print("Verified", data.shape, "CPU s", round(process_time()-start, 3))


if __name__ == "__main__":
    main()

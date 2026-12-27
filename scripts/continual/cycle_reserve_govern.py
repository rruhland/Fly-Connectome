"""CL1818. Reuse identical responsive trajectories and rerender every changed motor."""
from contextlib import contextmanager
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np

from . import cycle_reserve_verify as verify
from .cycle_reserve_verify import study, screen, ROOT, fit, data, old, trial

JS = Path(__file__).with_suffix(".cjs")


@contextmanager
def condition():
    with study.config("average"), patch.multiple(trial, JS=JS, MODES=(*study.MODES, "governed")):
        yield


def compare(i, row, p, state, fitted, play):
    e = data.engine.example(i, row, p, "average")
    x = data.fit.baseline(e)
    inputs, switch, _, _ = screen.control(x, e["frames"], "governed", fitted)
    u, q = play(p, e, inputs[None], state[None].copy(), detail=True)
    data.common.validate(e, u)
    j = screen.first(u[0], e["tape"])
    if j is not None:
        assert j >= e["r"]["start"] + switch
    else:
        np.testing.assert_allclose(q[0, :, :3], [t["measured"][1:4] for t in row["trace"][16:]],
                                   rtol=0., atol=1.e-8)
    return j


def one(i, files, constants, fitted, play, sim, pins):
    with condition():
        path = trial.path(i, "average")
        files.extend([path, ROOT/f"cost-average-{i}.json"])
        ref, = old.audit.read(path)
        state = old.audit.initial(ref)["table"]
        p = old.mechanics(i, ref, constants)
        j = compare(i, ref, p, state, fitted, play)
        if j is None:
            return dict(seed=ref["seed"], changed=False, first=None, cpu=0.)
        cost = ROOT/f"cost-governed-{i}.json"
        if not cost.exists():
            trial.generate(i, "governed", pins)
        out, proof, _, initial = old.verify(i, "governed", files)
        np.testing.assert_array_equal(initial, state)
    assert all(ref[k] == out[k] for k in ("warm", "idle", "prefix", "local_body"))
    assert all(a["obs"] == b["obs"] for a, b in zip(ref["trace"][:17+j], out["trace"][:17+j], strict=True))
    slot = verify.reconstruct(i, "governed", out, initial, p, fitted, play, sim)
    base = np.array([t["issued"] for t in ref["trace"][16:]])/screen.motor.rate.STEP
    assert screen.first(slot["issued"], base) == j
    return dict(seed=ref["seed"], changed=True, first=j, cpu=proof["cpu"], slot=slot, proof=proof)


def main():
    files = [*study.inputs(), Path(__file__), JS, ROOT/"GOVERNOR.md", Path(verify.__file__),
             *(Path(m.__file__) for m in (fit, screen, screen.historical, screen.prior, data, data.engine,
                                          verify.shaft_learning))]
    pins = old.src.pins(files)
    fitted = screen.weights()
    constants = old.archive.sim.constants()
    rows = []
    before = sum(fit.json.loads(f.read_bytes())["cpu"] for f in ROOT.glob("cost-governed-*.json"))
    with data.engine.runtime() as (play, sim):
        for i in range(16):
            path = ROOT/f"cost-average-{i}.json"
            due = time.monotonic()+240
            while not (path.exists() and path.read_bytes().endswith(b"\n")):
                if time.monotonic() > due:
                    raise TimeoutError(path)
                time.sleep(1.)
            result = one(i, files, constants, fitted, play, sim, pins)
            rows.append(result)
            print(i, result["first"], data.cpu(), flush=True)
    fit.save("governed.json.gz", files, rows=rows, previous_generation_cpu=before)


if __name__ == "__main__":
    main()

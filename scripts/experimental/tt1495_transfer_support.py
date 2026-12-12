"""Audit the speed range of reused impact data using public histories only."""
from pathlib import Path

import numpy as np

from .tt1069_oriented_return import Oscillator, T
from .tt4_transfer_trial import _read, _write, _hash

ROOT = Path("artifacts/tt1495_transfer_support")
TABLE = Path("artifacts/tt1290_oblique_streaks")
DROPS = (Path("artifacts/tt1146_long_wrist"), Path("artifacts/tt1147_geared_pairs"))


def summarize(x):
    return dict(n=len(x), minimum=float(np.min(x)), median=float(np.median(x)),
                maximum=float(np.max(x)))


def reconstruct(history, before, after):
    # Only the inherited estimator runs. Command limits and goal are unused.
    model = Oscillator(np.ones((3, 6)), np.zeros(3), .12)
    assert model.state() == before
    approach = {}
    for i, (x, q, _) in enumerate(history):
        model.t = i
        model.memory.append(model.arm.pose(np.array(q))[0])
        previous = list(model.h[-9:])
        model.update(None if x is None else np.array(x))
        if model.before is None or len(model.h) != 1:
            continue
        vz, point, j = model.before
        p, v = T.ballistic(previous, model.g)
        assert vz == v[2] and np.array_equal(p, point)
        # The reversal may be noticed after the fitted track crosses the face.
        # Search the preceding two intervals plus the last observed descent.
        g = np.array([0., 0., -model.g])
        for k in range(max(0, j - 2), j + 1):
            t = (k - j) / 60
            pos, vel = p + v * t + .5 * g * t**2, v + g * t
            pose = model.memory[k]
            n = pose[3:]
            if vel @ n > 0:
                n = -n
            # Same plane offset and one-frame crossing interpolation as TT1066.
            a = (pos - pose[:3]) @ n - .026
            b = (pos + vel / 60 - model.memory[k + 1][:3]) @ n - .026
            if a >= 0 >= b and a > b:
                u = (model.memory[k + 1][:3] - pose[:3]) * 60
                dt = a / (a - b) / 60
                approach[j] = float((u - vel - g * dt) @ n)
                break
    assert model.state() == after
    vertical = [float(speed - vin) for _, vin, speed, _, _ in model.hits]
    crossed = [approach[j] for j, *_ in model.hits if j in approach]
    return vertical, crossed


def run():
    source = _read(T.C.MODEL)
    speeds = np.array(source["observations"])[:, 0]
    assert len(speeds) == source["n"]
    state = _read(TABLE / "oblique-start.json")
    assert state["bounce"]["e"] == source["restitution"]
    returns = []
    for k in range(6):
        game = _read(TABLE / f"oblique-{k:02}.json.gz")
        assert [key for key in state if state[key] != game["end"][key]] == ["table"]
        state = game["end"]
        returns.append(game["returns"])
    for view in ("wrist", "hybrid"):
        assert _read(ROOT.parent / "tt1295_coupled_shift" / f"{view}-carry.json.gz")["before"] == state
    rows, all_vertical, all_crossed = [], [], []
    for folder in DROPS:
        for r in _read(folder / "summary.json")["rows"]:
            if r["arm"] != "carry":
                continue
            f = folder / f"carry-{r.get('profile', r.get('i'))}.json.gz"
            assert _hash(f) == r["source"]
            z = _read(f)
            assert z["before"] == state["bounce"]
            v, c = reconstruct(z["history"], z["before"], z["after"])
            rows.append(dict(source=str(f), sha256=r["source"], vertical=summarize(v),
                             crossing=summarize(c)))
            all_vertical.extend(v)
            all_crossed.extend(c)
    report = dict(table_returns=returns, only_changed_field="table", table_mps=summarize(speeds),
                  vertical_mps=summarize(all_vertical), crossing_mps=summarize(all_crossed),
                  crossings_below_table_min=int(np.sum(all_crossed < speeds.min())))
    print(report)
    ROOT.mkdir(exist_ok=True)
    _write(ROOT / "summary.json", dict(report, drops=rows))


if __name__ == "__main__":
    run()

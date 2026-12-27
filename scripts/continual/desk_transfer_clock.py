"""CL1860 follow-up. Retrospective support before fitting and quantization."""
import argparse
import csv
import gzip
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import subprocess
from time import process_time
import warnings

import numpy as np
from scipy.optimize import linprog, OptimizeWarning

from . import desk_transfer_score as main_study

ROOT = main_study.ROOT
TICK = 1000./30.
RANGES = ((.55, 2.3), (.1, 2.5), (.40, .94), (.76, 1.12))


def draw(rng):
    return np.stack([rng.uniform(lo, hi, 3) for lo, hi in RANGES])


def response(params, age):
    """Continuous unit steps at an array of nonnegative ages, in reads."""
    omega, lag, damping, gain = params.T
    t = np.maximum(0., age[None] - lag[:, None, None])*omega[:, None, None]
    d = damping[:, None, None]
    b = np.sqrt(1.-d*d)
    return gain[:, None, None]*(1.-np.exp(-d*t)*(np.cos(b*t)+d*np.sin(b*t)/b))


def recover(old):
    """Reproduce CL1849 table acquisition, including random-path RNG consumption."""
    from . import response_library_sim as sim
    train, _ = sim.requests()
    rng = np.random.default_rng(sim.SEED)
    values = []
    for i in range(sim.COUNT):
        law = draw(rng)
        values.append(law)
        wave = sim.wave(*(a[:, None] for a in law))
        indices = rng.choice(len(train), 8, replace=False)
        np.testing.assert_array_equal(indices, old["ids"][i])
        taps = sim.model.acquire([sim.actuate(train[j][1], wave) for j in indices])
        np.testing.assert_allclose(taps, old["models"]["broad"][i], rtol=0., atol=1.e-12)
        for _ in range(8):
            sim.random_path(rng)
    return np.stack(values), [sim.table.DONOR, Path(sim.table.__file__),
                              Path(sim.table.windows.__file__), Path(sim.table.motor.__file__)]


def times():
    rows = list(csv.DictReader(StringIO(subprocess.check_output(
        ["git", "show", main_study.SOURCE]).decode())))
    clocks = {k: [] for k in ("nominal", "write", "ack")}
    for i in range(51, 59):
        g = [r for r in rows if int(r["id"]) == i][:6]
        reads = np.array([float(r["read_ms"]) for r in g])
        start = reads[:-1]+[sum(float(r[k]) for k in ("sense_ms", "choose_ms", "convert_ms"))
                            for r in g[:-1]]
        ack = start+[float(r["ack_ms"]) for r in g[:-1]]
        if not np.all(ack < reads[1:]):
            raise ValueError("A receipt overlaps the next sample")
        clocks["nominal"].append(np.arange(6)[:, None]-np.arange(5)[None])
        for key, t in (("write", start), ("ack", ack)):
            clocks[key].append((reads[:, None]-t[None])/TICK)
    return clocks


def offsets(residual, response_to_first, allowance):
    """Closest feasible initial command offset for each hypothesis.

    Fit one constant rounding phase per path, with inclusive endpoints.
    Require e_i-e_j - (s_i-s_j) b <= allowance for every ordered pair.
    """
    e, s = np.asarray(residual, float), np.asarray(response_to_first, float)
    if (e.ndim != 2 or s.shape != e.shape or e.shape[1] < 2 or allowance < 0.
            or not np.isfinite(e).all() or not np.isfinite(s).all()):
        raise ValueError("Expected finite paths and nonnegative allowance")
    excess = e[:, :, None]-e[:, None, :]-allowance
    factor = s[:, :, None]-s[:, None, :]
    pos, neg = factor > 1.e-12, factor < -1.e-12
    impossible = ((~(pos | neg)) & (excess > 1.e-9)).any(axis=(1, 2))
    ratio = np.divide(excess, factor, out=np.zeros_like(excess), where=pos | neg)
    lo = np.max(np.where(pos, ratio, -np.inf), axis=(1, 2))
    hi = np.min(np.where(neg, ratio, np.inf), axis=(1, 2))
    b = np.clip(np.zeros_like(lo), lo, hi)
    feasible = ~impossible & (lo <= hi+1.e-8)
    if np.any(np.ptp((e-s*b[:, None])[feasible], axis=1) > allowance+1.e-7):
        raise ArithmeticError("Invalid phase witness")
    return np.where(feasible, b, np.inf)


def explain(e, s, allowance):
    delta = offsets(e, s, allowance)
    i = int(np.argmin(abs(delta)))
    if not np.isfinite(delta[i]):
        return None
    residual = e[i]-delta[i]*s[i]
    return dict(index=i, offset=delta[i], phase=(residual.max()+residual.min())/2,
                width=np.ptp(residual))


def oracle(prediction, truth):
    """Optimal hindsight mixture of complete observed wave paths."""
    n = len(truth)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "Unrecognized options detected.*threads", OptimizeWarning)
        r = linprog(np.r_[-truth, 1.], A_ub=np.c_[prediction, -np.ones(len(prediction))],
                    b_ub=np.zeros(len(prediction)), bounds=[(-1., 1.)]*n+[(None, None)],
                    method="highs-ds", options={"threads": 1})
    if not r.success:
        raise RuntimeError(r.message)
    s = np.clip(r.x[:n], -1., 1.)
    lower = truth@s-np.max(prediction@s)
    p = np.maximum(-r.ineqlin.marginals, 0.)
    p /= p.sum()
    indices = np.flatnonzero(p)
    loss = abs(p@prediction-truth).sum()
    if abs(loss-lower) > 1.e-6:
        raise ArithmeticError("Invalid mixture")
    return dict(mae=loss/n, lower=lower/n, mass=p[indices], indices=indices, witness=s)


def panel(rows, params, clock, with_oracle):
    result = {}
    for j, axis in enumerate(main_study.AXES):
        samples, observed, witnesses = [], [], []
        for tape, age in zip(rows, clock, strict=True):
            u, q = np.array(tape["u"])[:5, j], np.array(tape["q"])[:6, j]
            z = response(params[:, :, j], age)
            position = z@u
            samples.append(np.diff(position, axis=1))
            observed.append(np.diff(q))
            witnesses.append([explain(q-position, z[:, :, 0], r) for r in (1., 2.)])
        statistics = []
        for i in (0, 1):
            v = [np.inf if w[i] is None else abs(w[i]["offset"]) for w in witnesses]
            statistics.append([int((np.asarray(v) <= a).sum()) for a in (1.e-8, 1.+1.e-8, 1.e99)])
        result[axis] = dict(compatible=statistics, witnesses=witnesses)
        if with_oracle:
            result[axis]["best"] = oracle(np.concatenate(samples, axis=1), np.concatenate(observed))
    return result


def run():
    _, _, old, pins, _ = main_study.inputs()
    params, files = recover(old)
    for p in [ROOT/"CLOCK.md", ROOT/"results.json.gz", Path(__file__), *files]:
        p = p.resolve().relative_to(Path.cwd())
        pins[str(p)] = sha256(p.read_bytes()).hexdigest()
    raw = json.loads(gzip.decompress((ROOT/"results.json.gz").read_bytes()))
    data = raw["histories"]
    clocks = times()
    shifted = np.concatenate([params.copy() for _ in range(3)])
    shifted[:, 1] += np.repeat(np.arange(3), len(params))[:, None]
    out = dict(pins=pins, exact={}, synthetic={}, positive=[])
    for bank, v in (("original", params), ("delayed", shifted)):
        out["exact"][bank] = {name: panel(data["desk"][0][10:], v, ages, True)
                              for name, ages in clocks.items()}
        out["synthetic"][bank] = {
            key: [panel(row[10:], v, clocks["nominal"], False) for row in data[key]]
            for key in ("wave", "servo")}
    rng = np.random.default_rng(main_study.SEED)
    for group in data["wave"]:
        trial = panel(group[10:], draw(rng)[None], clocks["nominal"], False)
        assert all(x["compatible"][0][0] == 8 for x in trial.values())
        out["positive"].append(trial)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    out = run()
    for key, banks in out["exact"].items():
        for slot, axes in banks.items():
            print(key, slot, [(a, round(x["best"]["mae"], 3), x["compatible"])
                              for a, x in axes.items()])
        for name, groups in out["synthetic"][key].items():
            print(key, name, np.sum([[a["compatible"] for a in row.values()]
                                      for row in groups], axis=0))
    blob = main_study.encode(out)
    p = ROOT/"clock.json.gz"
    if args.record:
        with p.open("xb") as f:
            f.write(gzip.compress(blob, mtime=0))
    elif json.loads(blob) != json.loads(gzip.decompress(p.read_bytes())):
        raise ValueError("Wave replay differs")
    print("CPU", process_time())


if __name__ == "__main__":
    main()

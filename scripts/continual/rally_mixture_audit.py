"""CL2030 fixed distribution audit, free-flight diagnostics only."""

from hashlib import sha256
import json
from math import fsum
from pathlib import Path
import sys
from time import process_time

import numpy as np
from scipy.spatial.distance import cdist

from . import rally_mixture as model, rally_mixture_sources as sources

SEED = 203001
N_BLOCK = 100
N_SHOT = 160
FIT = Path("artifacts/tt25/recorded-flight.json")
SUMMARY = model.ROOT / "summary.json"
PERCENTILES = [0, 10, 50, 90, 100]


def quantiles(x):
    return np.percentile(x, PERCENTILES, axis=0).tolist()


def sample(bank, originals):
    # For replay, instantiate again solely from the shipped calibration. Independently
    # reconstruct every coordinate by scalar summation against the historical shots.
    reissuer = model.load()
    source = {s["id"]: s for s in originals}
    stream = sha256()
    stats, shots, hashes = [], [], set()
    deviation = 0.
    for game in range(N_BLOCK):
        for point in range(N_SHOT):
            receipt = bank.issue(SEED, game, point)
            serialized = model.canonical(receipt)
            stream.update(serialized + b"\n")
            shot = reissuer.verify(json.loads(serialized))
            ids, w = receipt["source_ids"], receipt["weights"]
            if len(set(ids)) != model.GROUP or abs(fsum(w) - 1) > 1e-12:
                raise ValueError("Invalid weights or source set")
            for k in model.FIELDS:
                expected = fsum(a * source[i][k] for a, i in zip(w, ids, strict=True))
                deviation = max(deviation, abs(shot[k] - expected))
            hashes.add(model.fingerprint(shot))
            shots.append(shot)
            stats.append((receipt["proposals"], receipt["halvings"]))
    tries, halves = np.asarray(stats).T
    return model.array(shots), dict(reissued=len(shots), stream_sha256=stream.hexdigest(),
        unique_shots=len(hashes), scalar_max_error=deviation, proposals=quantiles(tries),
        mean_proposals=float(tries.mean()), fallback=int((halves > 0).sum()),
        max_halvings=int(halves.max()))


def controls(fit):
    rng = np.random.default_rng(SEED + 1)
    n = N_BLOCK * N_SHOT
    empirical = fit[rng.integers(len(fit), size=n)]
    noise = rng.normal(size=empirical.shape) * np.repeat([.008, .035, 1.5], 3)
    return empirical, empirical + noise * (1 + np.arange(n)[:, None] % 3)


def flight(x, coefficients):
    """First descending table-height crossing and interpolated net under TT25 forces.

    Use table-relative coordinates and the free sphere update at 480 Hz. Crossings
    are geometric diagnostics before collisions. Never alter or omit a sample.
    """
    drag, lift = coefficients
    dt = 1 / 480
    p, v, w = np.split(x.copy(), 3, axis=1)
    height = np.full(len(x), np.nan)
    landing = np.full((len(x), 3), np.nan)
    for tick in range(480):
        acceleration = -drag * np.linalg.norm(v, axis=1, keepdims=True) * v + lift * np.cross(w, v)
        acceleration[:, 2] -= 9.81
        v += dt * acceleration
        w *= 1 - dt * .18
        q = p + dt * v
        net = (p[:, 1] < 0) & (q[:, 1] >= 0)
        height[net] = p[net, 2] - p[net, 1] * v[net, 2] / v[net, 1]
        down = (p[:, 2] >= .020) & (q[:, 2] < .020)
        tau = (.020 - p[down, 2]) / v[down, 2]
        landing[down, :2] = p[down, :2] + tau[:, None] * v[down, :2]
        landing[down, 2] = tick * dt + tau
        p = q
        if np.isfinite(landing[:, 2]).all():
            return landing, height - (.1525 + .020)
    raise ValueError("Missing descending crossing at one second")


def geometry(x, coefficients):
    landing, margins = flight(x, coefficients)
    side, depth, time = landing.T
    cross = depth > 0
    clear = cross & (margins > 0)
    far = clear & (depth <= 1.37) & (np.abs(side) <= .7625)
    return dict(plane_x_m=quantiles(side), plane_y_m=quantiles(depth),
                plane_time_s=quantiles(time), net_margin_m_before_plane=quantiles(margins[cross]),
                before_net=int((~cross).sum()), net_clear=int(clear.sum()),
                far_table=int(far.sum()), far_rate=float(far.mean()))


def proximity(x, reference, scale):
    tight, broad, exact, distances = 0, 0, 0, []
    for i in range(0, len(x), 256):
        batch = x[i:i+256]
        d, v, w = [cdist(batch[:, j:j+3], reference[:, j:j+3]) for j in (0, 3, 6)]
        exact += int(((d == 0) & (v == 0) & (w == 0)).any(1).sum())
        tight += int(((d <= .01) & (v <= .05) & (w <= 2)).any(1).sum())
        broad += int(((d <= .03) & (v <= .15) & (w <= 5)).any(1).sum())
        distances.extend(cdist(batch / scale, reference / scale).min(1))
    return dict(exact=exact, tight=tight, broad=broad, closest_z_distance=quantiles(distances))


def features(x):
    v = np.linalg.norm(x[:, 3:6], axis=1)
    spin = np.linalg.norm(x[:, 6:], axis=1)
    return dict(speed=v, spin=spin, lateral_abs=np.abs(x[:, 3]),
                side_degrees=np.degrees(np.arctan2(x[:, 3], x[:, 4])),
                elevation_degrees=np.degrees(np.arctan2(x[:, 5], np.linalg.norm(x[:, 3:5], axis=1))))


def boxes(x):
    stats = features(x)
    pace = stats["speed"]
    return (np.column_stack((pace, stats["spin"], stats["lateral_abs"])),
            np.column_stack((pace, x[:, 6], x[:, 3])))


def compare(x, held, scale):
    # Mean distance on sorted projections is empirical W1 for equal sample sizes.
    lines = np.random.default_rng(SEED + 2).normal(size=(9, 128))
    lines /= np.linalg.norm(lines, axis=0)
    projection = np.sort((held / scale) @ lines, axis=0)
    references = boxes(held)
    rows = []
    for block in x.reshape(N_BLOCK, N_SHOT, 9):
        joint = np.abs(np.sort((block / scale) @ lines, axis=0) - projection).mean()
        coverage = []
        for query, candidates in zip(references, boxes(block), strict=True):
            eps = [.5, 12, .35]
            d = cdist(query / eps, candidates / eps, "chebyshev")
            coverage.append((d.min(1) <= 1).mean())
        rows.append([joint, *coverage])
    return {name: dict(quantiles=quantiles(values), mean=float(values.mean()))
            for name, values in zip(("sliced_w1", "absolute", "signed"), np.array(rows).T, strict=True)}


def distribution(x, bank, coefficients):
    fit = bank.x
    scale = fit.std(0)
    low, high = bank.limits
    outside = ~((low < x[:, :6]) & (x[:, :6] < high)).all(1)
    large = np.linalg.norm(x[:, 6:], axis=1) >= bank.spin_max
    correlation = np.corrcoef(x.T)
    values = {k: quantiles(v) for k, v in zip(model.FIELDS, x.T, strict=True)}
    values.update({k: quantiles(v) for k, v in features(x).items()})
    return dict(n=len(x), quantiles=values, outside_limits=int(outside.sum()),
                outside_spin=int(large.sum()), correlation=correlation.tolist(),
                max_correlation_change=float(np.abs(correlation - np.corrcoef(fit.T)).max()),
                max_standardized_shift=float(np.max(np.abs(x.mean(0) - fit.mean(0)) / scale)),
                max_covariance_change=float(np.abs(np.cov((x / scale).T) - np.cov((fit / scale).T)).max()),
                geometry=geometry(x, coefficients))


def audit():
    train = sources.training()
    bank = model.load()
    if model.digest(train) != bank.calibration:
        raise ValueError("Historical shots differ from shipped calibration")
    generated, replay = sample(bank, train["shots"])
    empirical, jitter = controls(bank.x)
    historical, origins, pins = sources.held(train["shots"])
    held = model.array(historical)
    coefficients = sources.read(FIT, pins)["held_scores"]["match_fit"]["coefficients"]
    tables = {}
    for name, x in (("fit", bank.x), ("held", held), ("resample", empirical),
                    ("jitter", jitter), ("synthetic", generated)):
        table = tables[name] = distribution(x, bank, coefficients)
        if name != "fit":
            table["near_fit"] = proximity(x, bank.x, bank.x.std(0))
        if name not in ("fit", "held"):
            table["vs_held"] = compare(x, held, bank.x.std(0))
    synth = tables["synthetic"]
    synth["near_fit_and_held"] = proximity(generated, np.vstack((bank.x, held)), bank.x.std(0))
    a, b = synth["vs_held"], tables["resample"]["vs_held"]
    n = N_BLOCK * N_SHOT
    checks = dict(
        replay=replay["reissued"] == n and replay["scalar_max_error"] < 1e-10,
        constraints=synth["outside_limits"] == synth["outside_spin"] == 0,
        novel=replay["unique_shots"] == n and synth["near_fit_and_held"]["exact"] == 0,
        fallback=replay["fallback"] < n * .01,
        proximity=synth["near_fit"]["broad"] < n * .05,
        projection=a["sliced_w1"]["quantiles"][2] <= 1.1 * b["sliced_w1"]["quantiles"][2],
        absolute=a["absolute"]["mean"] >= b["absolute"]["mean"] - .05,
        signed=a["signed"]["mean"] >= b["signed"]["mean"] - .05,
        geometry=abs(synth["geometry"]["far_rate"] - tables["fit"]["geometry"]["far_rate"]) <= .05)
    return dict(checks=checks, retain=all(checks.values()), replay=replay, tables=tables,
                percentiles=PERCENTILES, held_origins=origins, pins=pins, calibration_sha256=bank.calibration,
                seed=SEED, blocks=N_BLOCK, shots_per_block=N_SHOT, spin_limit=bank.spin_max,
                drag_lift=coefficients, numpy=np.__version__)


if __name__ == "__main__":
    started = process_time()
    result = audit()
    if sys.argv[1:] == ["verify"]:
        saved = json.loads(SUMMARY.read_bytes())
        del saved["cpu_seconds"]
        if model.canonical(result) != model.canonical(saved):
            raise ValueError("Audit changed")
    elif len(sys.argv) == 1:
        result["cpu_seconds"] = process_time() - started
        with SUMMARY.open("x") as file:
            json.dump(result, file, indent=2, allow_nan=False)
            file.write("\n")
    else:
        raise ValueError("Expected no argument or verify")
    print(result["checks"], result["replay"], process_time() - started)

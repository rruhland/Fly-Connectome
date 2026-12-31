"""CL2031. Learn one opening time shift from integer feedback. Forecast only."""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from time import process_time
import numpy as np

from . import pitch_field_report as report

PRIOR = Path("artifacts/cl2019_receipt_court/motions.json.gz")
N = 5


def prediction(references, kernel):
    """Causal displacement and local sensitivity to an earlier positive opening."""
    u = np.asarray(references, float)
    changes = np.diff(u, axis=0, prepend=0.)
    nominal = np.zeros_like(u)
    slope = np.zeros_like(u)
    ahead = np.diff(kernel[1], axis=1, append=kernel[1, :, -1:])
    behind = np.diff(kernel[1], axis=1, prepend=0.)
    gradient = (ahead+behind)/2
    for axis in range(3):
        opening = True
        for j, d in enumerate(changes[:, axis]):
            if d < 0.:
                opening = False
            w = min(len(u)-j, kernel.shape[2])
            nominal[j:j+w, axis] += d*kernel[int(d > 0.), axis, :w]
            nominal[j+w:, axis] += d*kernel[0, axis, -1]
            if opening and d > 0.:
                slope[j:j+w, axis] += d*gradient[axis, :w]
    return nominal, slope


def estimate(nominal, slope, measured):
    """One least-squares fit, shared by the three pitch axes, in reads."""
    info = float((slope*slope).sum())
    if info <= 1.e-8:
        return None
    return float(np.clip((slope*(measured-nominal)).sum()/info, -1., 1.))


def window(r, kernel):
    u = np.asarray(r["command"][:r["end"]], float)[:, 1:4]
    pos = np.flatnonzero((np.diff(u, axis=0, prepend=0.) > 0.).any(axis=1))
    if not len(pos):
        return
    a = pos[0]
    if a+N > min(r["end"], 59):
        return
    x, d = prediction(u[:a+N], kernel)
    y = np.rint(np.asarray(r["observed_pitch"][a+1:a+N+1], float))
    return x[a:], d[a:], y


def campaign(rows, kernel):
    active = [r for r in rows if r["active"]]
    if not active:
        return
    initial = active[0]
    first = window(initial, kernel)
    if first is None:
        return
    x, d, y = first
    shift = estimate(x, d, y)
    if shift is None:
        return
    noise = np.random.default_rng(203180+initial["i"]).choice([-1., 1.], y.shape)
    noisy = estimate(x, d, y+noise)
    stats, count = initial["after"]["body"]
    report_rows = []
    for r in active[1:]:
        prefix = window(r, kernel)
        if prefix is None:
            continue
        x, d, y = prefix
        forecasts = (x, x+shift*d, x-shift*d, x+noisy*d)
        errors = [float(np.abs(z-y).mean()) for z in forecasts]
        report_rows.append(dict(offer=r["j"]+1, mae=errors))
    return dict(first=initial["j"]+1, i=initial["i"], active=len(active),
                shift=shift, noisy=noisy, published_lag=stats/count if count else None,
                tests=report_rows)


def statistics(campaigns):
    kept = [r for r in campaigns if r is not None]
    trials = [x["mae"] for r in kept for x in r["tests"]]
    future = [r for r in kept if r["tests"]]
    shifts = np.array([r["shift"] for r in kept])
    base = np.array([r["published_lag"] for r in kept if r["published_lag"] is not None])
    def omit(i):
        e = [x["mae"] for r in kept if r["i"] != i for x in r["tests"]]
        return float(np.mean([row[0]-row[1] for row in e]))
    return dict(rooms=len(campaigns), estimated=len(kept), eligible=len(trials),
                activated=sum(r["active"] for r in kept),
                mean_shift=float(shifts.mean()), sd_shift=float(shifts.std()),
                mean_lag=float(base.mean()) if len(base) else None, lag_n=len(base),
                first=np.mean([r["tests"][0]["mae"] for r in future], axis=0).tolist(),
                all=np.mean(trials, axis=0).tolist(),
                trimmed=min(omit(i) for i in range(16)))


def study():
    prior = json.loads(gzip.decompress(PRIOR.read_bytes()))["kernels"]["same"]
    # Only the public historical positive/negative responses seed the predictor.
    kernel = np.array(prior[:2])
    rooms = {}
    for body in report.BODIES:
        rows = report.read(body)[0]["static_online"]
        rooms[body] = [campaign(rows[i::16], kernel) for i in range(16)]
    totals = {body: statistics(episodes) for body, episodes in rooms.items()}
    pooled = [r for k in ("same", "early", "late") for r in rooms[k]]
    totals["pooled"] = statistics(pooled)
    return dict(rooms=rooms, results=totals,
                order=["nominal", "estimated", "reversed", "fit_noise"])


def main():
    start = process_time()
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    data = study()
    for body, value in data["results"].items():
        print(body, value)
    path = report.ROOT / "timing.json"
    encoded = json.dumps(data, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()
    if args.record and not path.exists():
        with path.open("xb") as stream:
            stream.write(encoded)
    if path.read_bytes() != encoded:
        raise ValueError("Timing analysis changed")
    print("CPU s", round(process_time()-start, 3))


if __name__ == "__main__":
    main()

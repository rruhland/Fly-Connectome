"""CL1657 supplement. Lower bounds on undershoot for a delayed command mixture."""
from __future__ import annotations

import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import hold_forecast as logs, response_shape
from .peer_motion_score import ROOT, SHAPE, STEP, digest

LOCK = "00a36607e31cfc34d0dd65b62d4d390cce6e939274cb71b35fd5ca453407f60d"


def excursion(x):
    """Approach downwards and departure upwards, both measured in encoder counts."""
    return np.column_stack((x[:, 0]-x[:, 1], x[:, 2]-x[:, 1]))


def paths(request, read, ack, center, span):
    """All possible three-level histories. Command i is effective after read i."""
    first, last = center-span, center+span
    if first < 0 or last >= len(request):
        raise ValueError("Incomplete window")
    # Represent published millisecond timestamps in integer microseconds.
    t, a = (np.rint(1000*np.asarray(v)).astype(int) for v in (read, ack))
    if not ((t < a).all() and (a[:-1] < t[1:]).all()):
        raise ValueError("Expected a read before each completion and no overlap")
    samples = t[[first, center, last]]
    x = np.r_[0, request[:last]]
    # A constant lag crosses a new region at each sample minus completion.
    # Include each cut and the open interval just beyond that cut. Adjacent
    # cuts on the integer clock are separated by at least one microsecond.
    cuts = (samples[:, None]-a[None, :last]).ravel()
    lag = np.unique(np.r_[0, cuts[cuts >= 0]+1])
    fixed = x[np.searchsorted(a[:last], samples[None, :]-lag[:, None], side="right")]
    # A larger family grants each delayed component a different increasing
    # clock, still bounded by which writes have happened at each read.
    triples = np.array([(i, j, k) for i in range(first+1) for j in range(i, center+1)
                        for k in range(j, last+1)])
    return dict(fixed=np.unique(excursion(fixed), axis=0),
                ordered=np.unique(excursion(x[triples]), axis=0))


def certificate(legs, motions, gain=1., error=1.):
    """Return a valid lower bound, using 101 weighted sums of the two legs.

    The zero path is always available. With net weight at most gain and
    negative mass m, a scalar projection is at most (gain+m)*hi - m*lo.
    """
    weights = np.column_stack((np.arange(101), np.arange(100, -1, -1)))
    values = weights @ np.asarray(motions).T
    hi, lo = values.max(axis=1), values.min(axis=1)
    assert (hi >= 0).all() and (lo <= 0).all()
    lower = weights @ legs - 100*error
    deficit = lower - gain*hi
    impossible = (hi == lo) & (deficit > 0)
    if impossible.any():
        i = np.argmax(impossible)
        mass = None
    else:
        bound = np.maximum(deficit, 0)/np.maximum(hi-lo, 1)
        i = np.argmax(bound)
        mass = bound[i]
    return dict(mass=mass, approach_weight=i/100, required=lower[i]/100, hi=hi[i]/100, lo=lo[i]/100)


def windows(trials):
    for key, u, q, t, a in trials:
        targets, shoulder = (np.rint(x[:, 0]/STEP).astype(int) for x in (u, q))
        d = np.diff(shoulder)
        for i in range(1, len(d)):
            if d[i-1] > -2:
                continue
            for span in (1, 2):
                if i < span or i+span >= len(q):
                    continue
                legs = shoulder[[i-span, i+span]]-shoulder[i]
                choices = paths(targets, t, a, i, span)
                result = {}
                for mode, movements in choices.items():
                    result[mode] = {label: certificate(legs, movements, gain, error)
                                    for label, gain, error in (("unit", 1., 1.), ("high", 1.25, 1.),
                                                               ("noisy", 1., 2.), ("both", 1.25, 2.))}
                yield dict(id=key, read=i, span=span, legs=legs, turn=bool(d[i] >= 2),
                           held=bool(np.array_equal(u[i-1], u[i])), result=result)


def exceeds(mass, threshold):
    return mass is None or mass > threshold + 1e-12


def summary(rows, normalized_mass):
    stats = {}
    for span in (1, 2):
        for turn in (True, False):
            part = [r for r in rows if r["span"] == span and r["turn"] == turn]
            table = {}
            for mode in ("fixed", "ordered"):
                table[mode] = {}
                for label in ("unit", "high", "noisy", "both"):
                    mass = [r["result"][mode][label]["mass"] for r in part]
                    table[mode][label] = dict(positive=sum(exceeds(m, 0) for m in mass),
                                             above_model=sum(exceeds(m, normalized_mass) for m in mass))
            stats[f"{span}_{'turn' if turn else 'other'}"] = dict(n=len(part), table=table)
    return stats


def main():
    started = process_time()
    dest = ROOT/"bounds.json.gz"
    if dest.exists():
        raise FileExistsError(dest)
    results = ROOT/"results.json.gz"
    original = json.loads(gzip.decompress(results.read_bytes()))
    assert digest(ROOT/"BOUND.md") == LOCK
    raw = logs.recorded()
    assert sha256(raw.encode()).hexdigest() == original["pins"][logs.SOURCE]
    for name, token in original["pins"].items():
        if name != logs.SOURCE:
            assert digest(Path(name)) == token
    step = np.array(json.loads(SHAPE.read_bytes())["fits"]["original"][0])
    mass = -np.minimum(0, np.diff(step, prepend=0)).sum() / step[-1]
    trials = list(response_shape.records(raw))
    data = {}
    for key, part in (("r7", trials[:10]), ("r8", trials[10:])):
        rows = list(windows(part))
        data[key] = dict(rows=rows, stats=summary(rows, mass))
    assert [(r["id"], r["read"], r["turn"]) for r in data["r8"]["rows"] if r["span"] == 1] == [
        (r["id"], r["read"], r["event"]) for r in original["desk"]["rows"]
        if r["axis"] == 0 and r["incoming"] < 0]
    pins = {str(p.resolve().relative_to(Path.cwd())): digest(p)
            for p in (ROOT/"BOUND.md", results, Path(__file__))}
    payload = dict(pins=pins, normalized_mass=mass, cpu=process_time()-started, **data)
    with dest.open("xb") as f:
        f.write(gzip.compress(json.dumps(payload, default=lambda x: x.tolist(),
                                         allow_nan=False).encode(), mtime=0))
    print(mass, payload["cpu"])


if __name__ == "__main__":
    main()

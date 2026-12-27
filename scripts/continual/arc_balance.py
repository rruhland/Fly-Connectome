"""CL1862. Reconstruct a clock and combine independent optical speed estimates."""
from dataclasses import replace

import numpy as np

from . import arc_credit as arc

METHODS = ("balance", "host", "face", "inverse", "constant", "height")


def schedule(stamps):
    """An estimate of relative exposure times after seeing the complete flight."""
    t = np.asarray(stamps)
    if len(t)<2:
        return t
    ordinals = np.r_[0., np.maximum(1., np.rint(np.diff(t)*30.)).cumsum()]/30.
    return ordinals+np.mean(t-ordinals)


def observe(detections, readings, mask=None, shift=0.):
    selected = []
    first = next((d["gate"]["read"] for d in detections if d["gate"]["verified"]), np.inf)
    i = 0
    for d in detections:
        if d["gate"]["read"]>=first-.10:
            i += 1
            if (i-1)%4==mask:
                continue
        selected.append(d)
    # Regularized exposure estimates are not delivery dates. Pass the frames to
    # the same gravity and velocity estimator without changing any host read.
    frames = arc.sight(selected)
    stamp = schedule([m.stamp/1000 for m in frames])
    projected = [replace(f, stamp=1000*t) for f,t in zip(frames, stamp, strict=True)]
    return dict(regular=extract(projected,readings,shift), host=extract(frames,readings,shift))


def extract(frames, readings, shift):
    clock = np.array([t+shift for t, _, _ in readings])
    q = np.asarray([a for _, a, _ in readings])
    deadline = next((t for t, _, stop in readings if stop), None)
    lag = arc.delay(frames,clock,(q-q[0])@arc.LEVER)
    cuts = arc.lows(frames)
    segments, ratio = [], None
    for i, low in enumerate(cuts[:6]):
        hit = arc.arc(frames, low, cuts[i-1] if i else -np.inf, cuts[i+1] if i+1<len(cuts) else np.inf)
        if hit is not None:
            blade = arc.blade(frames, hit["time"])
            if not i:
                ratio = arc.rebound(hit, blade)
            inverse = arc.infer(hit, ratio)
            estimates = [x for x in (blade, inverse) if x is not None]
            hit.update(face=blade, inverse=inverse, height=1., constant=arc.infer(hit, .70),
                       combined=np.mean(estimates) if estimates else None,
                       eligible=deadline is None or hit["time"]-lag<deadline)
        segments.append(hit)
    return dict(segments=segments, ratio=ratio, lag=lag, deadline=deadline, cuts=cuts)


def credit(obs, method="balance"):
    if method not in METHODS:
        raise ValueError("Unknown comparison")
    row = obs["host" if method=="host" else "regular"]
    field = "combined" if method in ("balance", "host") else method
    n = 0
    for hit in row["segments"][1:]:
        if not hit:
            return n, "missing"
        if not hit["eligible"]:
            return n, "expired"
        if hit["rise"]<45.:
            return n, "short"
        if hit[field] is None:
            return n, "missing"
        if hit[field]<=.05:
            return n, "slow"
        n += 1
    return n, "limit" if n==5 else "censored"

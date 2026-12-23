"""Replay paired host camera clocks independently of the simulated motor bus."""
import json

import numpy as np


def timestamps(path):
    streams = dict(table=[],arm=[])
    with path.open(encoding="utf-8") as records:
        for line in records:
            kind,t,*_ = json.loads(line)
            streams[kind].append(t)
    axes = tuple(np.asarray(v,float) for v in streams.values())
    if any(len(x)<2 or not np.isfinite(x).all() or np.any(np.diff(x)<=0) for x in axes):
        raise ValueError("Expected increasing paired frame timestamps")
    return axes


def schedule(axes,rng,*,seconds=10.):
    """Choose the same time window on both clocks, preserving skew and gaps."""
    start = max(x[0] for x in axes)
    stop = min(x[-1] for x in axes)-seconds
    if stop<=start:
        raise ValueError("Paired camera trace is too short")
    t = rng.uniform(start,stop)
    window = tuple(x[(x>=t)&(x<t+seconds)]-t for x in axes)
    if any(not len(x) for x in window):
        raise ValueError("No frames from one camera in the replay window")
    return window


def replay(camera,axes,*,delivery_saving=0.,faster_table=False,table_saving=0.):
    """Place synthetic exposures on the recorded clocks with a common added lag.

    Use an independent draw derived from the camera's existing shutter phases.
    No saved detections, physical commands or profile labels go to the learner.
    """
    rng = np.random.default_rng(int(camera.times[0]*1.e9))
    times = schedule(axes,rng)
    capture = camera.capture
    camera.times = np.array([x[0] for x in times])
    index = [0,0]

    def sample(t,world):
        due = camera.times<=t
        capture(t,world)
        for j,(key,rows) in enumerate(camera.rows.items()):
            if not due[j]:
                continue
            if rows and rows[-1]["stamp"]==t+camera.body.delay:
                # Completion delays are evaluated only by the host snapshot.
                stamp = times[j][index[j]]+camera.body.delay-delivery_saving
                rows[-1]["stamp"] = stamp
                cost = max(.0005,rng.normal(.009,.0025) if key=="table" else rng.normal(.001,.0003))
                if key=="table":
                    cost = .001 if faster_table else max(.0005,cost-table_saving)
                rows[-1]["processed"] = stamp+cost
                rows[-1]["native"] = True
            index[j] += 1
            camera.times[j] = times[j][index[j]] if index[j]<len(times[j]) else np.inf
    camera.capture = sample

    def snapshot(t):
        return {k:[r for r in stream if r["processed"]<=t] for k,stream in camera.rows.items()}

    camera.feed = lambda t:snapshot

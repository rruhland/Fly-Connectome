"""Timestamped camera marks from the local monitor. No serial or output interface."""
from threading import Event, Thread
import time

import numpy as np

from .identify import tracks


def sample(rows, stamp, key):
    """At a table frame, interpolate only between actual adjacent wrist sightings."""
    if not rows:
        return None
    times = [r["stamp"] for r in rows]
    i = int(np.searchsorted(times,stamp))
    def valid(r):
        return (r["mode"],r["fast"]) == key and r["ball"] is not None
    if i < len(rows) and times[i] == stamp:
        return np.array(rows[i]["ball"]) if valid(rows[i]) else None
    if not 0 < i < len(rows) or not 0 < times[i]-times[i-1] < .075:
        return None
    if not (valid(rows[i-1]) and valid(rows[i])):
        return None
    a = np.array(rows[i-1]["ball"])
    return a+(np.array(rows[i]["ball"])-a)*((stamp-times[i-1])/(times[i]-times[i-1]))


class Feed:
    """Poll the two camera buffers independently of motor timing."""
    def __init__(self):
        self.latest = None
        self.closed = Event()
        self.thread = Thread(target=self.poll,daemon=True)

    def poll(self):
        while not self.closed.is_set():
            start = time.perf_counter()
            try:
                data = tracks()
                self.latest = {k:v[-12:] for k,v in data.items()}
            except (OSError,TypeError,ValueError):
                self.latest = None
            self.closed.wait(max(0.,start+.020-time.perf_counter()))

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self,*args):
        self.closed.set()
        self.thread.join(timeout=2.1)

    def read(self):
        return self.latest


class Frames:
    """Each fixed-camera exposure can contribute at most one observation."""
    def __init__(self, start):
        self.after = start

    def take(self, data, through):
        if not data or not data["table"] or not data["arm"]:
            return
        wrist = data["arm"]
        for frame in data["table"]:
            t = frame["stamp"]
            if t <= self.after:
                continue
            if t > through or t > wrist[-1]["stamp"]:
                break
            self.after = t
            key = frame["mode"],frame["fast"]
            a = frame["ball"]
            b = sample(wrist,t,key)
            yield t, key, frame["blade"], frame.get("shape"), (a,b)


def collect(rig, frames, data, stamp, q):
    """Accumulate an unpowered pose survey using bracketing encoder readings."""
    rig.observe(stamp,q)
    for t,key,blade,shape,(a,b) in frames.take(data,stamp):
        pair = np.array([a,b]) if a is not None and b is not None else None
        rig.add(t,key,blade,pair,shape)
    return rig.status()

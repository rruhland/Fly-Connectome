"""CL1982. Delivery on every read while a hand brings in the held ball."""
from dataclasses import replace
from time import process_time
from unittest.mock import patch

import numpy as np

from . import support_arc_challenge as trial
from .support_arc_challenge import render, field, observer, MODES, pilot, sim
from .support_arc_radius import presentation

RELEASE = .60
PRE = 18
DURATION = 1.12/9.5+1.12/13.
FULL = render._travel(DURATION, 9.5, 13., 1.12)


class Entry(render.Hand):
    def __init__(self, *args, hold):
        super().__init__(*args)
        self.start = RELEASE-hold-DURATION

    def paint(self, image, lens, rig, frame, t):
        if t < 0.:
            render.dc.paint(image, lens, rig, replace(frame, ball=None))
        else:
            super().paint(image, lens, rig, frame, t)

    def scene(self, t, frame):
        ball, fingers = super().scene(max(0.,t-RELEASE), frame)
        rise = FULL-render._travel(t-self.start,9.5,13.,1.12)
        step = render.dc.UP*rise
        return ball+step, [(a+step,b+step,r) for a,b,r in fingers]


def sample(i, hold):
    p, flags = trial.profile(i, 0.)
    world = field.c.Court(p)
    case = presentation(i)
    view = trial.HeldView(i, case, flags)
    observe = observer.Follow()
    traces = []
    deadline = None
    state = world.start
    for k in range(PRE+13):
        if 0 < k <= PRE:
            state = np.repeat(world.start, 22, axis=0)
            state[:,0] = ((k-1)+np.arange(1., 23.)/22.)/30.
        if k>PRE:
            state = world.step(np.zeros((1, 5)), dense=True)[0]
            state[:,0] += RELEASE
            ids = np.flatnonzero(state[:, field.c.CLOSING]>0)
            if deadline is None and len(ids):
                deadline = float(state[ids[0],0])
        if k==0:
            with patch.object(render,"Hand",lambda *args: Entry(*args, hold=hold)):
                batch = view.step(state)
        else:
            batch = view.step(state)
        est, flags, _ = observe.read(k/30.,view.blade,batch,view.images)
        traces.append(dict(now=k/30., reason=est.reason, flags=flags, digest=sim.digest(view.images)))
    first = {mode:next((r["now"] for r in traces if r["flags"][mode]), None) for mode in MODES}
    return dict(index=i, case=case, hold=hold, deadline=deadline, first=first, traces=traces)


def summary(rows):
    counts = {}
    for mode in MODES:
        result = dict(n=len(rows), early=0, timely=0, late=0, miss=0)
        for r in rows:
            t = r["first"][mode]
            if t is None:
                tag = "miss"
            elif t<=RELEASE:
                tag = "early"
            elif r["deadline"] is not None and t<r["deadline"]:
                tag = "timely"
            else:
                tag = "late"
            result[tag] += 1
        counts[mode] = result
    return counts


def run():
    import cv2
    cv2.setNumThreads(1)
    t0 = process_time()
    rows = []
    for i in range(trial.N):
        for hold in (.13, .30):
            rows.append(sample(i,hold))
        print(i, summary(rows)["arc"], round(process_time()-t0,2), flush=True)
    results = {str(hold): summary([r for r in rows if r["hold"]==hold]) for hold in (.13,.30)}
    pilot.store("entry", dict(rows=rows, all=summary(rows), by_hold=results, cpu=process_time()-t0))


if __name__ == "__main__":
    run()

"""CL1982. Responsive image sensitivity to changing only simulated pitch tilt."""
from time import process_time

import numpy as np

from . import support_arc_challenge as trial
from .support_arc_feedback import Vision
from .support_arc_radius import presentation
from .support_arc_challenge import field, audit, pilot


def specification(i, extra, positive):
    p, flags = trial.profile(i, extra)
    rng = np.random.default_rng(trial.SEED+i)
    nominal = field.d.draw(rng, 1, 60, "desk").params[0,108]
    tier = 1 if i%4<2 else 3
    angle = np.deg2rad(3.4+.60*tier) if positive else nominal
    changed = field.c.stationary(p,p[115:118],p[118:121],p[138:141], tilt=angle)
    if positive==flags["tip"]:
        np.testing.assert_array_equal(changed, p)
    return changed, flags


def responsive(i, extra, positive):
    """Run the same session with a reusable public optical adapter."""
    case = presentation(i)
    p, flags = specification(i, extra, positive)
    view = trial.HeldView(i, case, flags)
    motor = field.session.Session(np.load(field.audit.MOTORS["broad"])["weights"])
    motor.vision = Vision("arc")
    feed = trial.Delivery(view, motor.vision)
    row, events, dense = field.run(p, motor, feed, details=True)
    audit.measure(row, p, dense)
    detections = [dict(gate=dict(read=obs.time, stamp=f.stamp, verified=req.enabled),
                       ball=f.ball, face=f.face)
                  for obs, req, _ in events for f in obs.frames]
    row["landmarks"] = audit.desk_landmarks.sim_landmarks(detections)
    row.update(index=i, extra=extra, case=case)
    return row


def run():
    import cv2
    cv2.setNumThreads(1)
    start = process_time()
    rows = []
    for i in range(trial.N):
        for extra in (0., .04):
            p, flags = trial.profile(i, extra)
            specification(i, extra, flags["tip"])
            other, _ = specification(i, extra, not flags["tip"])
            r = responsive(i, extra, not flags["tip"])
            rows.append(dict(index=i, extra=extra, case=presentation(i),
                             positive=not flags["tip"], original_rad=p[108],
                             alternative_rad=other[108], result=r))
        print(i, round(process_time()-start,2), flush=True)
    pilot.store("tilt", dict(rows=rows, cpu=process_time()-start))


if __name__=="__main__":
    run()

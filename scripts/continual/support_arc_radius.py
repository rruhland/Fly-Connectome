"""CL1982. Separate causal radius stress with unchanged decoded images."""
import argparse
from dataclasses import replace
from statistics import median
from time import process_time
from unittest.mock import patch

from . import support_arc_challenge as trial
from .support_arc_challenge import sim, field, pilot


HOLD = ("copy", "shelf", "rear", "line", "long")


def presentation(index):
    return sim.POSITIVE[(index%3+index//3)%3]


class Radius:
    """Use only the initial measured batch and previously delivered marks."""
    def __init__(self):
        self.first = True
        self.scale = self.last = None

    def step(self, batch):
        if self.first:
            self.first = False
            valid = [f.ball[2] for f in batch if f.face and f.ball]
            self.scale = median(valid) if len(valid)>=3 else None
            if batch and batch[-1].face and batch[-1].ball:
                f = batch[-1]
                self.last = f.stamp, f.face[1]-f.ball[1]
            return batch
        out = []
        for f in batch:
            if not (f.face and f.ball):
                self.last = None
            else:
                gap = f.face[1]-f.ball[1]
                if self.last and self.scale:
                    t, prior = self.last
                    dt = f.stamp-t
                    if 0 < dt <= .085 and prior>gap:
                        size = self.scale+field.cam.CLOSING*.031*(prior-gap)/dt
                        f = replace(f, ball=(*f.ball[:2], max(f.ball[2], float(size))))
                self.last = f.stamp, gap
            out.append(f)
        return tuple(out)


class RadiusView(trial.HeldView):
    def __init__(self, *args):
        super().__init__(*args)
        self.size = Radius()

    def step(self, samples):
        return self.size.step(super().step(samples))


def run(start, stop):
    import cv2
    cv2.setNumThreads(1)
    if not 0 <= start < stop <= trial.N:
        raise ValueError("Offer out of range")
    t0 = process_time()
    views, episodes = [], []
    # Local and temporary substitution in this experiment's own harness.
    with patch.object(trial, "HeldView", RadiusView):
        for i in range(start, stop):
            case = presentation(i)
            for extra in (0., .04):
                for tag in (case, *HOLD):
                    views.append(trial.passive(i, extra, tag))
                episodes.append(trial.responsive(i, extra, case))
                print(i, extra, case, round(process_time()-t0, 2), flush=True)
    pilot.store(f"radius-{start:02d}-{stop:02d}",
                dict(views=views, episodes=episodes, cpu=process_time()-t0))


if __name__ == "__main__":
    cmd = argparse.ArgumentParser()
    cmd.add_argument("start", type=int)
    cmd.add_argument("stop", type=int)
    args = cmd.parse_args()
    run(args.start, args.stop)

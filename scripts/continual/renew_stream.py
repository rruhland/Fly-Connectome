"""CL1444. Offline repeated pitch timing from Ready v3 numeric records."""
import argparse
import json
from pathlib import Path

import numpy as np

from . import next_pitch as previous
from .pitch_stream import NOTICE, Session as BaseSession, arm, forecast, frame, number


class Clock:
    """Optical arrivals use host seconds and positive downward speed."""
    def __init__(self):
        self.latest = None
        self.count = self.seen = 0

    def read(self, now, fit, history):
        if fit is None:
            return
        last, self.latest = self.latest, fit
        if last is None:
            return
        at, speed = last
        if now <= at or fit[0] <= at+5/60 or min(speed, fit[1]) <= 0 or len(history) < 3:
            return
        # Nearest received encoder time with a read on either side. A tie
        # rounds forward as in the original 30 Hz exchange clock.
        i = min(range(len(history)), key=lambda j: (abs(history[j][0]-at), -j))
        if 0 < i < len(history)-1 and history[i-1][0] < at < history[i+1][0]:
            self.count += 1

    def deadline(self, now):
        if self.count < 2:
            return None
        at, speed = self.latest
        h = 30*(at-now)
        if h <= 0:
            self.seen = self.count
        if not self.seen:
            return None
        period = min(12., max(3., speed*(60/9.81)))
        return dict(h=h+(period if self.seen == self.count else 0.),
                    p=period, seen=self.seen, count=self.count)


class Attempt(previous.Attempt):
    """Compute a relative proposal before the receipt. No hardware interface."""
    def __init__(self, model, motor, body, delay):
        super().__init__(model, motor, body, delay)
        self.clock = Clock()
        self.follow = previous.Motor()
        # Select the existing continuation readout with no additional period.
        self.follow.period = 0.

    def _update(self, now):
        super()._update(now)
        fit = forecast(self.vision.window, self.model["table"], self.delay)
        self.clock.read(now, fit, self.history)

    def observe(self, now, q, ref, frames, *, activated):
        old = self.position
        out = super().observe(now, q, ref, frames, activated=activated)
        if not out or out["state"] != "proposal":
            return out
        clock = self.clock.deadline(now)
        if clock is None:
            return out
        u = self.position
        delta, blend = self.follow.propose(clock["h"], out["ratio"], self.opening[1],
                                            self.body, [0]*3, u, u-old, .62)
        return dict(out, renewed=clock, delta=delta, blend=blend, h=clock["h"])


class Session(BaseSession):
    """Keep arm state across complete attempts only, as in pitch_stream.Session."""
    def __init__(self, saved=None, learn=True, renew=True):
        super().__init__(saved, learn)
        self.attempt = Attempt if renew else previous.Attempt

    def replay(self, data):
        if data.get("version") != 3 or data["summary"].get("demo"):
            raise ValueError("Need a non-demo Ready v3 record")
        if data["active"] is None:
            return dict(state="inactive", proposals=[])
        start = number(data["active"])
        if self.end is not None and start <= self.end:
            raise ValueError("Need ordered attempts from one clock session")
        body = self.arm.model.w.reshape(3,8)[:,:3].sum(1).tolist()
        trial = self.attempt(self.model, self.motor, body, .040)
        times = data.get("onset", {}).get("wrist")
        if times is None:
            raise ValueError("Missing wrist availability times in onset.wrist")
        delivery = iter(zip(data["samples"], data["marks"], times, strict=True))
        following = next(delivery, None)
        blade = data.get("survey", {}).get("blade")
        proposals = []
        excluded = 0
        for exchange in data["exchanges"]:
            now = number(exchange["sampled"])
            batch = []
            while following and number(following[0]["sampled"]) <= now:
                batch.append(frame(*following, blade))
                following = next(delivery, None)
            p = trial.observe(now, exchange["q"], exchange["ref"], batch, activated=now >= start)
            actual = trial.receipt(exchange["issued"])
            if p and p["state"] == "proposal":
                proposals.append(dict(p, ms=(now-start)*1000, issued=actual))
            elif p:
                excluded += 1
        if trial.start != start or len(trial.tape) < 2:
            raise ValueError("Missing activation or pitch history")
        if any(not 20 <= b[0]-a[0] <= 50 for a,b in zip(trial.tape, trial.tape[1:])):
            raise ValueError("Motion profile expects 20–50 ms encoder intervals")
        if following:
            raise ValueError("Camera delivery after last exchange")
        if self.learn:
            updated = arm.Profile(self.arm.save())
            updated.follow(trial.tape)
            self.arm = updated
        self.end = trial.last
        return dict(state="forecast" if trial.opening else "no forecast", proposals=proposals,
                    excluded=excluded, expired=trial.expired, body=body)


def main():
    parser = argparse.ArgumentParser(description=NOTICE)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--save", type=Path, help="Create a new arm profile without overwriting.")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    try:
        saved = json.loads(args.resume.read_bytes()) if args.resume else None
        if args.resume and not isinstance(saved, dict):
            raise ValueError("Expected a saved arm profile")
        session = Session(saved)
        paths = sorted(args.folder.glob("*.json"))
        if not paths:
            raise ValueError("Need a directory of time-ordered Ready v3 drops")
        rows = [session.replay(json.loads(p.read_bytes())) for p in paths]
        if args.save:
            payload = json.dumps(session.arm.save(), allow_nan=False)
            with args.save.open("x") as f:
                f.write(payload+"\n")
    except (ValueError, KeyError, IndexError, TypeError, OSError, AttributeError,
            OverflowError, np.linalg.LinAlgError) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(dict(notice=NOTICE, rows=rows), allow_nan=False))
        return
    print(NOTICE)
    for i, row in enumerate(rows, 1):
        p = row["proposals"]
        late = [v for v in p if "renewed" in v]
        print(i, row["state"], "proposals", len(p), "renewed", len(late),
              "same as recorded after renewal", sum(v["issued"] == v["delta"] for v in late),
              "outside range", row.get("excluded", 0))
    print("Recorded movements learned", len(session.arm.past))


if __name__ == "__main__":
    main()

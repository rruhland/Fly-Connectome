"""CL1982. Complete stationary camera offers with held optics and arm combinations."""
import argparse
from dataclasses import replace
from time import process_time

import numpy as np

from . import support_arc_scene as sim, desk_physics_challenge as audit
from .support_arc_scene import field, render, pilot, observer
from .support_arc_pilot import ROOT

SEED = 198246
N = 12
TEST = ("strict", "cross", "arc", "checked", "follow")
MODES = (*sim.MODES, "follow")
NEGATIVE = (*sim.NEGATIVE, "copy_oblique", "shelf_oblique", "rear_oblique",
            "line_oblique", "long")
ALIGNED = {"line": "drop", "long": "drop", "line_oblique": "oblique"}


def profile(index, extra):
    """Arm and lights stay fixed across the three grips and two release heights."""
    change = index in (1, 6, 8)
    loss = index%4 in (1, 2)
    p = sim.body(SEED, index, "desk", extra, reach=change)
    rng = np.random.default_rng(SEED+1000+index)
    _, responses = field.d.models()
    a, b = responses[index%4], responses[(index+1)%4]
    weight = rng.uniform(.28, .73)
    w = a+weight*(b-a)
    w *= (p[39:58:9]/w[0, :, 8])[None, :, None]
    p = field.c.config(p, responses=w)
    p[[128, 133]] *= rng.uniform(.9, 1.15, 2)
    strong = index%3==2
    if strong:
        p[109] += .12
    return p, dict(reach=change, loss=loss, tip=index%2==1, strong=strong)


class HeldHand(render.Hand):
    """The late suspension follows identical visible images through 145 ms."""
    def scene(self, t, frame):
        ball, shapes = super().scene(t, frame)
        if t>.145:
            p, v = self.anchor
            dt = min(t-.145, .060)
            ball = p+v*(dt-.5*dt**2/.060)
        return ball, shapes


class HeldView(sim.View):
    def __init__(self, index, case, flags):
        pair = sim.pair(SEED, index, reach=flags["reach"], loss=flags["loss"])
        base = case.split("_")[0]
        if case == "oblique":
            base = "drop"
        angle = (.97+.11*(index%3))*(-1 if index%2 else 1) if "oblique" in case else None
        super().__init__(pair, SEED*100+index, base, angle)
        for k, stream in enumerate(pair._streams):
            # New, stationary backgrounds. Registration and current exposure
            # see the same texture, with independent CL1954 image noise.
            import cv2
            rng = np.random.default_rng(SEED+3000+3*index+k)
            values = rng.uniform(-32., 32., (9, 11, 3)).astype(np.float32)
            raw = stream.full.background
            texture = cv2.resize(values, (raw.shape[1], raw.shape[0]), interpolation=cv2.INTER_LINEAR)
            stream.full.background = np.clip(raw+texture, 0, 255).astype(np.uint8)

    def step(self, samples):
        first = self.images is None
        if first:
            initial = field.cam.geometry(np.atleast_2d(samples)[0])
            for sensor in self.pair._streams:
                cls = HeldHand if self.case=="long" else render.Hand
                case = "drop" if self.case in ("vertical", "long") else self.case
                hand = cls(initial.ball, self.seed, case)
                if self.case == "vertical":
                    hand.open_speed = .038
                    hand.lift = 1.25
                if self.angle is not None:
                    hand.axis = np.array([np.sin(self.angle), np.cos(self.angle), 0.])
                # The same hand across all conditions of the same launch.
                if self.seed%3 == 0:
                    hand.color = (116, 113, 153)
                sensor.full = render._Exposure(sensor.full, sensor.cfg, hand, initial)
            self.images = False
        if self.case == "long":
            for row in np.atleast_2d(samples):
                if abs(row[0]-.145)<1.e-8:
                    for stream in self.pair._streams:
                        stream.full.hand.anchor = (row[12:15].copy(), row[15:18].copy())
        return super().step(samples)


def passive(index, extra, case):
    p, flags = profile(index, extra)
    view = HeldView(index, case, flags)
    world = field.c.Court(p)
    data = world.start
    gate = observer.Follow()
    frames_log, traces, hashes, clocks = [], [], [], []
    deadline = None
    for k in range(31 if case=="still" else 13):
        frames = view.step(data)
        now = float(data[-1, 0])
        hashes.append(sim.digest(view.images))
        start = process_time()
        est, modes, info = gate.read(now, view.blade, frames, view.images)
        clocks.append(1.e3*(process_time()-start))
        traces.append(dict(flags=modes, info=pilot.encode_info(info), reason=est.reason))
        frames_log.extend(dict(stamp=f.stamp, now=now, ball=f.ball, face=f.face,
                               wrist=f.wrist, wrist_time=f.wrist_stamp) for f in frames)
        data = world.step(np.zeros((1, 5)), dense=True)[0]
        ids = np.flatnonzero(data[:, field.c.CLOSING]>0)
        if case in sim.POSITIVE and deadline is None and len(ids):
            deadline = float(data[ids[0], 0])
    first = {mode: next((k for k, r in enumerate(traces) if r["flags"][mode]), None)
             for mode in MODES}
    return dict(index=index, extra=extra, case=case, flags=flags, registered=view.blade is not None,
                traces=traces, marks=frames_log, first=first, hashes=hashes, cpu_ms=clocks,
                deadline=deadline)


class Delivered:
    def observe(self, obs):
        return self.current


class Comparison:
    """Share rendering only across sessions with matching activity and actions."""
    def __init__(self, modes):
        w = np.load(field.audit.MOTORS["broad"])["weights"]
        self.sessions = {name: field.session.Session(w) for name in modes}
        for session in self.sessions.values():
            session.vision = Delivered()
        self.sight = observer.Follow()
        self.images = None
        self.flags = []

    def predict(self, obs):
        estimate, tests, _ = self.sight.read(obs.time, obs.blade, obs.frames, self.images)
        self.flags.append(tests)
        first = None
        for tag, session in list(self.sessions.items()):
            session.vision.current = replace(estimate, engage=tests[tag])
            req = session.predict(obs)
            if first is None:
                first = req
            elif (req.enabled, req.ended, req.change)!=(first.enabled, first.ended, first.change):
                del self.sessions[tag]
        return first

    def accept(self, receipt):
        for session in self.sessions.values():
            session.accept(receipt)


class Delivery:
    def __init__(self, view, observer):
        self.view = view
        self.observer = observer

    def step(self, samples):
        frames = self.view.step(samples)
        self.blade = self.view.blade
        self.observer.images = self.view.images
        return frames


def responsive(index, extra, case, roles=TEST):
    p, flags = profile(index, extra)
    pending = list(roles)
    results = {}
    while pending:
        view = HeldView(index, case, flags)
        players = Comparison(pending)
        row, events, dense = field.run(p, players, Delivery(view, players), details=True)
        audit.measure(row, p, dense)
        detections = [dict(gate=dict(read=obs.time, stamp=f.stamp, verified=req.enabled),
                           ball=f.ball, face=f.face)
                      for obs, req, _ in events for f in obs.frames]
        row["landmarks"] = audit.desk_landmarks.sim_landmarks(detections)
        for role in players.sessions:
            pending.remove(role)
            confirm = [k for k, state in enumerate(players.flags) if state[role]]
            results[role] = dict(row, confirm=confirm, index=index, extra=extra, case=case)
    return dict(index=index, extra=extra, case=case, flags=flags, results=results)


def evaluate(mode, start, stop):
    import cv2
    cv2.setNumThreads(1)
    if not 0<=start<stop<=N:
        raise ValueError("Offer out of range")
    t0 = process_time()
    rows = []
    for i in range(start, stop):
        for extra in (0., .04):
            known = {}
            cases = (*sim.POSITIVE, *NEGATIVE) if mode=="passive" else sim.POSITIVE
            for case in cases:
                if mode=="passive":
                    r = passive(i, extra, case)
                    known[case] = r
                    if case in ALIGNED:
                        clean = known[ALIGNED[case]]
                        difference = next((k for k,(a,b) in enumerate(zip(clean["hashes"],r["hashes"]))
                                           if a!=b), None)
                        assert clean["traces"][:difference]==r["traces"][:difference]
                        r["different"] = difference
                else:
                    r = responsive(i, extra, case)
                rows.append(r)
            print(mode, i, extra, len(rows), round(process_time()-t0, 2), flush=True)
    pilot.store(f"{mode}-{start:02d}-{stop:02d}", dict(rows=rows, cpu=process_time()-t0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("passive", "responsive"))
    parser.add_argument("start", type=int)
    parser.add_argument("stop", type=int)
    args = parser.parse_args()
    evaluate(args.mode, args.start, args.stop)

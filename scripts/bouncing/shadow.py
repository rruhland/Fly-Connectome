"""Local shadow session. Only the camera threads and a read-only Monitor supply inputs."""
from datetime import datetime
from threading import Lock, Thread
import time

import numpy as np

from .bridge import Monitor
from .learner import CL694, Stream
from .live_rig import LiveRig, table_blade
from .optics import DropLine, Wrist, pairs, learned_height

clock = time.perf_counter


def feedback(s):
    if (not s["connected"] or s["demo"] or s["robot_name"] != "SO-101-Arm"
            or not s["active"] or not s["cartesian"]["alignment_verified"]):
        raise ValueError("Link a real SO-101 with verified alignment")
    if s["thermal_stop"] or s["heartbeat_lost"] or s["agent_lease"]["live"]:
        raise ValueError("Check LeLab thermal stop, heartbeat or agent lease")
    if not s.get("observed_at"):
        raise ValueError("Waiting for joint timestamps")
    age = time.time() - datetime.fromisoformat(s["observed_at"]).timestamp()
    if not -.02 <= age < .20:
        raise ValueError("Stale encoders. Check LeLab.")
    cart = s["cartesian"]
    q = np.asarray(cart["actual_q"], float)
    limits = np.asarray(cart["constraints"]["joint_limits"], float)
    # LeLab permits small passive settling beyond a stop. Preserve that measured
    # position for optics. Never extend the command limits to match it.
    tolerance = s.get("follower_position_tolerance", 0) * (2*np.pi/4095)
    if (q.shape != (6,) or limits.shape != (6, 2) or not np.isfinite(q).all()
            or not np.isfinite(limits).all() or (q < limits[:, 0]-tolerance).any()
            or (q > limits[:, 1]+tolerance).any()):
        raise ValueError("Check encoder positions and calibrated limits")
    return q, limits[:5], round(age*1000)


class Shadow:
    def __init__(self, cameras):
        self.cameras = cameras
        self.devices = [[c.index, c.rotation] for c in cameras]
        self.lock = Lock()
        self.monitor = self.telemetry = self.stream = self.wrist = None
        self.state = None
        self.message = "Loading table memory…"
        self.until = self.linked = self.after = self.updated = 0.
        self.line = DropLine()
        try:
            self.saved = DropLine.load(self.devices)
        except (OSError, ValueError, KeyError, TypeError):
            self.saved = None
        self.key = None
        self.views = None
        self.clock_offset = clock()-time.time()
        self.source = None
        self.live = {}
        Thread(target=self.run, daemon=True).start()

    def link(self, owner):
        monitor = Monitor(owner)
        data = monitor.telemetry()
        with self.lock:
            if self.monitor is None or owner != self.monitor.owner:
                self.clear()
                self.monitor = monitor
            self.linked = clock()+4
            self.telemetry = data
        return data

    def clear(self):
        self.line.clear()
        self.views = None
        self.source = None
        self.state = None
        if self.stream:
            self.stream.reset()
            self.stream.clear_traces()
            self.stream.history.clear()
        self.live = {}
        self.updated = 0.

    def status(self, enabled, action=None):
        with self.lock:
            now = clock()
            self.until = now+3 if enabled else 0
            if action == "unlink":
                self.monitor = self.telemetry = None
                self.linked = 0
                self.clear()
            elif action == "reset":
                self.clear()
            elif action == "survey":
                if not enabled or now >= self.linked or self.state is None or not self.stream:
                    raise ValueError("Start shadow and link live joint feedback first")
                q, _, _ = feedback(self.state)
                step = self.stream.model.build(dict(q=q[:5].copy(),visible=None))
                self.clear()
                self.views = LiveRig(step.__self__.player.arm,now)
                self.after = now
            elif action == "fit":
                if self.views is None or not enabled or now >= self.linked:
                    raise ValueError("Start a live survey first")
                self.views.solve()
                self.stream.reset()
                self.stream.clear_traces()
                self.live = {}
                self.after = clock()
            elif action == "restore":
                line = DropLine.load(self.devices)
                self.clear()
                self.line = line
            elif action == "save" and self.stream and now < self.linked:
                return dict(file=self.stream.save(now))
            elif action == "capture":
                if self.views is not None:
                    raise ValueError("Reset learned views before using manual heights")
                if not enabled or now >= self.linked or now-self.updated > .2:
                    raise ValueError("Start shadow and link fresh joint feedback")
                self.line.capture(now)
                if self.line.error_mm is not None:
                    self.line.save(self.devices)
                    self.saved = DropLine.load(self.devices)
                self.stream.reset()
                self.stream.clear_traces()
                self.stream.history.clear()
                self.live = {}
            valid = enabled and now < self.linked and now-self.updated < .2
            info = self.live if valid else {}
            model = self.stream.model if self.stream else None
            reference = None
            if self.saved:
                reference = dict(angles=np.rad2deg(self.saved.q).round(1).tolist(),
                                 key=self.saved.key, error=self.saved.error_mm)
            return dict(ready=bool(model), telemetry=self.telemetry if now < self.linked else None,
                        views=self.views.status() if self.views is not None else {},
                        reference=reference,
                        message=self.message if enabled else "Shadow off",
                        stage=len(self.line.points), error_mm=self.line.error_mm,
                        samples=self.stream.count if model else 0, example=model.example if model else [],
                        goal_example=model.goal_example if model else [],
                        goal_trace=list(self.stream.goal_trace) if model and enabled else [],
                        trace=list(self.stream.trace) if model and enabled else [], **info)

    def fail(self, message):
        self.stream.reset()
        self.line.recent.clear()
        self.message, self.live = message, {}

    def process(self, state):
        now = clock()
        views = self.views
        if views is not None:
            q, _, _ = feedback(state)
            stamp = datetime.fromisoformat(state["observed_at"]).timestamp()+self.clock_offset
            views.observe(stamp,q[:5])
        for t, key, pair in pairs(self.cameras, self.after):
            if views is not None and t > views.encoders[-1][0]:
                break
            self.after = t
            q, limits, age = feedback(state)
            if self.key != key:
                self.stream.reset()
                self.line.recent.clear()
                self.key = key
            if views is not None:
                mark, shape = table_blade(self.cameras[0],t,key)
                views.add(t,key,mark,pair,shape)
                if views.moved:
                    self.fail("Camera or settings changed · restart survey")
                    return
                if views.fit is None:
                    self.message = "Learning camera views · no motor output"
                    continue
            registered = self.line.error_mm is not None
            try:
                self.line.check(q, key)
            except ValueError:
                if not registered:
                    raise
                registered = False
            if pair is None or now-t > .14:
                # A gap breaks the flight. The calibration window can still
                # use recent, consistent pairs on either side of a brief miss.
                self.stream.reset()
                self.message, self.live = "Waiting for the ball in both views", {}
                continue
            self.line.recent.append((t, pair, q, key))
            inferred = None if registered or views is not None else learned_height(self.cameras,t,key,pair)
            measured = q[:5]
            if views is not None:
                source = "survey"
                point, measured, offset = views.locate(t,mark,pair)
                self.message = "Learned stereo · experimental"
            elif registered:
                source = "manual"
                z = float(self.line.heights(pair).mean())
                offset = np.array([0., 0., z])
                self.message = "Two-view vertical drop"
            elif inferred is not None:
                source = "reversals"
                offset = np.array([0., 0., inferred])
                self.message = "Learned contact · vertical only"
            elif self.wrist:
                source = "wrist"
                offset = self.wrist.estimate(pair[1], q, self.cameras[1].rotation)
                self.message = "Wrist estimate · uncalibrated"
            else:
                self.updated = now
                self.fail("Waiting for a visible rebound in both cameras")
                continue
            if source != self.source:
                self.stream.reset()
                self.stream.clear_traces()
                self.source = source
            meta = dict(pixels=pair.tolist(), mode=key, calibrated=registered, source=source,
                        encoder_time=state["observed_at"], encoder_age_ms=age, measured=q.tolist(),
                        fault_latched=state["fault_latched"])
            if views is not None:
                meta.update(registered_point=point.tolist(),interpolated_q=measured.tolist())
            self.stream.push(t, point if views is not None else offset, measured, limits, meta,
                             absolute=views is not None, roll=views.roll if views is not None else 0.)
            self.updated = now
            self.live = dict(age=age, height=round(float(offset[2])*1000),
                             lateral_mm=np.rint(offset[:2]*1000).astype(int).tolist()
                             if views is not None else None,
                             goal_delta=self.stream.goal_delta,
                             gain=round(self.stream.candidate.goal.gain,3),
                             corrections=len(self.stream.candidate.goal.updates),
                             velocity=round(self.stream.velocity, 2) if self.stream.velocity is not None else None,
                             delta=self.stream.delta, outside=self.stream.flight.outside,
                             latency=round((clock()-t)*1000))
        if now-self.after > .15:
            self.fail("Waiting for both cameras")

    def run(self):
        try:
            self.stream = Stream(CL694())
            try:
                self.wrist = Wrist()
            except (OSError, ValueError, KeyError):
                pass
        except Exception as exc:
            self.message = f"CL694 load failed · {type(exc).__name__}. Check dependencies and archive."
            return
        Thread(target=self.read_encoders, daemon=True).start()
        while True:
            time.sleep(.004)
            with self.lock:
                if self.state is None or clock() >= min(self.until, self.linked):
                    continue
                try:
                    self.process(self.state)
                except (ValueError, TypeError, KeyError, AssertionError, ArithmeticError) as exc:
                    self.fail(str(exc) if isinstance(exc, ValueError) else "Invalid shadow input")

    def read_encoders(self):
        """Never stall camera pairing or a model step on a serial read."""
        retry = 0
        while True:
            time.sleep(.005)
            with self.lock:
                now = clock()
                if now >= self.linked:
                    if self.monitor:
                        self.monitor = self.telemetry = None
                        self.clear()
                    self.message = "Link LeLab telemetry below"
                    continue
                if now >= self.until:
                    if self.state is not None:
                        self.state = None
                        self.fail("Shadow off")
                    continue
                if now < retry:
                    continue
                monitor = self.monitor
            try:
                state = monitor.sample()
                with self.lock:
                    if monitor is not self.monitor or clock() >= min(self.linked, self.until):
                        continue
                    self.telemetry = monitor.telemetry(state)
                    self.state = state
                # Bound observation requests even on a very fast local service.
                retry = now + (.045 if state["fault_latched"] else .025)
            except (ValueError, OSError, RuntimeError, TypeError, KeyError, AssertionError, ArithmeticError) as exc:
                with self.lock:
                    self.state = None
                    self.fail(str(exc) if isinstance(exc, ValueError) else "Check LeLab observation and camera streams")
                retry = now + (.6 if isinstance(exc, (OSError, RuntimeError)) else .04)

"""Opt-in exact paired runner for ordinary deterministic TT38 live actors."""

from collections import Counter, deque
from contextlib import contextmanager
from dataclasses import fields
import ctypes
from functools import lru_cache
import hashlib
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory
from time import process_time
from unittest.mock import patch

import mujoco
import numpy as np

from . import tt38_joint_mpc as mpc
from . import tt120_native_continuation as native
from .tt19_view_full_game import digest_json
from .tt29_vision import Rig
from .tt29_fast_camera import CachedStereoRenderer
from .tt37_opponent import LiveArena
from .tt54_packed_stereo import PackedStereo
from .tt37_optical_clinic import OpticalClinic
from .tt29_rally_physics import Rollout
from .tt4_transfer_trial import _hash

CLINIC_TRIAL = OpticalClinic.trajectories
NATIVE_TRIAL = Rollout.trajectories


def bits(a):
    return None if a is None else (a.dtype.str, a.shape, a.tobytes())


def integration(a):
    mode = mujoco.mjtState.mjSTATE_INTEGRATION
    s = np.empty(mujoco.mj_stateSize(a.model, mode))
    mujoco.mj_getState(a.model, a.data, s, mode)
    return s.tobytes()


def model_bytes(model):
    values = np.empty(mujoco.mj_sizeModel(model), dtype=np.uint8)
    mujoco.mj_saveModel(model, buffer=values)
    return values.tobytes()


@lru_cache(maxsize=1)
def helper():
    pkg = Path(mujoco.__file__).parent
    cleanup = TemporaryDirectory(prefix="tt212-shared-")
    so = Path(cleanup.name) / "compare.so"
    subprocess.run(["c++", "-std=c++17", "-O3", "-shared", "-fPIC", "-I", str(pkg / "include"),
                    str(Path(__file__).with_suffix(".cpp")), str(next(pkg.glob("libmujoco.so.*"))),
                    f"-Wl,-rpath,{pkg}", "-o", str(so)], check=True)
    lib = ctypes.CDLL(str(so))
    p, size, i = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int
    lib.model_range.argtypes, lib.model_range.restype = (p, i, ctypes.POINTER(size)), p
    lib.data_range.argtypes, lib.data_range.restype = (p, i, ctypes.POINTER(size)), p
    lib.match_range.argtypes, lib.match_range.restype = (p, ctypes.c_char_p, size), i
    lib.arena_key.argtypes, lib.arena_key.restype = (p, p, p, size), size
    lib.data_supported.argtypes, lib.data_supported.restype = (p,), i
    lib.stateless_callbacks.argtypes, lib.stateless_callbacks.restype = (), i
    return lib, cleanup


class Memo:
    """Share only complete identical native invocations, within one live control tick."""

    def __init__(self, players, totals):
        self.totals = totals
        self.rows = {}
        self.limit = 8 * 1024 * 1024
        self.used = 0
        self.lib = None
        if (mujoco.__version__ != native.REVIEWED_MUJOCO or _hash(native.CPP) != native.REVIEWED
                or OpticalClinic.trajectories is not CLINIC_TRIAL
                or Rollout.trajectories is not NATIVE_TRIAL
                or not all(type(p.engine) is OpticalClinic and type(p.engine.predict) is Rollout
                           and native.supported(p.engine.predict)
                           and p.engine.predict.trial is native.physics._native_trials()[0]
                           for p in players)):
            return
        try:
            self.lib = helper()[0]
        except (OSError, subprocess.SubprocessError):
            return
        a, b = (p.engine.predict for p in players)
        if model_bytes(a.model) != model_bytes(b.model):
            self.lib = None
            return
        self.model = tuple(self.ranges(self.lib.model_range, a.model._address, j) for j in range(3))
        # Comparing raw model regions is conservative about any MJB-omitted cached fields.
        if not self.same_model(b.model):
            self.lib = None

    def ranges(self, fun, pointer, part):
        n = ctypes.c_size_t()
        p = fun(pointer, part, ctypes.byref(n))
        return ctypes.string_at(p, n.value) if n.value else b""

    def same_model(self, model):
        for j, blob in enumerate(self.model):
            n = ctypes.c_size_t()
            p = self.lib.model_range(model._address, j, ctypes.byref(n))
            if n.value != len(blob) or not self.lib.match_range(p, blob, n):
                return False
        return True

    def arguments(self, r, goals, target, cutoff, optional):
        a = r.arena
        # Every non-pointer input to Rollout.trial, excluding values derived from these
        # arguments. Require non-overlapping contiguous standard output arrays.
        if not isinstance(goals, np.ndarray) or not isinstance(target, np.ndarray):
            return None
        if goals.dtype != np.float64 or target.dtype != np.float64 or not target.flags.c_contiguous:
            return None
        if any(o is not None and (o.dtype != np.float64 or
               not o.flags.c_contiguous or not o.flags.writeable) for o in optional):
            return None
        arrays = [goals, target, *(o for o in optional if o is not None)]
        if any(np.may_share_memory(u, v) for i, u in enumerate(arrays) for v in arrays[i+1:]):
            return None
        switches = struct.pack("=6d4?", float(cutoff), float(a.rate_scale), float(a.clearance_margin),
                               native.physics.DRAG, native.physics.LIFT, native.physics.NOMINAL_NO_LOAD,
                               bool(a._received_bounce), bool(a.velocity_guard),
                               bool(a.robust_contact), bool(a.motor_envelope))
        setup = tuple(bits(v) for v in (r.axes, r.other, r.other_home, a._joint_increments,
                      a._joint_low, a._joint_high, r.ids, r.first, r.second,
                      r.velocity_dofs, r.near_axes, r.near_dofs))
        if not self.lib.data_supported(a.data._address) or r.trial is not native.physics._native_trials()[0]:
            return None
        pointer = (a.model._address, a.data._address)
        n = self.lib.arena_key(*pointer, None, 0)
        if n > self.limit:
            return None
        storage = ctypes.create_string_buffer(n)
        if n != self.lib.arena_key(*pointer, storage, n):
            return None
        source = (*(self.ranges(self.lib.data_range, a.data._address, j) for j in range(3)),
                  storage.raw)
        return (r.micro, r.side, switches, setup, source, integration(a), bits(goals), bits(target),
                *(bits(o) for o in optional))

    @contextmanager
    def arm(self, player, second):
        if self.lib is None:
            yield
            return
        engine, r = player.engine, player.engine.predict
        real = engine.trajectories

        def run(goals, target, cutoff, *, feedback=None, traces=None):
            result = lambda: real(goals, target, cutoff, feedback=feedback, traces=traces)
            k = self.arguments(r, goals, target, cutoff, (feedback, traces))
            if k is None or not self.lib.stateless_callbacks() or mujoco.get_mjcb_time() is not None:
                return result()
            if second:
                self.totals["second_batches"] += 1
                if k in self.rows and self.same_model(r.model):
                    self.totals["shared_batches"] += 1
                    self.totals["shared_candidates"] += len(goals)
                    outputs, buffers = self.rows[k]
                    for a, b in zip((feedback, traces), buffers, strict=True):
                        if a is not None:
                            np.copyto(a, b)
                    return tuple(x.copy() for x in outputs)
                return result()
            # Check before the call. The reviewed planner only mutates local copies.
            fixed = self.same_model(r.model)
            out = result()
            if fixed and k not in self.rows:
                copies = tuple(x.copy() if x is not None else None for x in (feedback, traces))
                # Limit by array size and number of calls, discard all at tick end.
                cost = sum(x.nbytes for x in (*out, *copies, goals, target) if x is not None)
                cost += sum(map(len, k[4]))
                if len(self.rows) < 32 and self.used + cost <= self.limit:
                    self.rows[k] = (tuple(x.copy() for x in out), copies)
                    self.used += cost
            return out

        with patch.object(engine, "trajectories", run):
            yield

    def reset(self):
        self.rows.clear()
        self.used = 0


class Trace:
    """Only benchmark instrumentation. Verify copy-equivalent RGB, encoders and readouts."""

    def __init__(self):
        self.rgb = hashlib.sha256()
        self.public = hashlib.sha256()
        self.native = hashlib.sha256()
        self.native_batches = 0
        self.exposures = 0

    @staticmethod
    def exposure(frames):
        sha = hashlib.sha256()
        for k, image in frames.items():
            sha.update(k.encode())
            sha.update(image.tobytes())
        return sha.digest()

    def record(self, pixel_hash, q, x):
        if pixel_hash is not None:
            self.rgb.update(pixel_hash)
            self.exposures += 1
        self.public.update(q.tobytes())
        self.public.update(b"N" if x is None else b"X" + x.tobytes())

    @contextmanager
    def trials(self, engine):
        real = engine.trajectories

        def audit(goals, target, cutoff, *, feedback=None, traces=None):
            result = real(goals, target, cutoff, feedback=feedback, traces=traces)
            self.native.update(struct.pack("=d", cutoff))
            for array in (goals, target, *result, feedback, traces):
                key = bits(array)
                if key is None:
                    self.native.update(b"-")
                else:
                    self.native.update(repr(key[:2]).encode())
                    self.native.update(key[-1])
            self.native_batches += 1
            return result

        with patch.object(engine, "trajectories", audit):
            yield

    def result(self):
        return dict(rgb=self.rgb.hexdigest(), public=self.public.hexdigest(), exposures=self.exposures,
                    native_batches=self.native_batches, native=self.native.hexdigest())


def start(a, shot, card):
    a.launch(shot, card=card)
    a.partner.reset(seed=card["seed"])


def stopped(a, transition, cap):
    return transition[2] or transition[3] or a.legal_returns + a.rival_returns - 1 >= cap


class Learner:
    """A private execution of TT38 controller state, reward callbacks and memory."""

    def __init__(self, a, rig, limits, ready, raw, player, optical, trace):
        self.eye = mpc.Vision(rig, a.control_dt, raw=True)
        if optical:
            self.eye.eye = mpc.LearnedOptics(self.eye.eye, optical)
        self.raw, self.player, self.trace = raw, player, trace
        self.stride, self.lower, self.upper = limits
        self.reference = np.asarray(ready).copy()
        self.home = self.reference.copy()
        self.sensed = False
        self.commands, self.memory = [], deque(maxlen=150)
        self.previous_reward = 0
        self.open_offer = False
        player.begin()
        self.before = player.priors.digest()

    def decide(self, tick, frames, q, pixel_hash):
        x = mpc.observed(self.eye, tick, frames, q)
        if self.trace is not None:
            self.trace.record(pixel_hash, q, x)
        if x is not None and x[4] < -.9 and x[1] < -.90:
            self.sensed = True
        desired = self.home
        if x is not None and (x[4] < -.9 or (self.sensed and x[1] < .50)):
            target, confidence = self.raw.get(x, q)
            if target is not None:
                desired = self.home + confidence * (target - self.home)
        if self.trace is None:
            desired = self.player.step(tick, self.eye.eye, x, q, self.reference, desired)
        else:
            with self.trace.trials(self.player.engine):
                desired = self.player.step(tick, self.eye.eye, x, q, self.reference, desired)
        u = np.clip((np.clip(desired, self.lower, self.upper) - self.reference) / self.stride, -.8, .8)
        sent = np.clip(self.reference + u * self.stride, self.lower, self.upper)
        return u, (tick, x, q, self.reference, sent)

    def advance(self, a, choice, transition):
        u, memory = choice
        self.commands.append(u.tolist())
        self.memory.append(memory)
        events = transition[4]["events"]
        for event in events:
            if event["kind"] == "legal_return":
                self.open_offer = event["side"] == -1
        if any(e["kind"] == "legal_return" and e["side"] == 1 for e in events):
            score = mpc.audit(a.events, opening_side=1)["learner"]
            if score > self.previous_reward:
                n = self.player.priors.keep(list(self.memory), ("live", self.player.serial, score))
                self.player.diag["credited_fragments"] += n
                self.player.diag["updates"] += bool(n)
                self.previous_reward = score
        self.reference = memory[-1]

    def finish(self, a, transition, shot, card, elapsed):
        player = self.player
        if transition[2] and self.open_offer and hasattr(player, "missed"):
            player.missed(list(self.memory))
        return dict(shot=shot, opponent_seed=card["seed"], actions=self.commands, events=a.events,
                    score=mpc.audit(a.events, opening_side=1), placements=a.point_placements(),
                    motor_audit=a.motor_audit(), runtime_cpu_s=elapsed,
                    field_ticks=int(player.diag["screened_ticks"]), planner=dict(player.diag),
                    searches=player.notes, memory=dict(before=self.before, after=player.priors.digest()))


def checkpoint(a):
    """Harness-only native fork attestation, never passed to either learner."""
    p = a.partner
    stroke = None if p.stroke is None else tuple(
        bits(v) if isinstance(v := getattr(p.stroke, f.name), np.ndarray) else struct.pack("=d", v)
        for f in fields(p.stroke))
    return dict(model=model_bytes(a.model), integration=integration(a), events=digest_json(a.events),
                placements=digest_json(a.point_placements()), rival_rng=digest_json(p.rng.bit_generator.state),
                rival_reports=digest_json(p.reports), rival_stroke=stroke, rival_targets=bits(p.targets),
                rival_motion=(p.reception, p.plan_stage, p.checked_bounce, p.pending_net),
                motor=digest_json(a.motor_audit()), steps=a.steps, contacts=(a.contacts, a.rival_contacts),
                returns=(a.legal_returns, a.rival_returns), received=a._received_bounce, hitter=a._last_hitter,
                touches=tuple(sorted(a._previous_touches)))


def prepare_rgb_state(a):
    # Renderer preparation also refreshes kinematics used by the physical arena.
    # Preserve that part of every capture without rasterizing or calling vision.
    a._color_roles()
    mujoco.mj_kinematics(a.model, a.data)
    mujoco.mj_camlight(a.model, a.data)


def play(a, renderer, rig, stride, lower, upper, ready, card, shot, raw, players, optical,
         cap, *, fresh, trace=(None, None), cache=True):
    """Run two independent live players sharing one exact physical prefix.

    Only call with ordinary TT38 raw controllers, TT37 arenas using the same factory
    and fixed RGB cameras. Caller owns the main arena and starts the next card as
    usual. Each supplied player and bank stays independent and is mutated normally.
    `fresh` recreates the main arena's settings, fixture, and same powered-opponent
    law without opening GL, and is only called when the actual controls diverge.
    """
    if len(players) != 2 or players[0] is players[1] or players[0].priors is players[1].priors:
        raise ValueError("Two independent TT38 actors and banks are required")
    if (type(a) is not LiveArena or type(renderer) not in (CachedStereoRenderer, PackedStereo)
            or renderer.arena is not a or type(rig) is not Rig or rig.reference
            or type(raw) is not mpc.DeepField or a.protocol != "random"
            or a.streams != ("left", "right") or (a.width, a.height) != (384, 288)
            or a.detail != "preview" or a._cad_reader is not None):
        raise ValueError("Use independent ordinary plays outside the reviewed fixed-stereo setup")
    totals = Counter()
    started = process_time()
    start(a, shot, card)
    eyes = (rig, Rig.from_arena(a))
    paths = [Learner(a, r, (stride, lower, upper), ready, raw, p, optical, t)
             for r, p, t in zip(eyes, players, trace, strict=True)]
    memo = Memo(players, totals) if cache else None

    def sense(arena, capture, t):
        q = arena.joints
        frames = capture() if t % 2 == 0 else None
        if frames is None:
            return q, None, None
        totals["stereo_exposures"] += 1
        return q, frames, Trace.exposure(frames) if any(trace) else None

    def remaining(arena, capture, branch, first, choice):
        for t in range(first, arena.max_steps):
            if t != first:
                q, rgb, pixels = sense(arena, capture, t)
                choice = branch.decide(t, rgb, q, pixels)
            transition = arena.exchange(choice[0], mpc.FAR_COMMAND)
            totals["physical_steps"] += 1
            branch.advance(arena, choice, transition)
            if stopped(arena, transition, cap):
                break
        return branch.finish(arena, transition, shot, card, process_time() - started)

    for tick in range(a.max_steps):
        q, rgb, pixels = sense(a, renderer.capture, tick)
        picks = []
        for i, branch in enumerate(paths):
            if memo is None:
                picks.append(branch.decide(tick, rgb, q.copy(), pixels))
            else:
                with memo.arm(branch.player, i == 1):
                    picks.append(branch.decide(tick, rgb, q.copy(), pixels))
        if memo is not None:
            memo.reset()
        if bits(picks[0][0]) != bits(picks[1][0]):
            totals["fork_tick"] = tick
            prior = checkpoint(a)
            first = remaining(a, renderer.capture, paths[0], tick, picks[0])
            b = fresh()
            try:
                start(b, shot, card)
                for t, u in enumerate(paths[1].commands):
                    if t % 2 == 0:
                        prepare_rgb_state(b)
                    step = b.exchange(u, mpc.FAR_COMMAND)
                    if stopped(b, step, cap):
                        raise ValueError("Independent prefix terminated before the fork")
                if tick % 2 == 0:
                    prepare_rgb_state(b)
                restored = checkpoint(b)
                if restored != prior:
                    changed = [k for k in prior if restored[k] != prior[k]]
                    raise ValueError(f"Headless common-prefix replay changed the real fork state: {changed}")
                totals["headless_replay_steps"] = tick
                camera = None

                def capture():
                    nonlocal camera
                    if camera is None:
                        camera = mpc.resources(b)[0]
                    return camera.capture()

                try:
                    second = remaining(b, capture, paths[1], tick, picks[1])
                finally:
                    if camera is not None:
                        camera.close()
            finally:
                b.close()
            return (first, second), dict(totals)
        transition = a.exchange(picks[0][0], mpc.FAR_COMMAND)
        totals["shared_steps"] += 1
        totals["physical_steps"] += 1
        for branch, pick in zip(paths, picks, strict=True):
            branch.advance(a, pick, transition)
        if stopped(a, transition, cap):
            break
    return tuple(p.finish(a, transition, shot, card, process_time() - started) for p in paths), dict(totals)

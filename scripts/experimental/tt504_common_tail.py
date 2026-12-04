"""Training-only prefix interventions with a common closed-loop TT487 suffix.

The reviewed rollout physics and its existing exact continuation are reused.
Python obtains only isolated nominal state between controls. No live actor
imports or calls this module at qualification.
"""
from copy import copy, deepcopy
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
import ctypes
import subprocess

import mujoco
import numpy as np

from . import tt120_native_continuation as continuation
from . import tt38_joint_mpc as mpc
from .tt488_shadow_policy import Player as PublicPlayer
from .tt4_transfer_trial import _hash

PREFIX, MAGNITUDE = 3, .20
ACTIONS = np.vstack((np.zeros((1, 5)), np.eye(5)*MAGNITUDE, -np.eye(5)*MAGNITUDE))

EXPORT = r'''
extern "C" void tt504_prefix_view(const PrefixPool* pool, const mjModel* model,
    mjData* scratch, int count, int ball_pos, int ball_vel,
    const int* positions, const int* actuators, const int* dofs,
    double* out, int* flags) {
    for (int i=0; i<count; ++i) {
        const PrefixRow& row = pool->rows[i];
        flags[i] = (!row.fault && !row.state.empty()) ? 1 : 0;
        if (!flags[i]) continue;
        mj_setState(model,scratch,row.state.data(),mjSTATE_INTEGRATION);
        double* value = out+24*i;
        std::copy(scratch->qpos+ball_pos,scratch->qpos+ball_pos+3,value);
        std::copy(scratch->qvel+ball_vel,scratch->qvel+ball_vel+3,value+3);
        for (int j=0;j<6;++j) {
            value[6+j] = scratch->qpos[positions[j]];
            value[12+j] = scratch->ctrl[actuators[j]];
            value[18+j] = scratch->qvel[dofs[j]];
        }
    }
}
'''


@lru_cache(maxsize=1)
def kernel():
    if _hash(continuation.CPP) != continuation.REVIEWED:
        raise ValueError('Unreviewed teacher rollout physics')
    temp = TemporaryDirectory(prefix='tt504-common-tail-')
    source, binary = Path(temp.name)/'teacher.cpp', Path(temp.name)/'teacher.so'
    source.write_text(continuation.source(continuation.CPP.read_text())+EXPORT)
    package = Path(mujoco.__file__).parent
    library = next(package.glob('libmujoco.so.*'))
    subprocess.run(['c++', '-std=c++17', '-O3', '-ffp-contract=off', '-shared', '-fPIC', '-fopenmp',
        '-I', str(package/'include'), str(source), str(library), f'-Wl,-rpath,{package}', '-o', str(binary)], check=True)
    mod = ctypes.CDLL(str(binary));pointer = ctypes.c_void_p
    trial = mod.trial_strokes_v5
    trial.argtypes = (*continuation.physics._native_trials()[0].argtypes, pointer, pointer, pointer)
    trial.restype = None
    make, release, view = mod.make_prefix_pool, mod.delete_prefix_pool, mod.tt504_prefix_view
    make.argtypes, make.restype = (ctypes.c_int,), pointer
    release.argtypes, release.restype = (pointer,), None
    view.argtypes = (pointer, pointer, pointer, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        pointer, pointer, pointer, pointer, pointer)
    view.restype = None
    return trial, make, release, view, temp


def clone(pupil):
    # Strip acquisition instrumentation subclasses: a hypothetical suffix must
    # call only the frozen public actor, never recursively query its teacher.
    out = object.__new__(PublicPlayer)
    out.__dict__ = pupil.__dict__.copy()
    out.observed = deepcopy(pupil.observed)
    out.cpu, out.calls = 0., 0
    return out


def count_distinct(vectors, tolerance):
    centers = []
    for v in np.asarray(vectors):
        if not any(np.max(abs(v-w)) <= tolerance for w in centers):centers.append(v)
    return len(centers)


def bitwise(a, b):
    return np.array_equal(np.asarray(a).view(np.uint64), np.asarray(b).view(np.uint64))


class CommonTail:
    def __init__(self, forecast, stride, low, high):
        self.forecast = forecast
        self.stride, self.low, self.high = map(np.asarray, (stride, low, high))
        self.trial, self.make, self.release, self.view, _ = kernel()
        self.scratch = mujoco.MjData(forecast.model)
        arena = forecast.arena
        self.positions = np.ascontiguousarray(arena._arm_ids[1][0], dtype=np.intc)
        self.actuators = np.ascontiguousarray(forecast.axes, dtype=np.intc)
        self.dofs = np.ascontiguousarray(forecast.velocity_dofs, dtype=np.intc)

    def search(self, pupil_before_command, x, q, ref, *, audit=False, frames=81):
        count = len(ACTIONS)
        pool = self.make(count)
        actors = [clone(pupil_before_command) for _ in ACTIONS]
        scenes = np.tile(np.r_[x, q, ref, np.zeros(6)], (count, 1)).astype(float)
        active = np.ones(count, dtype=bool)
        goals = np.zeros((count, frames, 6), dtype=float)
        issued = np.zeros_like(goals)
        all_traces = np.full((count, frames, 17), np.nan)
        slots = np.arange(count, dtype=np.intc)
        attained = None
        original_trial = self.forecast.trial
        try:
            for t in range(frames):
                for j, (actor, row) in enumerate(zip(actors, scenes, strict=True)):
                    if not active[j]:
                        goals[j, t] = goals[j, t-1] if t else ref
                        continue
                    # At t=0 all candidates use the SAME actual public state.
                    # Subsequently x/q/ref are isolated nominal predictions,
                    # fed to the same public controller and history update.
                    u = actor.command(row[:6], row[6:12], row[12:18], self.stride, self.low, self.high)
                    if t < PREFIX:
                        u[:5] += ACTIONS[j]
                        u = np.clip(u, np.maximum(-.8, (self.low-row[12:18])/self.stride),
                                    np.minimum(.8, (self.high-row[12:18])/self.stride))
                    issued[j, t] = u
                    goals[j, t] = np.clip(row[12:18]+self.stride*u, self.low, self.high)
                feedback = np.zeros((count, 9), dtype=float)
                traces = np.full((count, t+1, 17), np.nan)
                def trial(*args):
                    self.trial(*args, slots.ctypes.data if t else None, slots.ctypes.data, pool)
                self.forecast.trial = trial
                rates, scores = self.forecast.trajectories(goals[:, :t+1], mpc.AIM,
                    mpc.HORIZON*mpc.DT, feedback=feedback, traces=traces)
                all_traces[:, t] = traces[:, t]
                flags = np.zeros(count, dtype=np.intc)
                next_scene = scenes.copy()
                self.view(pool, self.forecast.model._address, self.scratch._address, count,
                    self.forecast.arena._ball_joint, self.forecast.arena._ball_dof,
                    self.positions.ctypes.data, self.actuators.ctypes.data, self.dofs.ctypes.data,
                    next_scene.ctypes.data, flags.ctypes.data)
                scenes, active = next_scene, flags.astype(bool)
                if t == PREFIX-1:
                    attained = scenes[active, 6:12].copy()
                    prefix_alive = active.copy()
            loss, legal = mpc.cost(scores, feedback)
        finally:
            self.forecast.trial = original_trial
            self.release(pool)
        parity = None
        if audit:
            f = np.zeros((count, 9), dtype=float)
            trace = np.full_like(all_traces, np.nan)
            a, b = self.forecast.trajectories(goals, mpc.AIM, mpc.HORIZON*mpc.DT, feedback=f, traces=trace)
            parity = dict(rates=bitwise(rates, a), scores=bitwise(scores, b),
                feedback=bitwise(feedback, f), traces=bitwise(all_traces, trace))
            if not all(parity.values()):raise ValueError(f'Changed nominal physics: {parity}')
        # Exact command-identical prefixes cannot acquire a different suffix
        # score when the continuation is genuinely the same deterministic law.
        duplicates = []
        for i in range(count):
            for j in range(i):
                if bitwise(issued[i, :PREFIX], issued[j, :PREFIX]):
                    same = bool(loss[i] == loss[j] and legal[i] == legal[j])
                    duplicates.append(dict(first=j, second=i, exact_score_equal=same))
                    if not same:raise ValueError('Identical prefix acquired a different common-tail score')
        outcome = [[float(v) if np.isfinite(v) else None for v in row] for row in scores]
        return dict(actions=ACTIONS.tolist(), loss=loss.tolist(), nominal_legal=legal.tolist(),
            feedback=feedback.tolist(), outcome=outcome, prefix_issued=issued[:, :PREFIX].tolist(),
            prefix_native_rates=rates[:, :PREFIX].tolist(),
            distinct_first_clipped_commands=count_distinct(issued[:, 0], 1.e-10),
            distinct_prefix_command_sequences=count_distinct(issued[:, :PREFIX].reshape(count, -1), 1.e-10),
            distinct_attained_q_1e4=count_distinct(attained, 1.e-4) if len(attained) else 0,
            maximum_attained_joint_range_rad=float(np.max(np.ptp(attained[:, :5], axis=0))) if len(attained) else 0.,
            prefix_censored_candidates=np.flatnonzero(~prefix_alive).tolist(),
            attained_q_after_prefix=attained.tolist(), duplicate_prefix_score_checks=duplicates,
            original_continued_kernel_bitwise=parity,
            all_suffixes='Same TT487 controller on each branch predicted public ball/body state; no independent candidate suffix',
            nominal_future_assumption='Exact p/v read from isolated nominal forecast, not actual future RGB',
            physical_earned_labels=0)

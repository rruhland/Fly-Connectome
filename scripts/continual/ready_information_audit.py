"""CL1941. Relaxed first-five authority and posterior chronology. Evaluator only."""
import argparse
from functools import lru_cache
from time import process_time

import numpy as np

from . import ready_information_trial as trial
from .ready_information_trial import agent, fit, source

OUTPUT = trial.ROOT/"audit.json"


@lru_cache(None)
def possible(signs):
    """Enumerate a superset of bounded rate histories by removing the joint energy budget.

    Keep each axis's requested direction, compulsory braking on quiet requests,
    discrete rate, rate change, position bound and sufficient stopping room.
    """
    u = np.zeros((1, 1), dtype=np.int8)
    for raw in signs:
        last = u[:, -1]
        p = u.sum(axis=-1)
        room = 34-np.abs(p)
        assert (room >= 0).all()
        lo = np.maximum(last-4, -np.minimum(8, np.minimum(34+p, (38+p)//2)))
        hi = np.minimum(last+4, np.minimum(8, np.minimum(34-p, (38-p)//2)))
        # Project every same-direction integer candidate. This includes braking
        # when the direction is unattainable and the budget would be binding.
        step = np.arange(9)*raw
        choices = np.clip(step[None], lo[:, None], hi[:, None])
        keep = np.ones_like(choices, dtype=bool)
        keep[:, 1:] = choices[:, 1:] != choices[:, :-1]
        i, j = np.nonzero(keep)
        u = np.column_stack((u[i], choices[i, j])).astype(np.int8)
    return u[:, 1:]


@lru_cache(None)
def positions(signs, axis):
    u = possible(signs)
    x = np.zeros((*u.shape, 3), dtype=float)
    x[:, :, axis] = u
    return agent.responses(x, fit.library())[:, :, axis]


def authority(q, goal):
    """Inform the grader of the full goal, future signs and exact arm at activation."""
    lower = np.zeros((len(q), 3, 3))
    for i, request in enumerate(q[:, :5]):
        for axis in range(3):
            signs = tuple(np.sign(request[:, axis]).astype(int))
            choices = possible(signs)
            assert (choices == request[:, axis]).all(axis=1).any()
            y = positions(signs, axis)
            lower[i, axis] = abs(y-goal[i, :5, axis, None]).mean(axis=1).min(axis=0)
    return lower.mean(axis=1)


def prepare_timeline(data):
    timeline = {}
    for role in ("learned", "fixed", "negative", "idle"):
        j = trial.ROLES.index(role)
        rows = np.array([np.array(data["panels"][k]["ready"]["mass"])[:, j] for k in fit.MODES])
        chosen = (rows+np.array([0., 1.e-12, 0.])).argmax(-1)
        correct = chosen == np.arange(3)[:, None, None, None]
        timeline[role] = dict(by_read=correct.mean(axis=(0, 1, 3)),
                              by_response=correct[:, :, -1].mean(axis=(1, 2)))
    return timeline


def run(data):
    plans = data["plans"]
    step = fit.library()
    q = np.array([p["request"] for p in plans])
    target = agent.responses(q, step)[..., 1]
    old = {v.tobytes() for v in fit.practice()[1]}
    lower = authority(q, target)
    result = dict(calibration=prepare_timeline(data))
    for task in ("table", "bounce"):
        mask = np.array([p["task"] == task for p in plans])
        active = q[mask]
        out = dict(inactive=(~active.any(axis=(1, 2))).sum(),
                   overlap=sum(x.tobytes() in old for x in active),
                   unique=len({x.tobytes() for x in active}), bounds=lower[mask])
        for j, k in enumerate(fit.MODES):
            row = data["panels"][k]
            diff = abs(np.array(row["y"])[mask]-target[mask, None]).mean(axis=-1)
            early = diff[:, :, :5].mean(axis=-1)
            floor = lower[mask, j]
            assert np.all(early >= floor[:, None]-1.e-9)
            out[k] = dict(lower=floor.mean(), possible=(floor <= 1.+1.e-9).sum(),
                          possible_gain=(early[:, 0] > floor+1.e-9).sum(),
                          roles={role: dict(early=early[:, i].mean(), active=diff[:, i, :16].mean(),
                                            hold=diff[:, i, 16:].mean(), by_read=diff[:, i].mean(0),
                                            changed_first=(np.array(row["u"])[mask, i, 0]
                                                           != active[:, 0]).any(-1).sum())
                                 for i, role in enumerate(trial.ROLES)})
        result[task] = out
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    result = run(source.read(trial.TRIAL))
    fit.save(OUTPUT, result, parser.parse_args().record)
    print(process_time())

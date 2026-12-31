"""CL1941. Train the preparation with simulated sensors and the readout on old table excerpts."""
import argparse
from itertools import permutations
from pathlib import Path
from time import process_time

import numpy as np

from . import motor_expression_trial as previous
from . import ready_information as agent
from .motor_expression_fit import lock, save
from .motor_expression_trial import source

ROOT = Path("artifacts/cl1941_ready_information")
ARCHIVE = Path("artifacts/cl1939_directional_response/results.json.gz")
FIT = ROOT/"practice.json"
PINS = ROOT/"practice.sha256"
MODES = ("lead", "signed", "delay")
FIXED = (1, 2, 2, 1, 0, 0, -1, -2, -2, -1)
SEED = 1941000


def library():
    if source.digest(ARCHIVE) != "e833c9a6f1ca3e5f7cc38d4dac82c221644f719b95ea1f4c33f48ba379f566c5":
        raise ValueError("Expected the CL1939 development library")
    responses = source.read(ARCHIVE)["curves"]
    return agent.sampled([responses[k] for k in MODES])


def pulse(v):
    return np.repeat(np.pad(np.array(v, float), (0, 24-len(v)))[:, None], 3, axis=1)


def candidates():
    shapes = sorted(set(permutations((1, 1, 2, 2))))
    for rise in shapes:
        for fall in shapes:
            for hold in range(1, 5):
                pattern = rise+(0,)*hold+tuple(-x for x in fall)
                yield pattern
                yield tuple(-x for x in pattern)


def preparation(step):
    rng = np.random.default_rng(SEED)
    n = 64
    phase = rng.uniform(-.5, .5, (n, 1, 3))
    noise = rng.normal(0., .12, (n, 24, 3))
    results = []
    for pattern in candidates():
        u = pulse(pattern)
        p = agent.responses(u, step)
        y = np.moveaxis(p, -1, 0)
        q = np.floor(y[:, None]+phase+noise+.5)
        belief = agent.probability(agent.calibrate(p, q))
        target = np.arange(3)[:, None, None]
        brier = np.sum((belief-np.eye(3)[:, None, None])**2, axis=-1).mean()
        jerk = np.linalg.norm(np.diff(u, n=2, axis=0, prepend=np.zeros((2, 3))))/np.linalg.norm(u)
        turns = previous.fit.score.signal(np.pad(y[:, :, None], ((0, 0), (1, 0), (0, 0), (0, 0))),
                                          u[None, :, None])["rapid"].sum()
        results.append(dict(pattern=list(pattern), correct=(belief.argmax(axis=-1)==target).mean(),
                            brier=brier, jerk=jerk, rapid=turns, loss=brier+.04*jerk+.01*turns))
    return dict(best=min(results, key=lambda v: v["loss"]),
                fixed=next(v for v in results if tuple(v["pattern"]) == FIXED), roster=results)


def bound_request(u):
    return source.trial.commands(np.zeros((8, 3)), np.array(u))[8:]


def practice():
    rows = source.read(previous.TRIALS)["panels"]["stable"]
    samples = [(r["key"], bound_request(r["requested"])) for r in rows if r["task"] == "T"]
    assert len(samples) == 48
    return [k for k, _ in samples], np.stack([u for _, u in samples])


def quality(issued, measured, target):
    """Arrays are offer, time, actor, axis. Positions exclude the initial state."""
    desired = np.diff(target, axis=1, prepend=np.zeros_like(target[:, :1]))
    err = abs(measured-target).mean(axis=-1)
    out = dict(early=err[:, :5].mean(1), active=err[:, :16].mean(1),
               hold=err[:, 16:].mean(1), full=err.mean(1))
    for name, x in (("issued", issued.cumsum(axis=1)), ("measured", measured)):
        s = previous.fit.score.signal(np.concatenate((np.zeros_like(x[:, :1]), x), axis=1), desired)
        for k in ("speed", "jerk", "rapid", "turns", "travel"):
            out[name+"_"+k] = s[k].sum(-1) if k in ("rapid", "turns") else s[k]
    return out


def evaluate(weights, request, step):
    n, k = len(request), len(weights)
    target = agent.responses(request, step)[..., 1]
    ids = np.repeat(np.arange(3), n)
    m = len(ids)
    request = np.broadcast_to(np.tile(request, (3, 1, 1))[:, None], (m, k, 31, 3))
    actor = agent.Rate(np.tile(weights, (m, 1)))
    mass = np.broadcast_to(np.eye(3)[ids, None, None], (m, k, 3, 3)).reshape(m*k, 3, 3)
    flat = request.reshape(m*k, 31, 3)
    steps = [actor.act(flat[:, j], mass, j >= 16) for j in range(31)]
    issued = np.stack(steps, axis=1).reshape(m, k, 31, 3)
    measured = agent.responses(issued, step)[np.arange(m), :, :, :, ids]
    x = quality(issued.transpose(0, 2, 1, 3), measured.transpose(0, 2, 1, 3),
                np.tile(target, (3, 1, 1))[:, :, None])
    return {key: value.mean(axis=0) for key, value in x.items()}


def train(u, step):
    rng = np.random.default_rng(SEED+3)
    baseline = {k: v[0] for k, v in evaluate(np.zeros((1, 9)), u, step).items()}
    center = np.r_[.5, np.zeros(8)]
    std = np.array([.25]+[.18]*8)
    trace = []
    for _ in range(15):
        w = rng.normal(center, std, (32, 9))
        w[0] = 0.
        w[1] = center
        metrics = evaluate(w, u, step)
        loss = metrics["early"]+.5*metrics["active"]+.6*metrics["hold"]
        for name in ("issued", "measured"):
            def rel(k):
                key = name+"_"+k
                return metrics[key]/max(1.e-8, baseline[key])
            loss += (.12*rel("jerk") + 4.*np.maximum(0., rel("jerk")-1.)
                     +.5*np.maximum(0., rel("rapid")-1.) + 8.*np.maximum(0., abs(rel("speed")-1.)-.04))
        loss += .1*np.maximum(0., metrics["measured_travel"]-baseline["measured_travel"])
        elite = np.argsort(loss)[:6]
        j = elite[0]
        trace.append(dict(w=w[j], loss=loss[j], **{k: v[j] for k, v in metrics.items()}))
        center = .25*center+.75*w[elite].mean(axis=0)
        std = np.maximum(.005, .25*std+.75*w[elite].std(axis=0))
        print(len(trace), round(loss[j], 4), round(process_time(), 2), flush=True)
    return dict(baseline=baseline, best=min(trace, key=lambda q: q["loss"]), trace=trace)


def run():
    step = library()
    prep = preparation(step)
    ids, u = practice()
    return dict(preparation=prep, fit=train(u, step), keys=ids)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    record = parser.parse_args().record
    lock(PINS, [ARCHIVE, ROOT/"PROTOCOL.md", __file__, agent.__file__, previous.TRIALS,
                previous.__file__, source.__file__, source.trial.__file__, previous.fit.score.__file__,
                previous.fit.__file__, source.sim.relative_inverse.__file__], record)
    data = run()
    save(FIT, data, record)
    print(data["preparation"]["best"], data["fit"]["baseline"], data["fit"]["best"], process_time())

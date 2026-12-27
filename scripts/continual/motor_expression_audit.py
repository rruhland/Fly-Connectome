"""CL1936. Reconstruct sensor predictions on the learner's own closed-loop trajectories."""
import argparse
from time import process_time

import numpy as np

from . import motor_expression_trial as trial
from . import motor_expression as motor
from . import split_load_trial as source

OUT = trial.ROOT/"audit.json"


def replay(rows, prior):
    trials = []
    for r in rows:
        if r["slot"] == 0:
            actor = source.model.JointMemory(prior)
            sensor = motor.Forecast()
        actor.begin()
        law = {k: np.array(v) for k, v in r["law"].items()}
        prefix = np.array(r["nominal"][:8])
        q = source.trial.plant(law, prefix, r["delay"], np.zeros(3))
        np.testing.assert_array_equal(q[-1], r["q"][0][1])
        for x, change in zip(prefix, np.diff(q, axis=0), strict=True):
            actor.predict(x, active=False)
            actor.observe(change)
        writes, readings = np.array(r["u"])[:, 1], np.array(r["q"])[:, 1]
        err, posterior = [], []
        for request, change in zip(writes, np.diff(readings, axis=0), strict=True):
            p = sensor.predict(actor, request)
            err.append(abs(np.stack([p[k] for k in ("level", "change", "corrected")])-change))
            sensor.observe(actor, change)
            posterior.append(actor.estimate()[:, -1])
        actor.finish()
        trials.append(dict(early=np.mean(err[:5], axis=0), all=np.mean(err, axis=0),
                           fifth=abs(posterior[4]-r["load"])))
    return trials


def cost(rows):
    """Show how often aggregate motion gains hide movement-specific costs."""
    issued = np.array([r["u"] for r in rows])
    position = np.concatenate([np.zeros_like(issued[:, :1]), issued.cumsum(1)], axis=1)
    measured = np.array([r["actual"] for r in rows])
    goal = np.array([r["target"] for r in rows])
    err = abs(np.floor(measured[:, 1:]+.5)-goal[:, 1:, None]).mean((1, 3))
    result = {}
    for name, tape in (("issued", position), ("measured", measured)):
        s = trial.fit.score.signal(tape, np.diff(goal, axis=1)[:, :, None])
        rapid = s["rapid"].sum(-1)
        result[name] = {}
        for j in (0, 2, 3, 8):
            reg = (rapid[:, 1] > rapid[:, j])
            jitter = s["jerk"][:, 1] > s["jerk"][:, j]+1.e-8
            faster = abs(s["speed"][:, 1]-s["speed"][:, j]) <= .05*s["speed"][:, j]+1.e-8
            gain = err[:, 1] < err[:, j]-1.e-8
            result[name][trial.ROLES[j]] = dict(extra_rapid=reg.sum(),
                fewer_rapid=(rapid[:, 1] < rapid[:, j]).sum(), higher_jerk=jitter.sum(),
                improved=gain.sum(), protected=(gain & ~reg & ~jitter & faster).sum())
    return result


def run(data):
    prior = source.old.prior(source.read(source.LIB)["models"]["broad"])
    practice = {np.array(r["u"])[:, 0].tobytes() for r in data["practice"]}
    report = {}
    for name, rows in data["panels"].items():
        trials = replay(rows, prior)
        sensors = {}
        for k, seq in (("all", trials), ("first", trials[::6]), ("second", trials[1::6]),
                       ("changed_second", trials[3::6]), ("restored", trials[4::6])):
            sensors[k] = dict(early=np.mean([r["early"] for r in seq], axis=(0, 2)),
                              all=np.mean([r["all"] for r in seq], axis=(0, 2)),
                              load5=np.mean([r["fifth"] for r in seq]))
        v = dict(sensors=sensors, motion=cost(rows), details=trials)
        if name == "stable":
            v["inactive"] = [(r["group"], r["order"], r["slot"], r["key"])
                             for r in rows if not np.any(r["requested"])]
            for task in "TB":
                subset = [r for r in rows if r["task"] == task]
                keys = [np.array(r["u"])[:, 0].tobytes() for r in subset]
                v[task] = dict(unique=len(set(keys)), overlap=sum(k in practice for k in keys),
                               clipped=sum(np.any(r["requested"] != np.array(r["u"])[:, 0])
                                           for r in subset))
        report[name] = v
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    data = source.read(trial.TRIALS)
    trial.fit.save(OUT, run(data), parser.parse_args().record)
    print("CPU", process_time())

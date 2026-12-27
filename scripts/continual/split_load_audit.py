"""CL1928 post hoc audit of load evidence and forecast quality on common raw commands."""
import argparse
import json
from time import process_time

import numpy as np

from . import split_load_trial as study
from . import split_load_blend as blend

OUT = study.ROOT/"audit.json"


def assess(rows, prior):
    """The fifth posterior is saved before transmission of any subsequent requests."""
    records = []
    for r in rows:
        if r["slot"] == 6:
            continue
        if not r["slot"]:
            actor = blend.Blend(prior, "full")
        u = np.vstack([r["prefix"], np.array(r["u"])[:, 0]])
        law = {k: np.asarray(v) for k, v in r["law"].items()}
        q = study.trial.plant(law, u, r["delay"], np.array(r["load"]))
        start = len(r["prefix"])
        np.testing.assert_array_equal(q[start:], np.array(r["q"])[:, 0])
        actor.begin()
        errors = []
        for j, (step, delta) in enumerate(zip(u, np.diff(q, axis=0), strict=True)):
            actor.predict(step, active=j >= start)
            if start <= j < start+5:
                errors.append(abs(actor.pair-delta))
            actor.observe(delta)
            if j == start+4:
                posterior = np.stack([actor.split.estimate()[:, -1],
                                      actor.original.estimate()[:, study.old.HISTORY:].sum(axis=1)])
        actor.finish()
        records.append(dict(group=r["group"], slot=r["slot"], change_mae=np.mean(errors, axis=0),
                            estimate=posterior, offset_mae=abs(posterior-r["load"]),
                            endpoint_mae=abs(posterior-(q[-1]-u.sum(0)))))
    return records


def summary(rows):
    result = {}
    for k in ("change_mae", "offset_mae", "endpoint_mae"):
        scores = np.array([r[k] for r in rows])
        result[k] = scores.mean((0, 2))
        result[k+"_split_wins"] = (scores[:, 0] < scores[:, 1]).sum()
    offset = np.array([r["offset_mae"] for r in rows])
    for reason in ("change_mae", "endpoint_mae"):
        # Hindsight diagnostic per movement and joint. Neither outcome selects actions.
        metric = np.array([r[reason] for r in rows])
        better = metric.argmin(axis=1, keepdims=True)
        chosen = np.take_along_axis(offset, better, axis=1)
        other = np.take_along_axis(offset, 1-better, axis=1)
        result[reason+"_hindsight"] = dict(selected=chosen.mean(), opposite=other.mean(),
                                            better=(chosen < other).sum(), worse=(chosen > other).sum())
    return result


def run(primary, secondary):
    prior = study.old.prior(study.read(study.LIB)["models"]["broad"])
    report = {}
    for name, group in primary["panels"].items():
        rows = assess(group, prior)
        movement = {}
        for task in ("T", "B"):
            chosen = [r for r in group if r["slot"] != 6 and r["task"] == task]
            changed = sum(int(np.any(r["requested"] != np.array(r["u"])[:, 0])) for r in chosen)
            movement[task] = dict(n=len(chosen), bounded=changed, keys=len({r["key"] for r in chosen}),
                                  tapes=len({np.array(r["u"])[:, 0].tobytes() for r in chosen}))

        def error(history):
            return np.array([abs(np.array(r["q"])[1:, 1]-np.array(r["target"])[1:]).mean()
                             for r in history if r["slot"] != 6]).reshape(12, 6)

        delta = error(secondary["panels"][name])-error(group)
        report[name] = dict(details=rows, summary=summary(rows), requests=movement,
                            worst_blend_increase=max(np.delete(delta, h, axis=0).mean() for h in range(12)))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    options = parser.parse_args()
    study.verify()
    d = run(study.read(study.RESULT), study.read(blend.RESULT))
    raw = study.trial.encode(d, indent=2)
    if options.record:
        with OUT.open("xb") as f:
            f.write(raw)
    else:
        assert OUT.read_bytes() == raw
    print(json.dumps({n: v["summary"] for n, v in json.loads(raw).items()}, indent=2))
    print("CPU", process_time())

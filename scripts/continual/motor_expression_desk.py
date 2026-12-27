"""CL1936 post hoc. Does the sensor readout need a remembered arm?"""
import argparse
from copy import deepcopy
from time import process_time

import numpy as np

from . import motor_expression_trial as trial
from . import motor_expression as motor
from . import split_load_trial as source

OUT = trial.ROOT/"desk_controls.json"


def run():
    raw = source.read(source.SOURCE)["desk"]
    prior = source.old.prior(source.read(source.LIB)["models"]["broad"])
    saved = source.read(trial.TRIALS)["desk"]
    records = []
    for r, s in zip(raw, saved, strict=True):
        records.append(dict(id=r["id"], actual=s["actual"], predictions=dict(
            cl1867=s["predictions"]["cl1867"], full=s["predictions"]["carry_corrected"])))
    for role in ("replicate", "frozen", "cold_arm", "no_arm", "age_only", "misaligned"):
        arm, sensor = source.model.JointMemory(prior), motor.Forecast()
        for r, target in zip(raw, records, strict=True):
            frozen = role == "frozen" and r["id"] >= 51
            if role == "cold_arm":
                arm = source.model.JointMemory(prior)
            m, f = deepcopy((arm, sensor)) if frozen else (arm, sensor)
            m.begin()
            seq = []
            for step, change in zip(r["u"], np.array(target["actual"]), strict=True):
                f.predict(m, step)
                if role in ("no_arm", "age_only"):
                    f.features[:, 1] = 0.
                    f.delta.fill(0.)
                if role == "age_only":
                    f.features[:, 2:] = 0.
                f.out = f.delta.copy()
                if f.age < 8:
                    f.out += (f.mean[f.age]*f.features).sum(1)
                p = f.out.copy()
                if role == "misaligned" and f.age < 8:
                    p = f.delta+(f.mean[(f.age+4) % 8]*f.features).sum(1)
                seq.append(p)
                f.observe(m, change)
            m.finish()
            if role == "replicate":
                np.testing.assert_array_equal(seq, target["predictions"]["full"])
            else:
                target["predictions"][role] = seq
    early = {}
    score = source.recorded(records[10:])
    for name in score:
        errs = np.array([abs(np.array(r["predictions"][name])[:5]-np.array(r["actual"])[:5]).mean()
                         for r in records[10:]])
        early[name] = errs
    for name, values in early.items():
        diff = values-early["full"]
        score[name]["omit"] = min(np.delete(diff, i).mean() for i in range(8))
    return dict(recordings=records, held=score, first=source.recorded(records[:1]),
                initial_later=source.recorded(records[10:11]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    data = run()
    trial.fit.save(OUT, data, parser.parse_args().record)
    for k, v in data["held"].items():
        print(k, v["early"], v["shoulder_sign"], v["omit"])
    print("CPU", process_time())

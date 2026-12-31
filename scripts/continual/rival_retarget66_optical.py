"""CL2066. Cross the source of the teaching signal with the displacement correction."""
import gzip
import json
from pathlib import Path
from time import process_time
from copy import deepcopy

import numpy as np

from . import rival_retarget66_read as records
from .rival_clock38_history import checked, save
from .rival_retarget66_read import ROOT, PRACTICE, player, transit, K, pins

PLAN = ROOT/"OPTICAL.md"
OUTPUT = ROOT/"optical.json"
PAIRS = {"standard": ("first", "early"), "later": ("first", "late"),
         "clock": ("bounded", "late"), "input": ("corrected", "early"),
         "carry": ("corrected", "late")}


def measure(models, f, data):
    bounded = f.copy()
    if .735 < bounded[2] < .9:
        bounded[2] = .735
    # Each model receives just the first five observations at prediction.
    prefix = data[:K+1]
    keys = dict(first=transit.glimpse(f, prefix), bounded=transit.glimpse(bounded, prefix),
                corrected=player.glimpse(f, prefix))
    prediction = {name:models[name].predict(keys[key]) if keys[key] is not None else None
                  for name, (key, _) in PAIRS.items()}
    early = next((x for i, packet in enumerate(data)
                  if (x:=transit.teacher(i,packet)) is not None), None)
    late = transit.cam.measurement(data)
    targets = dict(early=early, late=late[1] if late is not None else None)
    for name, (key, teacher) in PAIRS.items():
        models[name].learn(keys[key], targets[teacher])
    return prediction


def run():
    files = {Path(__file__), PLAN}
    history = checked(records.EVIDENCE, files)
    prior = {name:transit.Readout() for name in PAIRS}
    for g in json.loads(gzip.decompress(PRACTICE.read_bytes()))["games"]:
        for _, _, _, f, packets, _, _ in records.offers(g, True):
            measure(prior, f, packets)
    errors = {k:[] for k in PAIRS}
    counts = {}
    for panel, folder in records.SOURCE.items():
        models = deepcopy(prior)
        check = iter(history["panels"][panel])
        for i, g in enumerate(records.games(folder, panel, files)):
            for p, j, _, f, packets, _, _ in records.offers(g):
                row = next(check)
                assert row["index"] == [i, p, j]
                pred = measure(models, f, packets)
                for k in ("standard", "carry"):
                    np.testing.assert_array_equal(pred[k], row["estimates"][k])
                for k, value in pred.items():
                    if row["teacher"] is not None:
                        y = row["fixed"] if value is None else value
                        errors[k].append(np.abs(np.subtract(y, row["teacher"])))
        assert next(check, None) is None
        counts[panel] = {k:m.n-prior[k].n for k,m in models.items()}
    mae = {k:np.mean(e, axis=0).tolist() for k,e in errors.items()}
    result = dict(mae=mae, updates=counts, cases=len(errors["carry"]), pairs=PAIRS,
                  practice={k:m.n for k,m in prior.items()}, cpu=process_time(), pins=pins(files))
    save(OUTPUT, result)
    print(mae, result["cpu"])


if __name__ == "__main__":
    run()

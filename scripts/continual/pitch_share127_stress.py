"""Measured trajectory sensitivity to reaction strength. No fitting or control."""
from pathlib import Path
from time import process_time

import numpy as np

from .pitch_share127_fit import ROOT, src, rig
from . import pitch_share127 as motor

REACTIONS = (-.25, .42, .65, .85)


def replay(record, strength):
    law = rig.body.bodies()["coupled"].copy()
    law[7] = strength
    body = rig.body.Clock(law)
    positions, previous = [motor.ZERO], motor.ZERO
    for i, (ack, target) in enumerate(zip(record.acknowledged, record.issued, strict=True)):
        body.step(previous, ack-record.sampled[i])
        positions.append(body.step(target, record.sampled[i+1]-ack))
        previous = target
    return np.array(positions)


def turns(q):
    v = np.diff(np.rint(q), axis=0)
    sharp = (v[:-1]*v[1:] < 0) & (np.minimum(abs(v[:-1]), abs(v[1:])) >= 2)
    return [(int(i+1), int(j), int(v[i+1, j] > 0)) for i, j in np.argwhere(sharp)]


def summarize(records, start):
    actual = []
    for j, tape in enumerate(records, start):
        actual.extend((j, *r) for r in turns(tape.positions))
    conditions = []
    for reaction in REACTIONS:
        events, errors, controls, variation = [], [], [], []
        for j, tape in enumerate(records, start):
            predictions = replay(tape, reaction)
            events.extend((j, *r) for r in turns(predictions))
            errors.extend(predictions[1:]-tape.positions[1:])
            a = np.diff(np.rint(predictions), n=2, axis=0)
            controls.append(-a[:, 0]@a[:, 1])
            variation.append(a[:, 1]@a[:, 1])
        exact = [r for r in events if r in actual and r[2] == 0]
        near = [r for r in actual if r[2] == 0 and any(
            e[0] == r[0] and e[2:] == r[2:] and abs(e[1]-r[1]) <= 1 for e in events)]
        error = abs(np.array(errors))
        conditions.append(dict(strength=reaction, index=sum(controls)/sum(variation), exact=exact,
             near=near, all=events, mae=error.mean(), axes=error.mean(axis=0).tolist()))
    return dict(measured=actual, conditions=conditions)


def main():
    t = process_time()
    paths = src.records()
    earlier, later = summarize(paths[:10], 41), summarize(paths[10:], 51)
    for result in later["conditions"]:
        print(result["strength"], round(result["index"], 3), round(result["mae"], 3),
              len(result["exact"]), len(result["near"]), len(result["all"]))
    files = {Path(__file__), Path(motor.__file__), Path(src.data.__file__), Path(rig.body.__file__),
             Path(src.__file__), rig.BODIES, ROOT/"TRANSFER.md"}
    src.write(ROOT/"reaction.json", dict(earlier=earlier, later=later, files=src.pin(files),
                                         cpu=process_time()-t))


if __name__ == "__main__":
    main()

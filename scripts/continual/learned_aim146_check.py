"""Independently replay public decisions and the mechanical approach to expiry."""
from unittest.mock import patch
from pathlib import Path
from time import process_time
import json

import numpy as np

from .learned_aim146_lab import (sample, audit, rig, read, prior, inputs, PROFILES,
                                fast, base, ROOT, delivery, STEPS)

CHECK = ROOT/"check.json"


def actions(rows, memory, weights, player, reference, pair):
    ticks = np.flatnonzero(rows[:,0])
    indices = iter(ticks)
    arrived = None
    raw = audit.motor.raw

    def readback(w, requested, rate, ref, q, dq, age):
        nonlocal arrived
        now = next(indices)
        if rows[now,1]:
            arrived = now
        if arrived is None:
            raise ValueError("missing cue")
        u = raw(w, requested, rate, ref, q, dq, (now-arrived)/30.)
        inner = fast.projection(u, ref, rate, pair)
        return fast.projection(inner, ref+reference, rate, pair)

    # Repetition of the inner projection in audit.actions must leave the
    # proposed movement unchanged. Verify both bounds in the mechanical replay.
    with fast.scope(pair), patch.object(audit.motor, "raw", readback):
        count = audit.actions(rows, memory, weights, "carry", player, pair)
    assert count == len(ticks)
    return count


def mechanical(d, i, j, rows, scores, target, pair):
    court = rig.Court(d.p[i,j],d.k[i],target,**base.config(d,i))
    settled = np.rint(court.offset[0])
    np.testing.assert_array_equal(rows[0,8:11], settled-target)
    ref = rows[:,14:17]
    rate = rows[:,23:26]
    np.testing.assert_array_equal(ref[0], np.zeros(3))
    np.testing.assert_array_equal(ref[1:], (ref+rate)[:-1])
    for shift in (0, target):
        assert np.max(np.abs(ref+rate+shift)) <= 34
        active = rows[:,0] > 0
        np.testing.assert_array_equal(rate[active], fast.projection(
            rate[active], ref[active]+shift, rows[active,17:20], pair))
    seq = np.zeros((STEPS+15,5))
    seq[:STEPS,1:4] = ref+rate
    seq[STEPS:] = seq[STEPS-1]
    dense = court.advance(seq[None],dense=True)[0]
    q = np.rint(dense[:STEPS-1,-1,2:5]+court.offset)-target
    np.testing.assert_array_equal(q,rows[1:,8:11])
    end = int(scores[14])
    assert end > 0
    active = dense[:end]
    hits = audit.c.contacts(active)
    heights = audit.play.lift.common_heights(active, audit.c)
    for k,threshold in enumerate((.045,.025,.050),1):
        assert scores[k] == audit.play.lift.streak(hits,heights,threshold)
    held = dense[end-1:end+15]
    z = held.reshape(-1,26)[21:,8]
    lo,hi = sorted((z[0], z[-1]))
    np.testing.assert_allclose(scores[19:23], [
        abs(rate[end-1]).max(), abs(np.diff(z)).sum()*1000.,
        abs(np.diff(held[:,-1,2:5],axis=0)).sum(), 1000.*max(z.max()-hi,lo-z.min())],
        rtol=0.,atol=2.e-10)
    return int(np.any(settled != target))


def verify(name, weights):
    pair = PROFILES[name]
    d = prior.sample(2146001,8,3,True)
    old = (prior.run(d,weights,trace=True) if name == "middle"
           else fast.run(d,weights[:48],trace=True,profile=pair))
    zero = np.zeros((8,3))
    memory = np.zeros((8,10))
    for j in range(3):
        scores, rows = sample(d,j,weights,name,zero,memory)
        for value, reference in zip((scores[:,:old[0].shape[-1]],rows,memory),old,strict=True):
            np.testing.assert_array_equal(value,reference[0,:,j])
    counts = dict(active=0, trials=0, offsets=0, observed=0, neutral=24)
    rng = np.random.default_rng(2146002)
    players = [audit.old.motor.Skill(weights[:48]) for _ in range(8)]
    memory.fill(0.)
    for j in range(3):
        offsets = rng.integers(-16,17,(8,3))
        scores, tape = sample(d,j,weights,name,offsets,memory)
        for i,rows in enumerate(tape):
            counts["active"] += actions(rows,memory[i],weights,players[i],offsets[i],pair)
            counts["offsets"] += mechanical(d,i,j,rows,scores[i],offsets[i],pair)
            counts["trials"] += 1
            counts["observed"] += int(read(rows) is not None)
    return counts


def main():
    start = process_time()
    files = {Path(__file__)}
    models = inputs(files)
    counts = {name:verify(name,weights) for name,weights in models.items()}
    print(counts,flush=True)
    with CHECK.open("x") as f:
        json.dump(dict(results=counts,pins=delivery.pins(files),cpu=process_time()-start),
                  f,indent=2,allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()

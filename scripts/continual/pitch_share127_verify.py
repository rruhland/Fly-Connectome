"""Replay the direct drive in Python on scalar observations, no native player."""
from pathlib import Path
from time import process_time
import json

import numpy as np

from . import pitch_share127_train as lesson, ready_clock92_panel as ref
from .pitch_share127_train import fit, ROOT
from .pitch_share127_fit import motor, rig, run, fast
from .field_session import Cue


def verify(d, weights, mode):
    labels, tape, end = run(d, weights, mode, trace=True)
    np.testing.assert_array_equal(labels, run(d, weights, mode))
    count = turns = trajectories = 0
    for k, w in enumerate(weights):
        for i in range(len(d.p)):
            history = motor.Evidence()
            for j in range(len(d.p[i])):
                trajectories += 1
                model = dict(ref.settings(), coordination=(w, history, mode))
                agent = motor.Actor(model, ref.active.Curve())
                rows = tape[k, i, j]
                for row in rows:
                    on, fresh, h, v, x, dx, _, t = row[:8].tolist()
                    if not on:
                        assert not row[23:].any()
                        continue
                    q, dq, pos, rate = row[8:20].reshape(4, 3).tolist()
                    agent.screen.fresh, agent.screen.speed = fresh, dx
                    agent.rate = tuple(rate)
                    change = agent._infer(pos, q, dq, Cue(t, h, v, 0., x, dx))
                    step = tuple(round(r/ref.sim.TICK) for r in change[1:4])
                    assert step == tuple(row[23:])
                    assert max(abs(a-b) for a, b in zip(step, rate)) <= 4
                    agent.when = 0.
                    agent.pending = (0.,)*5
                    agent.accept(ref.active.reader.Receipt(change, .008, True, False, False, False, True))
                    count += 1
                if mode in ("carry", "reverse"):
                    history = agent.load.evidence
                assert (history.cross, history.energy, history.n) == tuple(end[k, i, j, [0, 1, 9]])
                court = rig.Court(d.p[i, j], d.k[i], [0.]*3, **fast.config(d, i))
                u = np.zeros((1, fast.N, 5))
                u[0, :, 1:4] = rows[:, 14:17]+rows[:, 23:26]
                dense = court.advance(u, dense=True)[0]
                q = np.rint(dense[:, -1, 2:5])
                np.testing.assert_array_equal(q[:-1], rows[1:, 8:11])
                y = labels[k, i, j]
                full = dense[:int(y[14])]
                c, lift = rig.c, rig.play.lift
                hits = c.contacts(full)
                heights = lift.common_heights(full, c)
                for threshold, ix in ((.045, 1), (.025, 2), (.050, 3)):
                    assert y[ix] == lift.streak(hits, heights, threshold)
                v = np.diff(q[:int(y[14])+5], axis=0, prepend=np.zeros((1, 3)))
                sudden = (v[:-1]*v[1:] < 0) & (np.minimum(abs(v[:-1]), abs(v[1:])) >= 2)
                np.testing.assert_array_equal(y[19:22], sudden.sum(axis=0))
                turns += int(sudden.sum())
                a = np.diff(v, axis=0, prepend=np.zeros((1, 3)))
                jerk = np.diff(a, axis=0, prepend=np.zeros((1, 3)))
                assert ((jerk**2).sum(), (v**2).sum()) == tuple(y[15:17])
    return dict(offers=trajectories, reads=count, turns=turns)


def calibration():
    from . import motion_school122_panel as earlier
    import gzip
    def measures(q, v=None):
        q = np.array(q)
        signs = np.diff(q, axis=0)
        acc = np.diff(signs, axis=0)
        up = np.sum((signs[:-1]*signs[1:] < 0) &
                    (np.minimum(abs(signs[:-1]), abs(signs[1:])) >= 2), axis=0)
        row = [-acc[:, 0]@acc[:, 1], acc[:, 1]@acc[:, 1], *up, len(q)]
        if v is not None:
            row += [*np.sum(abs(v)==8, axis=0), *np.sum(abs(v.cumsum(axis=0))==34, axis=0),
                    *np.sum(abs(np.diff(v, axis=0))==4, axis=0)]
        return [int(a) for a in row]
    records = [measures(p.positions) for p in fit.src.records()]
    virtual, files = [], set()
    for i in range(8):
        path = earlier.path("desk", i)
        result = json.load(gzip.open(path))
        files.add(path)
        for item in result["trials"]:
            record = item["paths"][item["roles"]["earlier"]["index"]]["record"]
            if not record or record["active"] is None:
                continue
            count = earlier.active.base.counts
            rows = [r for r in record["exchanges"] if r["wrote"] or r.get("retained")]
            u = [count(r["issued"], r["ref"])[1:4] for r in rows]
            q = [count(r["q"], rows[0]["q"])[1:4] for r in rows]
            virtual.append(measures(q, np.array(u)))
    return dict(measured=records, simulated=virtual, files=fit.src.pin(files))


def main():
    start = process_time()
    models = [lesson.load(a)[0] for a in lesson.ROLES]+[np.zeros(fit.W)]
    results = {}
    for i, role in enumerate(fast.MODES):
        results[role] = verify(lesson.batch(2127880+i, 4, 3, True), models, role)
        print(role, results[role], flush=True)
    audit = calibration()
    files = {ROOT/(a+".npz") for a in lesson.ROLES} | {Path(__file__)}
    fit.src.write(ROOT/"verification.json", dict(results=results, **audit,
        pins=fit.src.pin(files), ready=ref.pins(), cpu=process_time()-start))


if __name__ == "__main__":
    main()

"""Independent scalar action and field checks on the practice draws and Ready histories."""
import gzip
import json
from dataclasses import asdict

import numpy as np

from . import motion_school122_panel as panel
from .motion_school122_panel import fit, body, prior, active, sim, physics, MODES
from .field_session import Cue

rig = physics.rig
c, lift = rig.c, rig.play.lift


def verify_practice(model):
    # Exercise every final readout under both types of acquisition dynamics.
    count = total = 0
    for k, key in enumerate(fit.FAMILIES):
        d = fit.course(2122700+k, 2, 2, **fit.setup(key))
        y, tape, _ = fit.trial(d, panel.weights(), trace=True)
        np.testing.assert_array_equal(y, fit.trial(d, panel.weights()))
        for a, w in enumerate(panel.weights()):
            for i in range(2):
                for j in range(2):
                    total += 1
                    actor = active.Actor(body.install(model, w), active.Curve())
                    history = tape[a, i, j]
                    for row in history:
                        on, fresh, h, v, x, dx, _, t = row[:8].tolist()
                        q, dq, ref, rate = row[8:20].reshape(4, 3).tolist()
                        if not on:
                            assert not row[23:].any()
                            continue
                        actor.screen.fresh, actor.screen.speed = fresh, dx
                        actor.rate = tuple(rate)
                        action = actor._infer(ref, q, dq, Cue(t, h, v, 0., x, dx))
                        step = tuple(round(r/sim.TICK) for r in action[1:4])
                        assert step == tuple(row[23:])
                        # The synthetic practice field fully acknowledges
                        # every bounded pitch step. Reissue that same target.
                        actor.when = 0.
                        actor.pending = (0.,)*5
                        actor.accept(active.reader.Receipt(action, .008, True, False, False, False, True))
                        count += 1
                    field = rig.Court(d.p[i, j], d.k[i], [0.]*3, **fit.fast.config(d, i))
                    u = np.zeros((1, len(history), 5))
                    u[0, :, 1:4] = history[:, 14:17]+history[:, 23:26]
                    full = field.advance(u, dense=True)[0]
                    np.testing.assert_array_equal(np.rint(full[:-1, -1, 2:5]), history[1:, 8:11])
                    labels = y[a, i, j]
                    samples = full[:int(labels[-1])]
                    hits = c.contacts(samples)
                    heights = lift.common_heights(samples, c)
                    for threshold, slot in ((.045, 1), (.025, 2), (.050, 3)):
                        assert labels[slot] == lift.streak(hits, heights, threshold)
    return dict(trajectories=total, issued=count)


def response(p, law, row):
    record = row["record"]
    world = physics.Field(p, law=law)
    active_rows = []
    final = record["terminal_feedback"]
    for r in record["exchanges"]+([final] if final else []):
        enc, _ = world.read(max(0., r["sampled"]))
        assert (p[:5]+np.r_[0., np.rint(enc), 0.]*sim.TICK).tolist() == r["q"][:5]
        if r.get("wrote") or r.get("retained"):
            ref = active.base.counts(r["issued"][:5], record["home"])
            assert not ref[0] and not ref[-1]
            world.receive(r["ack"], ref[1:4])
            active_rows.append((r["ack"], ref))
    grade = sim.grade(world, record, row["until"])
    assert all(v == row[k] for k, v in grade.items())
    full = world.samples[:world.count+1]
    dense = full[1:1+grade["markers"]]
    hits = c.contacts(dense)
    heights = lift.common_heights(dense, c)
    scores = [lift.streak(hits, heights, h) for h in (.025, .045, .050)]
    assert scores[1] == row["power"]
    # Uniform 30 Hz observations of both references and measured motion.
    t = np.arange(1, 61)/30.
    q = np.vstack((np.zeros(5), full[full[:, 0].searchsorted(t+1e-10, side="right")-1, c.Q]))
    u = np.zeros_like(q)
    if active_rows:
        ack, steps = zip(*active_rows)
        commands = np.vstack((np.zeros(5), steps))
        assert np.max(abs(commands)) <= 34
        rate = np.diff(commands, axis=0)
        assert np.max(abs(rate)) <= 8
        assert np.max(abs(np.diff(rate, axis=0, prepend=np.zeros((1, 5))))) <= 4
        u[1:] = commands[np.searchsorted(ack, t, side="right")]
    both = np.stack((u, q))
    check = rig.play.s.audit.motion(both)
    np.testing.assert_array_equal(row["motion"], check)
    # Same 500 ms after expiry as CL2092. A still encoder is not a still blade.
    end = row["until"] if active_rows else 0.
    held = full[full[:, 0].searchsorted(end+np.arange(16)/30.+1e-10, side="right")-1, c.Q]
    a, b = np.minimum(held[0], held[-1]), np.maximum(held[0], held[-1])
    excursion = np.maximum(0., np.maximum(a-held.min(axis=0), held.max(axis=0)-b))
    axes = np.stack([rig.play.s.audit.motion(both[:, :, [j]]) for j in range(5)], axis=1)
    return dict(scores=scores, axes=axes.tolist(), travel=abs(np.diff(held, axis=0)).sum(0).tolist(),
                excursion=excursion.tolist(), speed2=hits[1][0] if len(hits) > 1 else None,
                speed3=hits[2][0] if len(hits) > 2 else None)


def read(mode, i, checks):
    blob = json.load(gzip.open(panel.path(mode, i)))
    assert checks == blob["pins"] and mode == blob["mode"] and i == blob["i"]
    return blob


def align(first, second):
    """Check equal public prefixes, then actual differing targets and measurements."""
    if first is second:
        return None
    assert first["start"] == second["start"]
    a, b = first["steps"], second["steps"]
    for n, (s, t) in enumerate(zip(a, b)):
        assert s.observation == t.observation
        if s.receipt != t.receipt:
            assert s.receipt.issued != t.receipt.issued
            break
    else:
        assert len(a) == len(b) and first["scores"] == second["scores"]
        return None
    moved = next((m for m, (s, t) in enumerate(zip(a, b))
                  if s.observation.time == t.observation.time and s.observation.q != t.observation.q), None)
    assert moved is None or moved > n
    return dict(read=n+1, time=a[n].observation.time, measured=None if moved is None else moved+1)


def audit(mode, i, document, model):
    params, _, config = panel.room(mode, i)
    ref = None
    if mode in ("desk", "render"):
        name = "mjpg" if mode == "render" else "proxy"
        ref = json.load(gzip.open(prior.ROOT/f"{name}-{i}.json.gz"))["groups"]
    players = {k: panel.Session(k) for k in MODES}
    groups = {k: [] for k in MODES}
    reads = paths = 0
    for j, scene in enumerate(document["trials"]):
        checked = {}
        for k, actor in players.items():
            test = scene["roles"][k]
            index = test["index"]
            assert test["choice"] == actor.choice
            assert test["before"] == json.loads(json.dumps(asdict(actor.curve)))
            row = scene["paths"][index]
            if ref is not None and k in ("earlier", "fixed"):
                old = ref["ready" if k == "earlier" else "frozen"][j]
                assert all(row[key] == old[key] for key in row), (mode, i, j, k)
            if index not in checked:
                paths += 1
                if row["record"]:
                    metric = response(params[j], config[j][0], row)
                    attempt = active.reader.parse(row["record"])
                    moving = [s for s in attempt.steps if s.receipt and s.observation.active]
                    holds = [(o, b) for o, r, b in attempt.transitions() if r.retained]
                    metric.update(active=len(moving), reads=len(row["record"]["exchanges"]),
                                  steps=attempt.steps, retained=len(holds),
                                  moving=sum(o.q != b.q for o, b in holds), start=row["start"],
                                  motion=row["motion"], held=row["held"], end=row["end"])
                else:
                    metric = dict(scores=[0]*3, axes=np.zeros((2, 5, 4)).tolist(), travel=[0.]*5,
                        excursion=[0.]*5, active=0, steps=[], retained=0, moving=0, start=None,
                        reads=0, held=0., motion=[[0.]*4]*2, end=row["end"], speed2=None, speed3=None)
                checked[index] = metric
            expected = {}
            if row["record"]:
                offer = body.install(model, panel.weights()[actor.choice])
                replay = active.replay(row["record"], offer, actor.curve)
                sim.verify(replay)
                reads += len(replay.proposals)
                expected = actor.next(replay)
            assert json.loads(json.dumps(expected)) == test["lesson"]
            assert test["after"] == json.loads(json.dumps(asdict(actor.curve)))
            groups[k].append(dict(checked[index], i=i, j=j, choice=test["choice"], lesson=expected))
        assert len(checked) == len(scene["paths"])
    return groups, dict(paths=paths, reads=reads)

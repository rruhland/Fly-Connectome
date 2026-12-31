"""Independent scalar audit of the public rate readout, grades and clocked field."""
from collections import Counter
from functools import lru_cache
from inspect import getsource
from math import floor
from textwrap import dedent
from unittest.mock import patch
import gzip
import json

import numpy as np

from . import clock_power132_panel as panel, rehearsal114 as shadow, rehearsal114_build as build
from .clock_power132_panel import source, clock, ROLES
from .clock_power132 import physics, stream, reader, C, TICK


@lru_cache(maxsize=3)
def controller(profile):
    if profile not in clock.PROFILES:
        raise ValueError("unsupported rate range")
    limit, jerk = profile
    code = dedent(getsource(shadow.Actor.predict))
    mark = "max(map(abs, self.rate)) > 8"
    assert code.count(mark) == 1
    isolated = {}
    exec(code.replace(mark, mark[:-1]+str(limit)), vars(shadow).copy(), isolated)
    class Player(shadow.Actor):
        predict = isolated["predict"]
    def bound(value, ref, rate):
        def room(left):
            return min(left, floor((left+jerk)/2.))
        low = max(-limit, rate-jerk, -room(34.+ref))
        high = min(limit, rate+jerk, room(34.-ref))
        return min(high, max(low, round(value)))
    return Player, bound


@lru_cache(maxsize=1)
def frozen():
    return build.settings()


def reissue(role, before, lesson, result, attempt):
    """The history enters as model weights. No trial result enters an observation."""
    assert before == lesson["before"]
    models, original, _, _ = panel.materials()
    w, mode, profile = source.recipe(role, models, original)
    player, bound = controller(profile)
    memory = shadow.Memory(face=tuple(before))
    actor = player(dict(frozen(), face=w.tolist()), memory, "face_only")
    actor.drive.memory.mode = mode
    count = 0
    exchanges = result["record"]["exchanges"]
    with patch.object(shadow.base, "_bound", bound):
        for n, step in enumerate(attempt.steps):
            obs, receipt = step.observation, step.receipt
            gap = bool(receipt and exchanges[n].get("idle_gap", False))
            req = actor.predict(shadow.public(obs), idle_gap=gap)
            count += 1
            if receipt is None:
                assert req.ended and req.reason == "expired" and not any(req.change)
                continue
            assert req.enabled == obs.active and not req.ended
            assert tuple(a+b for a, b in zip(obs.ref, req.change, strict=True)) == receipt.issued
            actor.accept(receipt)
    assert actor.trigger == lesson["cue"]
    assert actor.drive.errors == lesson["errors"]
    after = before
    if attempt.eligible and mode not in ("frozen", "reset"):
        after = actor.drive.memory.save()
    assert after == lesson["after"]
    return after, count


def rapid(x):
    if len(x) < 3:
        return [0]*3
    delta = np.diff(np.rint(x), axis=0)
    a, b = delta[:-1], delta[1:]
    return ((a*b < 0) & (np.minimum(abs(a), abs(b)) >= 2)).sum(axis=0).tolist()


def recover(p, config, j, row, attempt):
    doc = row["record"]
    world = physics.Field(p, tool=config.get("tool", "desk_pitch"), law=config["law"])
    cadence = stream.Cadence(config.get("schedule", "ready"), j)
    q, target, ack, times = [], [], [], []
    for n, step in enumerate(attempt.steps):
        o, r = step.observation, step.receipt
        absolute = doc["exchanges"][n] if r else doc["terminal_feedback"]
        t = absolute["sampled"]
        assert abs(t-cadence.now) < 1.e-9
        encoder, _ = world.read(max(0., t))
        assert (p[:5]+np.r_[0., np.rint(encoder), 0.]*TICK).tolist() == list(o.q)
        if r is None:
            continue
        if o.active:
            stages = cadence.stages(r.wrote)
            delay = config["extra_write"] if r.wrote else 0.
            assert abs(t+sum(stages)+delay-absolute["ack"]) < 1.e-10
            u = shadow.counts(r.issued, doc["home"])[1:4]
            world.receive(absolute["ack"], u)
            times.append(t)
            ack.append(absolute["ack"])
            target.append(u)
            q.append(np.rint(encoder).tolist())
        raw = [reader.Frame(s, d, None, None, None, None, None, False, None)
               for s, d in [(f.stamp+cadence.first, f.processed+cadence.first) for f in o.frames]]
        cadence.next(raw, o.active)
    assert (cadence.extended, cadence.replaced) == (row["extended"], row["substituted_timing"])
    assert row["eligible"] == attempt.eligible
    again = clock.grade(world, doc, row["until"])
    assert all(row[k] == v for k, v in again.items())
    last = row["until"] if row["active"] else 0.
    full = world.samples[:world.count+1]
    measured = full[(full[:, 0] > 0.) & (full[:, 0] <= last)]
    assert len(measured) == row["markers"]
    lift = physics.rig.play.lift
    events = C.contacts(measured)
    heights = lift.common_heights(measured, C)
    assert row["scores"] == [lift.streak(events, heights, x) for x in (.025, .045, .05)]
    for origin, tag in ((last, "hold"), (last+.5, "later")):
        start, end = np.searchsorted(full[:, 0], [origin+1.e-10, origin+.5+1.e-10], side="right")
        face = full[start-1:end, C.FACE]
        mm = 1000.*np.linalg.norm(np.diff(face, axis=0), axis=1).sum()
        assert abs(mm-row[tag]["face_mm"]) < 1.e-8
    if not q:
        return dict(steps=attempt.steps, rapid=[0]*3, commanded=[0]*3, duration=0., active_reads=0,
                    peak=0., stop=0., post=0., late=0., lead=None, coast=0., receipts=[], positions=[])
    u = np.vstack((np.zeros(3), target))
    speed = np.diff(u, axis=0)
    assert np.max(abs(u)) <= 34
    active = full[(full[:, 0] >= times[0]) & (full[:, 0] <= last+1.)]
    coast = active[(active[:, 0] >= last) & (active[:, 0] <= last+.5)]
    overrun = np.maximum(0., abs(active[:, 2:5])-34.)
    velocity = np.diff(active[:, 2:5], axis=0)/np.diff(active[:, 0:1], axis=0)
    rate = np.max(abs(velocity), axis=0)*360./4096.
    assert np.max(rate) <= 100.00001
    lead = 1000.*(events[1][3]-times[0]) if len(events) >= 2 else None
    # Blind interval from last confirmed receipt to expiry, including interruptions.
    start, end = np.searchsorted(full[:, 0], [ack[-1]+1.e-10, last+1.e-10], side="right")
    pre = 1000.*np.linalg.norm(np.diff(full[start-1:end, C.FACE], axis=0), axis=1).sum()
    return dict(steps=attempt.steps, rapid=rapid(q), commanded=rapid(u), duration=times[-1]-times[0],
                active_reads=len(q), peak=float(overrun.max()), rates=rate.tolist(), excess=overrun.max(0).tolist(), stop=float(abs(speed[-1]).max()),
                post=float(abs(coast[-1, 2:5]-target[-1]).max()),
                late=float(abs(active[-1, 2:5]-target[-1]).max()), lead=lead,
                coast=float(pre), receipts=target, positions=q)


def read(name, i, files):
    path = panel.path(name, i)
    files.add(path)
    blob = json.load(gzip.open(path))
    models, original, _, pins = panel.materials()
    assert blob["pins"] == pins
    assert name == blob["name"] and i == blob["i"]
    p, _, config = panel.room(name, i)
    groups = {role: [] for role in ROLES}
    histories = {role: [0.]*9+[0] for role in ROLES}
    checks = Counter()
    for j, trial in enumerate(blob["trials"]):
        measured = {}
        for role in ROLES:
            entry = trial["roles"][role]
            idx = entry["index"]
            row = trial["paths"][idx]
            assert entry["cue"] == trial["roles"]["carry"]["cue"]
            assert entry["before"] == histories[role]
            if not j and role == "reset":
                assert idx == trial["roles"]["carry"]["index"]
            if row["record"] is None:
                assert not row["active"] and entry["after"] == histories[role]
                groups[role].append(dict(i=i, j=j, idx=idx, steps=[], updated=False,
                    rapid=[0]*3, active_reads=0, commanded=[0]*3, duration=0., lead=None,
                    receipts=[], positions=[], **row))
                continue
            if idx not in measured:
                attempt = reader.parse(row["record"])
                measured[idx] = recover(p[j], config[j], j, row, attempt), attempt
                checks["paths"] += 1
            data, attempt = measured[idx]
            after, n = reissue(role, histories[role], entry, row, attempt)
            checks["reads"] += n
            updated = after != histories[role]
            histories[role] = after
            profile = source.recipe(role, models, original)[2]
            if data["receipts"]:
                v = np.diff(np.array(data["receipts"]), axis=0, prepend=np.zeros((1, 3)))
                assert np.max(abs(v)) <= profile[0]
                assert np.max(abs(np.diff(v, axis=0, prepend=np.zeros((1, 3))))) <= profile[1]
            groups[role].append(dict(i=i, j=j, idx=idx, **data, updated=updated,
                            errors=len(entry["errors"]), **{k: v for k, v in row.items() if k != "record"}))
    return groups, checks, blob["cpu"]

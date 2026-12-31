"""CL2045. Fork the full public player and physical opponent at one high cue."""
from contextlib import closing
from copy import deepcopy
from pathlib import Path
from time import process_time
import json
import sys

import numpy as np

from . import rival_reply45 as motion, reach_tolerance_panel as fork
from . import rival_clock38_trial as archive, rival_guarded as original
from .rival_reply45_screen import ROOT, PLAN, source, checked, save, pins

NATIVE = original.job.field
GAME = NATIVE.game
SPEED = original.pressure.clearance.fast


class Player(original.player.Controller):
    """Change only the next drive. Keep the ordinary recovery on the new state."""
    pending = None
    bias = None

    def cue(self, t, ref, f):
        super().cue(t, ref, f)
        self.bias = None
        if self.pending is not None:
            assert self.branch in motion.HIGH
            self.bias = motion.Pulse(f, self.pending, ref, self.limits)
            self.pending = None

    def command(self, t, u):
        if self.bias is None or t-self.finish >= 46:
            return super().command(t, u)
        assert self.bias.k == t-self.finish
        real = self.ref
        self.ref = self.bias.reference
        try:
            base = super().command(t, u)
        finally:
            self.ref = real
        return self.bias.issue(base)


def target_map(game, p, offset):
    end = offset+len(p["obs"])
    req = [r for r in game["requests"] if offset <= r["tick"] < end]
    by = {r["cue"]: r["branch"] for r in game["trials"] if r.get("branch") in motion.HIGH}
    return {r["tick"]-offset: (j, by[r["tick"]]) for j, r in enumerate(req) if r["tick"] in by}


def digest(a, j, events_at, paid, done):
    """Independent post hoc summary. Count failure to answer as no successor."""
    deliveries = a.point_placements()
    requests, legs = deliveries["requested"], deliveries["delivered"]
    one = legs[j]
    second = legs[j+1] if len(legs) > j+1 else None
    request = requests[j+1] if len(requests) > j+1 else None
    events = a.events[events_at:]
    count = sum(e["kind"] == "legal_return" and e["side"] == 1 for e in events)
    assert paid == count and (count == 2 or done)
    assert bool(one["near_landed"]) == (paid >= 1)
    if second is not None:
        assert bool(second["near_landed"]) == (paid == 2)
    return dict(first=one, second=second, request=request, events=events, paid=paid, terminal=done)


def play(court, capture, cad, saved, base, point, j, change, check):
    a, res, env, _, _, judge, _ = court
    camera, _, *limits = res
    k, sensor, ref, receipt = saved.restore(a)
    t = k
    actor = deepcopy(base, {id(v): v for v in (base.models, base.practice, base.optical,
                                                base.ordinary.player.acquired)})
    actor.pending = change
    view = GAME.View(actor, capture)
    start = len(a.events)
    commands = []
    public = []
    paid = 0
    guard = original.pressure.clearance.Inspector(cad)
    judge.guarded(a, guard)
    initial = a.data.time
    while True:
        observation = fork.observe(a, sensor, camera, t, ref, receipt)
        public.append(observation)
        cmd = view.step(receipt, observation[1], a.joints.copy(), ref)
        if t == k:
            assert actor.pending is None and actor.branch in motion.HIGH
        u = np.r_[cmd, 0.]
        commands.append(u.tolist())
        if check:
            assert observation == point["obs"][t], (j, t, "observation")
            np.testing.assert_array_equal(u, point["actions"][t])
        ref, receipt, done = fork.step(a, env, ref, limits, u)
        paid += int(receipt)
        t += 1
        if done or paid >= 2:
            break
        assert t-k <= 450, "unresolved reply"
    result = digest(a, j, start, paid, done)
    if check:
        observed = json.loads(json.dumps(result["events"]))
        recorded = point["events"][start:len(a.events)]
        for new, old in zip(observed, recorded, strict=True):
            assert new == old, (j, t, new, old)
        if result["request"] is not None:
            observed = json.loads(json.dumps(result["request"]))
            expected = point["placements"]["requested"][j+1]
            assert observed == expected, (j, t, "request", [k for k in expected if expected[k] != observed.get(k)])
    assert guard.n == round((a.data.time-initial)*480.)
    a.sample_clearance(False)
    return dict(**result, action=commands, obs=public, ticks=t-k,
                cad_steps=guard.n, nearest=guard.minimum, overlaps=guard.episodes,
                cues=[r for r in actor.ordinary.requests if r["tick"] >= base.ordinary.phase],
                trials=[r for r in actor.trials if r["t"] >= base.ordinary.phase])


def game(court, capture, cad, who, data, schedule, pilot=False):
    a, res, env, roi, *_ = court
    camera, rig, *limits = res
    ready, g, i = data["ready"], data["game"], data["i"]
    who.begin((-1, 1)[i%2])
    offset = 0
    views = dict(g["samples"])
    rows = []
    for p in g["points"]:
        targets = target_map(g, p, offset)
        stop = max(targets, default=-1)
        who.point()
        if targets:
            a.launch(p["shot"], card=p["card"])
            a.partner.reset(seed=p["card"]["seed"])
            sensor = roi.observer(rig, a.control_dt, False, camera)
            ref, receipt = np.array(ready), False
        for k, (original_obs, u) in enumerate(zip(p["obs"], p["actions"], strict=True)):
            assert offset+k == who.ordinary.phase
            if k in targets:
                j, branch = targets[k]
                key = [i, p["point_index"], j]
                start = process_time()
                saved = fork.Snapshot(a, sensor, k, ref, receipt)
                results = {}
                for label, change in schedule.items():
                    result = play(court, capture, cad, saved, who, p, j, change, label == "stock")
                    results[label] = result
                rows.append(dict(index=key, branch=branch, results=results))
                print(key, [(name, r["paid"], r["ticks"], len(r["overlaps"]))
                      for name, r in results.items()], round(process_time()-start, 2),
                      round(process_time(), 1), flush=True)
                if pilot:
                    return rows
                _, sensor, ref, receipt = saved.restore(a)
            if k < stop:
                fresh = fork.observe(a, sensor, camera, k, ref, receipt)
                assert fresh == original_obs, (i, k)
                ref, receipt, done = fork.step(a, env, ref, limits, np.asarray(u))
                assert not done
            paid, packet, q, reference = original_obs
            answer = who.step(paid, packet, np.asarray(q), np.asarray(reference), views.pop(offset+k, None))
            np.testing.assert_array_equal(answer, u[:5])
        offset += len(p["obs"])
    assert who.samples == g["samples"] and who.trials == g["trials"] and not views
    assert who.ordinary.requests == g["requests"]
    return rows


def frame(panel, schedule, store, files, pilot=False):
    from scripts.experimental import tt1188_switch_witness as witness, tt2260_low_after_high as opponent
    from . import intercept_games as current
    files.update([PLAN, Path(__file__), Path(SPEED.__file__).with_suffix(".cpp")])
    files.update(Path(p.__file__) for p in (motion, archive, source, fork, original, original.player,
                 original.pressure, original.pressure.clearance, witness, witness.W, witness.N,
                 opponent, original.job, NATIVE, GAME, NATIVE.guard, SPEED, SPEED.court_speed, current))
    ingredients = archive.load(files)
    path = source.ARCHIVE/f"{panel}-0.json.gz"
    ready = GAME.read(path)["ready"]
    stock = current.game.game.cap.opening
    with SPEED.enabled(), NATIVE.court(ready) as (court, capture), NATIVE.guard.supported():
        ordinary = original.job.earlier.player("original", [])
        with closing(witness.W.motor.C.core.arena(detail="cad")) as shadow:
            cad = witness.W.CourtClearance(shadow.model, articulated=True)
            stock.geometry(cad.model, "stock")
            assert court[0].model.nq == cad.model.nq
            for i in range(24):
                path = source.ARCHIVE/f"{panel}-{i}.json.gz"
                data = GAME.read(path)
                files.add(path)
                assert data["before"] == original.job.state(ordinary)
                who = Player(ordinary, *ingredients)
                if store is not None and store.finished(i):
                    who.begin((-1, 1)[i%2])
                    GAME.issue(who, data["game"])
                    assert data["after"] == original.job.state(ordinary)
                    continue
                rows = game(court, capture, cad, who, data, schedule, pilot)
                if pilot and rows:
                    return
                assert data["after"] == original.job.state(ordinary)
                store(i, rows, files)


if __name__ == "__main__":
    sys.setrecursionlimit(7800)
    frame("earlier", {"stock": None}, None, set(), True)

"""Learn bounded joint corrections at the direct player's own late physical misses."""
from argparse import ArgumentParser
from multiprocessing import Value
from pathlib import Path
from time import process_time

import numpy as np

from . import tt433_local_seed_learning as local
from . import tt416_optical_departure as optics
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _hash, _read, _write

course = local.t
ROOT = Path("artifacts/tt437_terminal_learning")
START = course.ROOT / "uncapped" / "15386"
SEED_MAP = course.ROOT / "development-seed-g5.json"
MAX_LESSONS = 3


def seal():
    ROOT.mkdir(parents=True, exist_ok=True)
    path = ROOT / "protocol.json"
    if path.exists():
        return _read(path)
    # Use the existing disjoint, prospectively assigned normal roster. TT433 closed
    # before opening it. Reserve its first twelve in the written order before fitting.
    previous = _read(local.ROOT / "neighbor-results.json")
    assert not previous["advance"]
    deck = _read(local.ROOT / "normal-plan.json")
    panel = deck["assessment"][:12]
    plan = dict(source=15386, seed_map=_hash(SEED_MAP), max_lessons=MAX_LESSONS,
                validation=dict(assessment=panel, shots={str(c["id"]):deck["shots"][str(c["id"])] for c in panel}),
                acquisition="In each naturally ended source point, select the last delivered unreturned ball. "
                "Reuse its exact pre-receive snapshot in training. Compare signed direct joint corrections there. "
                "Store only a correction that physically returns that same ball and gets an actual powered answer. "
                "Prohibit interference with earlier successful cues in the same point. Verify uninterrupted play.",
                evaluation="After up to three successful lessons compare G5 with its locally corrected version and TT411 "
                "on twelve preassigned central points to natural termination; include every zero and far failure. "
                "Case identifiers and terminal stroke indices never enter the motor readout.")
    _write(path, plan)
    return plan


class Direct(course.old.Feedback):
    def __init__(self, weights, lessons):
        super().__init__(weights)
        self.initial = np.asarray(weights).reshape(course.SHAPE)
        self.lessons = lessons
        self.observed = []
        self.inject = None

    def command(self, x, q, ref, stride, lo, hi):
        if not self.latched and course.old.can_latch(x):
            k = local.key(x, q, ref, self.prev_q)
            self.w = self.initial.copy()
            activated = []
            for item in self.lessons:
                distance = np.linalg.norm(k - item["key"])
                weight = max(0., 1. - (distance / item["radius"])**2)**2
                if weight > 0.:
                    self.w[:3] += weight * np.asarray(item["delta"])
                    activated.append(float(weight))
            if self.inject is not None:
                self.w[:3] += self.inject
                self.inject = None
            self.observed.append(dict(key=k.tolist(), tick=self.t + 1, activated=activated))
        return super().command(x, q, ref, stride, lo, hi)


def game(world, card, shot, weights, lessons, snapshot=None, probe=None, collect=False):
    arena, resources = world[:2]
    cam, rig, stride, lo, hi = resources
    actor = Direct(weights, lessons)
    actor.inject = probe
    if snapshot is None:
        arena.launch(shot, card=card)
        arena.partner.reset(seed=card["seed"])
        eye = course.MP.Vision(rig, arena.control_dt, raw=True)
        eye.eye = course.MP.LearnedOptics(eye.eye, course.G.COURSE.OPTIC)
        ref = actor.home.copy()
        start = 0
    else:
        eye, packet = snapshot.restore(arena, rig)
        ref = packet["ref"].copy()
        actor.restore(packet["prior"])
        start = packet["tick"]
    latest = None
    optical = []
    tape = []
    started = process_time()
    for tick in range(start, arena.max_steps):
        if snapshot is not None and tick == start:
            q, x = packet["q"], packet["x"]
        else:
            q = arena.joints.copy()
            x = course.MP.observed(eye, tick, cam.capture() if tick % 2 == 0 else None, q)
        if collect and not actor.latched and course.old.can_latch(x):
            state = dict(tick=tick, ref=ref.copy(), q=q.copy(), x=x.copy(),
                         prior=dict(local.physical_state(actor), t=tick, q_previous=actor.prev_q))
            latest = local.batch.Snapshot(arena, eye, rig, state)
        cmd, _, _ = actor.command(x, q, ref, stride, lo, hi)
        optical.append((tick, None if x is None else x[:3].copy()))
        tape.append(cmd.tolist())
        ref = np.clip(ref + cmd * stride, lo, hi)
        step = arena.exchange(cmd, course.MP.FAR_COMMAND)
        if step[2] or step[3] or any(e["kind"] == "point" for e in step[-1]["events"]):
            break
    events = arena.events
    placements = arena.point_placements()
    score = course.MP.audit(events, opening_side=1)
    delivered = placements["delivered"]
    paid = [p for p in delivered if p["near_landed"]]
    assert len(paid) == score["learner"] and len(delivered) == score["opponent"]
    terminal = events[-1]["kind"] == "point"
    report = dict(own=len(paid), far=len(delivered), point=terminal, ticks=tick+1,
                  opening=course.C.mixed.h.arrival(events, delivered[0]) if delivered else None,
                  events=events.copy(), actions=tape, observations=actor.observed, placements=placements,
                  cpu_s=process_time()-started)
    if snapshot is not None:
        cue = optics.describe(optical, start)
        report["outward"] = cue
    return report, latest


def proposals():
    # Symmetric single-joint perturbations resolve an empirical direction from the
    # camera even when none is rewarded. All three overlapping depth bases sum to one.
    eye = np.eye(5) * .42
    return [v for axis in eye for v in (axis, -axis)]


def target(report, leg):
    reached = report["placements"]["delivered"]
    current = next(p for p in reached if p["leg"] == leg)
    powered = any(p["leg"] == leg+1 for p in reached) and bool(current["near_landed"])
    visible = report["outward"]
    progress = min(1., visible["observed_forward_m"] or 0.)
    return (powered, bool(current["near_landed"]), report["own"], progress)


def small(report):
    return {k:v for k,v in report.items() if k not in ("actions", "events", "placements", "observations")}


def train(world, plan):
    deck = _read(START / "plan.json")
    card = deck["assessment"][0]
    shot = deck["shots"][str(card["id"])]
    weights = np.array(_read(SEED_MAP)["weights"]).reshape(course.SHAPE)
    lessons = []
    history = []
    original = _read(START/"held-trained.json.gz")["rows"][0]
    for block in range(MAX_LESSONS):
        entry, snap = game(world, card, shot, weights, lessons, collect=True)
        if block == 0:
            assert digest_json(entry["events"]) == digest_json(original["events"])
            assert np.array_equal(entry["actions"], original["actions"])
        reached = entry["placements"]["delivered"]
        if not reached or reached[-1]["near_landed"] or not snap:
            break
        leg = reached[-1]["leg"]
        last = entry["observations"][-1]
        if snap.packet["tick"] < reached[-1]["far_contact"]["time"] / course.MP.DT:
            break
        center = np.array(last["key"])
        distances = [np.linalg.norm(center-x["key"]) for x in entry["observations"][:-1]]
        radius = min(2., .92 * min(distances, default=3.))
        if radius <= 1e-8:
            break
        trials = []
        fingerprint = course.C.mixed.h.arrival(entry["events"], reached[-1])
        def try_delta(delta):
            r,_ = game(world, card, shot, weights, lessons, snapshot=snap, probe=delta)
            d = next(p for p in r["placements"]["delivered"] if p["leg"] == leg)
            assert fingerprint == course.C.mixed.h.arrival(r["events"], d)
            value = target(r, leg)
            trials.append(dict(delta=delta.tolist(), value=list(value), **small(r)))
            return r
        unchanged = try_delta(np.zeros(5))
        assert np.array_equal(unchanged["actions"], entry["actions"][snap.packet["tick"]:])
        assert digest_json(unchanged["events"]) == digest_json(entry["events"])
        for delta in proposals():
            try_delta(delta)
        # Learn from paired directions in measured outward travel even for unpaid
        # touched balls. Use different amplitudes and a few deterministic joint mixtures.
        y = np.array([float(v["value"][0])*4 + float(v["value"][1])*2 + v["value"][3] for v in trials[1:]])
        direction = y[::2]-y[1::2]
        rng = np.random.default_rng(43700+block)
        if np.max(abs(direction)) > 1e-9:
            direction /= np.max(abs(direction))
            for amplitude in (.28, .60, .9):
                try_delta(direction*amplitude)
        if not any(v["value"][0] for v in trials):
            for delta in rng.uniform(-.66, .66, (12,5)):
                try_delta(delta)
        best = max(trials, key=lambda v:tuple(v["value"]))
        study = dict(entrance=small(entry), incoming=fingerprint, leg=leg,
                     cue_tick=snap.packet["tick"], radius=radius, trials=trials, added=False)
        history.append(study)
        if best["value"][0]:
            lesson = dict(key=center.tolist(), radius=radius, delta=best["delta"])
            full, _ = game(world, card, shot, weights, [*lessons,lesson])
            tick = snap.packet["tick"]
            assert np.array_equal(entry["actions"][:tick], full["actions"][:tick])
            index = next(p for p in full["placements"]["delivered"] if p["leg"]==leg)
            assert course.C.mixed.h.arrival(full["events"],index)==fingerprint
            if full["own"]>entry["own"] and full["far"]>leg+1 and full["point"]:
                lessons.append(lesson)
                study.update(added=True, after=small(full))
                _write(ROOT/f"learned-{block+1}.json.gz",full)
        _write(ROOT/"practice.json", dict(history=history, lessons=lessons))
        print("TT437 lesson", block+1, entry["own"], best["value"], "saved",study["added"],flush=True)
        if not study["added"]:
            break
    _write(ROOT/"model.json", dict(base=_hash(SEED_MAP),lessons=lessons,source=plan["source"]))
    return lessons


def assess(world, plan, role):
    lessons = _read(ROOT/"model.json")["lessons"] if role == "learned" else []
    if role == "learned" and not lessons:
        print("No earned local motor change to deploy.")
        return
    deck = plan["validation"]
    weights = np.array(_read(SEED_MAP)["weights"]).reshape(course.SHAPE)
    rows = []
    for c in deck["assessment"]:
        r,_ = game(world, c, deck["shots"][str(c["id"])], weights if role!="original" else np.zeros(course.SHAPE),
                   lessons if role=="learned" else [])
        assert r["point"]
        rows.append(dict(id=c["id"],used=sum(bool(o["activated"]) for o in r["observations"]),**r))
        _write(ROOT/f"panel-{role}.json.gz",rows)
    print(role,[r["own"] for r in rows],flush=True)


if __name__ == "__main__":
    parser=ArgumentParser()
    parser.add_argument("stage",choices=["seal","practice","original","seed","learned"])
    parser.add_argument("--core",type=int,default=0)
    args=parser.parse_args()
    plan=seal()
    if args.stage!="seal":
        course.world_init([args.core],Value("i",0))
        if args.stage=="practice":
            train(course.WORLD,plan)
        else:
            assess(course.WORLD,plan,args.stage)

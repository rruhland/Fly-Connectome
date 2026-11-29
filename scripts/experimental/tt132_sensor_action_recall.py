"""Learn a local direct-joint response from a single actually rewarded camera trajectory."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt124_regulation_games as pilot
from . import tt130_search_transfer as origin
from .tt4_transfer_trial import _hash, _read, _write
from .tt39_turn_time import turn_time
from .tt111_course_report import validate

tt = pilot.tt
ROOT = Path("artifacts/tt132_sensor_action_recall")
PLAN = ROOT / "protocol.json"
MEMORY = ROOT / "response.npz"
COURSE = ROOT / "games.json.gz"
SEQ_PLAN = ROOT / "sequence.protocol.json"
SEQUENCE = ROOT / "sequence.json.gz"


def feature(x, q, ref):
    if x is None or not np.isfinite(x).all() or x[4] >= -0.9:
        return None
    return np.r_[x[:6], q[:5], ref[:5]]


def distance(keys, live):
    delta = keys - live
    groups = [(0, 3, 0.027), (3, 6, 0.29), (6, 11, 0.12), (11, 16, 0.12)]
    return np.maximum.reduce(
        [np.sqrt(np.mean(delta[:, a:b] ** 2, axis=1)) / scale for a, b, scale in groups]
    )


class Recall:
    """One observed state chooses one issued joint reference. Abstain outside demonstrated support."""

    def __init__(self, keys, requests, permuted=False):
        self.keys = keys
        self.requests = (
            np.roll(requests, len(requests) // 2, axis=0) if permuted else requests
        )
        self.issued = []

    def act(self, step, live, fallback):
        if live is None:
            return fallback
        d = distance(self.keys, live)
        i = int(np.argmin(d))
        if d[i] > 1:
            return fallback
        self.issued.append(dict(tick=step, frame=i, distance=float(d[i])))
        return self.requests[i].copy()


class SequenceRecall(Recall):
    """Acquire local sensory context over three frames before trusting a recalled command."""

    def __init__(self, keys, requests, permuted=False):
        super().__init__(keys, requests, permuted)
        self.cursor = None
        self.streak = 0

    def act(self, step, live, fallback):
        if live is None:
            self.cursor = None
            self.streak = 0
            return fallback
        d = distance(self.keys, live)
        if self.cursor is None:
            eligible = np.arange(min(6, len(d)))
        else:
            eligible = np.arange(self.cursor, min(self.cursor + 3, len(d)))
        i = int(eligible[np.argmin(d[eligible])])
        if d[i] > 1 or (self.cursor == i and self.streak > 1):
            self.cursor = None
            self.streak = 0
            return fallback
        self.cursor = i
        self.streak += 1
        if self.streak < 3:
            return fallback
        self.issued.append(dict(tick=step, frame=i, distance=float(d[i])))
        return self.requests[i].copy()


def lock_sequence():
    previous = _read(COURSE)
    root = previous["rows"]
    if (
        len(root) != 1
        or root[0]["matched"]["changes"]
        or root[0]["arms"]["aligned"]["used"][0]["frame"] < 6
    ):
        raise ValueError("Unexpected observation about the earlier activation")
    rule = dict(
        first=_hash(COURSE),
        memory=_hash(MEMORY),
        same_schedule=_hash(PLAN),
        rule="The first attempt matched the end of a learned approach half-way through a different ball. Require entry via one of the first six observed samples and three contiguous camera/encoder matches that advance through the same experience. Later frames can select their own one-action output and disengage immediately on state disagreement. Keep the exact same shuffled control, thresholds, optical representation and 12 unexposed random reply streams. Only start the 12 if the repeated target physically lands on the same incoming.",
    )
    if SEQ_PLAN.exists() and _read(SEQ_PLAN) != rule:
        raise ValueError("Changed closed-loop recognition protocol")
    _write(SEQ_PLAN, rule)


def seal():
    source = _read(pilot.OUT)["rows"][0]
    c = source["card"]
    rng = np.random.default_rng(13247120)
    roster = [c] + [dict(c, reply_seed=int(rng.integers(1, 2**30))) for _ in range(12)]
    if len(set(r["reply_seed"] for r in roster)) != 13:
        raise ValueError("Duplicate reply stream")
    design = dict(
        pilot=_hash(pilot.OUT),
        ordinary_recall=_hash(origin.ROOT / "repeated-offer.json.gz"),
        games=roster,
        origin=5530,
        rule="One paid physical sample of a recovered return. The public optical reversal selects the rewarded inbound approach. Store all eligible camera and encoder states and the joint references the actor actually requested. Match a new live state to its closest sample at every control, falling back to ordinary control outside fixed support. Compare ordinary, aligned, and phase-shuffled commands on the original and then ordinary versus aligned on twelve unfiltered fresh opponent reply seeds, all with the same opening. Freeze the response library to isolate transfer of one physical lesson. Ordinary within-game memory can still update. The exact repeated lesson is diagnostic only. Each point starts with the same legacy bank. No use of incident targets, future phase, exact contact geometry, or private physical observations for actions.",
    )
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists() and _read(PLAN) != design:
        raise ValueError("Changing assigned streams")
    _write(PLAN, design)


def settings():
    design = _read(PLAN)
    if design["pilot"] != _hash(pilot.OUT) or design["ordinary_recall"] != _hash(
        origin.ROOT / "repeated-offer.json.gz"
    ):
        raise ValueError("Source changed")
    source = _read(pilot.OUT)["rows"][0]
    ready = np.asarray(_read(tt.mpc.BANK.with_suffix(".json"))["ready"])
    with np.load(tt.mpc.BANK) as f:
        raw = tt.mpc.DeepField(f, "local")
    return design, source, ready, raw


def collect():
    design, source, ready, raw = settings()
    c = design["games"][0]
    with (
        tt.school.enabled(),
        tt.mpc.centered(ready),
        patch.object(tt.opt, "RNG", tt.SALT),
    ):
        a = tt.mpc.arena()
        camera, rig, *limits = tt.mpc.resources(a)
        actor = tt.actor_factory(raw, limits, "regulation", held=[c["id"]])
        try:
            tt.resume(actor, tt.CARRY)
            original, keep = actor.step, actor.priors.keep
            trace, result = {}, {}

            def observe(t, eye, x, q, ref, base):
                request = original(t, eye, x, q, ref, base)
                key = feature(x, q, ref)
                if key is not None:
                    trace[t] = (key, request.copy())
                return request

            def receive(tape, tag):
                if tag[-1] == 2:
                    hit = turn_time([(t, x) for t, x, *_ in tape])
                    if hit is None:
                        raise ValueError("Failed to see rewarded reversal")
                    chosen = [
                        t for t, *_ in tape if hit - 27 <= t <= hit + 2 and t in trace
                    ]
                    result.update(
                        frames=chosen,
                        keys=[trace[t][0] for t in chosen],
                        requests=[trace[t][1] for t in chosen],
                    )
                return keep(tape, tag)

            with (
                patch.object(actor, "step", observe),
                patch.object(actor.priors, "keep", receive),
            ):
                r = tt.mpc.play(
                    a,
                    camera,
                    rig,
                    *limits,
                    ready,
                    c,
                    source["arms"]["stock"]["shot"],
                    raw,
                    actor,
                    tt.course.OPTIC,
                    "live",
                    240,
                )
            ref = source["arms"]["regulation"]
            if r["actions"] != ref["actions"] or not pilot.same_trace(
                r["events"], ref["events"]
            ):
                raise ValueError(
                    "Teacher observation did not reproduce the original physical lesson"
                )
            np.savez_compressed(MEMORY, **result, plan=_hash(PLAN))
            print("paid sensory rows", result["frames"], flush=True)
        finally:
            actor.close()
            camera.renderer._gl_context.make_current()
            camera.close()
            a.close()


def games(sequence=False):
    output = SEQUENCE if sequence else COURSE
    protocol = SEQ_PLAN if sequence else PLAN
    readout = SequenceRecall if sequence else Recall
    if sequence and _read(SEQ_PLAN)["memory"] != _hash(MEMORY):
        raise ValueError("Wrong learned response for sequence retrieval")
    design, source, ready, raw = settings()
    with np.load(MEMORY) as f:
        if str(f["plan"]) != _hash(PLAN):
            raise ValueError("Wrong paid motor responses")
        keys, requests = f["keys"], f["requests"]
    d = (
        _read(output)
        if output.exists()
        else dict(plan=_hash(protocol), bank=_hash(MEMORY), rows=[])
    )
    if d["plan"] != _hash(protocol) or d["bank"] != _hash(MEMORY):
        raise ValueError("Played course has changed")
    if d["rows"] and not d.get("exact_repair"):
        return
    with (
        tt.school.enabled(),
        tt.mpc.centered(ready),
        patch.object(tt.opt, "RNG", tt.SALT),
    ):
        a = tt.mpc.arena()
        camera, rig, *limits = tt.mpc.resources(a)
        try:
            for i, c in enumerate(design["games"]):
                if i < len(d["rows"]):
                    continue
                row = {}
                for mode in (
                    ("ordinary", "aligned", "shuffled")
                    if i == 0
                    else ("ordinary", "aligned")
                ):
                    actor = tt.actor_factory(raw, limits, "stock", held=[c["id"]])
                    tt.resume(actor, tt.CARRY)
                    original = actor.step
                    response = readout(keys, requests, permuted=mode == "shuffled")

                    def act(
                        t,
                        eye,
                        x,
                        q,
                        ref,
                        base,
                        original=original,
                        mode=mode,
                        response=response,
                    ):
                        normal = original(t, eye, x, q, ref, base)
                        return (
                            normal
                            if mode == "ordinary"
                            else response.act(t, feature(x, q, ref), normal)
                        )

                    try:
                        with patch.object(actor, "step", act):
                            r = tt.mpc.play(
                                a,
                                camera,
                                rig,
                                *limits,
                                ready,
                                c,
                                source["arms"]["stock"]["shot"],
                                raw,
                                actor,
                                tt.course.OPTIC,
                                "live",
                                240,
                            )
                    finally:
                        actor.close()
                    validate(c, r)
                    # The known unrecovered opening can be replayed exactly without activating the lesson prematurely.
                    if (
                        i == 0
                        and mode == "ordinary"
                        and r["actions"] != source["arms"]["stock"]["actions"]
                    ):
                        raise ValueError("Original baseline diverged")
                    row[mode] = dict(result=r, used=response.issued)
                    print(
                        i, mode, r["score"]["learner"], len(response.issued), flush=True
                    )
                summary = pilot.compare(
                    row["ordinary"]["result"], row["aligned"]["result"]
                )
                d["rows"].append(dict(card=c, arms=row, matched=summary))
                _write(output, d)
                if i == 0:
                    arm = row["aligned"]["result"]
                    offers = arm["placements"]["delivered"]
                    expected = source["arms"]["regulation"]["placements"]["delivered"][
                        1
                    ]
                    if (
                        len(offers) < 2
                        or not all(
                            pilot.same_trace(offers[1][k], expected[k])
                            for k in ("far_contact", "near_bounce")
                        )
                        or not offers[1]["near_landed"]
                    ):
                        print(
                            "Exact lesson did not reproduce its physical success; stop before transfer",
                            flush=True,
                        )
                        break
                    d["exact_repair"] = True
                    _write(output, d)
        finally:
            camera.renderer._gl_context.make_current()
            camera.close()
            a.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "stage", choices=("plan", "collect", "games", "lock-sequence", "sequence")
    )
    stage = p.parse_args().stage
    {
        "plan": seal,
        "collect": collect,
        "games": games,
        "lock-sequence": lock_sequence,
        "sequence": lambda: games(True),
    }[stage]()

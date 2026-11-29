"""Does regulation search teach motor actions that still work after the extra planner is removed?"""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt119_short_experience as basic
from . import tt123_continual_transfer as standard
from . import tt124_regulation_games as pilot
from . import tt124_regulation_season as course
from .tt4_transfer_trial import _hash, _read, _write
from .tt80_course_report import matched_subset
from .tt111_course_report import paired_delta, summarize, validate
from .tt116_validate_memory import read_bank

ROOT = Path("artifacts/tt130_search_transfer")
PLAN = ROOT / "protocol.json"
PAID = pilot.tt.ROOT / "regulation-regulation-1.npz"
FINAL = pilot.tt.ROOT / "sustain-final.json"
OVERLAP = {7546, 8056, 6388, 12403}


def plan():
    games = _read(standard.PLAN)["assessment"]
    source = _read(pilot.PLAN)
    training = _read(course.PLAN)["cards"]
    if {c["id"] for c in games} & {c["id"] for c in training}:
        raise ValueError("Evaluation release was played during training")
    computed = {c["id"] for c in source["cards"]} | {
        c["id"] for c in _read(pilot.tt.PLAN)["cases"]
    }
    if {c["id"] for c in games} & computed != OVERLAP:
        raise ValueError("Incorrect research-overlap stratum")
    design = dict(
        assessment=games,
        stock_plan=_hash(standard.PLAN),
        expanded_course=_hash(course.PLAN),
        pilot=_hash(pilot.OUT),
        exact_lesson=_hash(PAID),
        overlap=sorted(OVERLAP),
        rule="After the 72 matched #121-192 games, remove the expanded search. Both acquired memories play all 24 previously fixed TT123 games with exactly the same ordinary low-budget frozen controller. Also report the 20 releases absent from all TT124 pilot and diagnostic forks. As a separate immediate repeated-offer diagnostic, test release 5530 with the native same first score and observed context. At its first reward insert the six actual snippets from the expanded actor's second return, or permute the state-to-action assignments within those same snippets. Test against the identical natural incoming using ordinary search only. A repeated training shot cannot qualify a rally record.",
    )
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists() and _read(PLAN) != design:
        raise ValueError("Changed locked assessment")
    _write(PLAN, design)


def exemplar():
    design = _read(PLAN)
    original = _read(pilot.OUT)["rows"][0]
    if (
        _hash(pilot.OUT) != design["pilot"]
        or _hash(PAID) != design["exact_lesson"]
        or _hash(PAID) != original["checkpoint"]["regulation"]
    ):
        raise ValueError("Wrong earned stroke checkpoint")
    tt = pilot.tt
    c = original["card"]
    base = original["arms"]["stock"]
    taught = original["arms"]["regulation"]
    if c["id"] != 5530 or original["matching"]["changes"] != [
        dict(leg=1, stock=False, regulation=True)
    ]:
        raise ValueError("Expected the witnessed same-arrival repair")
    with np.load(PAID) as f:
        serial = int(f["serial"])
        segments = [r for r in read_bank(f) if r[2] == ("live", serial, 2)]
    if len(segments) != 6:
        raise ValueError("Expected the complete earned movement")
    ready = np.asarray(_read(tt.mpc.BANK.with_suffix(".json"))["ready"])
    with np.load(tt.mpc.BANK) as f:
        raw = tt.mpc.DeepField(f, "local")
    with (
        tt.school.enabled(),
        tt.mpc.centered(ready),
        patch.object(tt.opt, "RNG", tt.SALT),
    ):
        arena = tt.mpc.arena()
        cam, rig, *limits = tt.mpc.resources(arena)
        rows = {}
        try:
            for mode in ("stock", "paid", "permuted"):
                actor = tt.actor_factory(raw, limits, "stock", held=[c["id"]])
                tt.resume(actor, tt.CARRY)
                actor.serial = serial
                original_keep = actor.priors.keep
                switch = {}

                def learn(
                    tape,
                    tag,
                    original_keep=original_keep,
                    switch=switch,
                    mode=mode,
                    actor=actor,
                ):
                    n = original_keep(tape, tag)
                    if tag[-1] == 1:
                        switch["tick"] = tape[-1][0]
                        if mode != "stock":
                            for j, (state, goals, label) in enumerate(segments):
                                target = (
                                    goals
                                    if mode == "paid"
                                    else segments[(j + 3) % len(segments)][1]
                                )
                                actor.priors.online.append((state, target, label))
                    return n

                try:
                    with patch.object(actor.priors, "keep", learn):
                        r = tt.mpc.play(
                            arena,
                            cam,
                            rig,
                            *limits,
                            ready,
                            c,
                            base["shot"],
                            raw,
                            actor,
                            tt.course.OPTIC,
                            "live",
                            240,
                        )
                finally:
                    actor.close()
                offers = r["placements"]["delivered"]
                if (
                    r["actions"][: switch["tick"] + 1]
                    != base["actions"][: switch["tick"] + 1]
                    or not pilot.same_trace(
                        offers[1]["far_contact"],
                        taught["placements"]["delivered"][1]["far_contact"],
                    )
                    or not pilot.same_trace(
                        offers[1]["near_bounce"],
                        taught["placements"]["delivered"][1]["near_bounce"],
                    )
                ):
                    raise ValueError(
                        "Assigned learner failed to reconstruct the diagnosed shared incoming"
                    )
                if mode == "stock" and (
                    r["actions"] != base["actions"]
                    or not pilot.same_trace(r["events"], base["events"])
                ):
                    raise ValueError("Ordinary control did not reproduce the original")
                validate(c, r)
                rows[mode] = dict(
                    result=r,
                    modified_after=switch["tick"],
                    landed=offers[1]["near_landed"],
                    answered=bool(len(offers) > 2 and offers[2]["far_contact"]),
                )
                print(mode, r["score"]["learner"], offers[1]["near_landed"], flush=True)
        finally:
            cam.renderer._gl_context.make_current()
            cam.close()
            arena.close()
    _write(
        ROOT / "repeated-offer.json.gz",
        dict(plan=_hash(PLAN), card=c, ready=ready.tolist(), rows=rows),
    )


def held(a):
    if not FINAL.exists():
        raise ValueError("Expanded learner has not finished the course")
    doc = _read(FINAL)
    if doc["checkpoint_sha256"] != _hash(FINAL.with_suffix(".npz")):
        raise ValueError("Corrupt exported motor bank")
    source = _read(course.OUT)
    assignment = _read(course.PLAN)
    if (
        len(source["rows"]) != len(assignment["cards"])
        or doc["course"] != _hash(course.OUT)
        or doc["protocol"] != _hash(course.PLAN)
        or doc["starting_checkpoint_sha256"] != assignment["carry_weights"]
        or doc["cards"][course.BEGIN :] != assignment["cards"]
        or doc["checkpoint_sha256"] != source["rows"][-1]["checkpoint_sha256"]
    ):
        raise ValueError("Export is not the paid chronological matched training stream")
    with np.load(FINAL.with_suffix(".npz")) as f:
        if int(f["serial"]) != 393:
            raise ValueError("Expected the full 72-game learner")
    output = ROOT / "ordinary-after-search.json.gz"
    a.resume = a.resume and output.exists()
    basic.evaluate(a, FINAL, PLAN, output)


def report():
    a = _read(standard.output("post288"))
    b = _read(ROOT / "ordinary-after-search.json.gz")
    expected = _read(PLAN)["assessment"]
    if any(d["cards"] != expected or len(d["rows"]) != 24 for d in (a, b)):
        raise ValueError("Incomplete matched evaluation")
    for d in (a, b):
        if any(r["memory"]["before"] != r["memory"]["after"] for r in d["rows"]):
            raise ValueError("A frozen exam updated the motor memory")
    out = {}
    for name, subset in [
        ("all", expected),
        ("untouched", [c for c in expected if c["id"] not in OVERLAP]),
    ]:
        ixs = [expected.index(c) for c in subset]
        groups = [[d["rows"][i] for i in ixs] for d in (a, b)]
        out[name] = dict(
            groups={
                k: summarize(subset, r)
                for k, r in zip(("ordinary_training", "expanded_training"), groups)
            },
            change=paired_delta(
                [v["score"]["learner"] - u["score"]["learner"] for u, v in zip(*groups)]
            ),
            same_incoming=matched_subset(*groups),
        )
    _write(ROOT / "transfer.json", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("plan", "exemplar", "held", "report"))
    p.add_argument("--resume", action="store_true")
    p.add_argument("--feeds", type=Path, default=Path("/tmp/tt25-rallies.json"))
    p.set_defaults(n=24, mode="frozen", cap=240, deck="assessment")
    a = p.parse_args()
    if a.stage == "held":
        held(a)
    else:
        {"plan": plan, "exemplar": exemplar, "report": report}[a.stage]()

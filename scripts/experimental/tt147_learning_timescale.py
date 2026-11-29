"""Separate carried experience from updates inside the current rally at identical point boundaries."""

import argparse
from pathlib import Path

import numpy as np

from . import tt125_first_three as integrity
from . import tt143_carry_the_teacher as live
from .tt4_transfer_trial import _hash, _read, _write
from .tt49_cumulative_memory import load_rows
from .tt80_course_report import matched_subset
from .tt111_course_report import paired_delta, summarize, validate

tt = live.previous.pilot.tt
ROOT = Path("artifacts/tt147_learning_timescale")
PLAN = ROOT / "protocol.json"
OUT = ROOT / "boundary-frozen.json.gz"


def seal():
    d = _read(live.PLAN)
    rule = dict(
        assessment=d["assessment"],
        initial=_hash(live.TRAINED),
        live_plan=_hash(live.PLAN),
        frozen_source=_hash(live.previous.ROOT / "ordinary-after-search.json.gz"),
        rule="Reconstruct all 24 actual starting banks from the uninterrupted teacher-trained online stream. For each exact starting bank freeze only within that one point and play identical opening and random response stream. Compare to full online, and to freezing the original bank across the whole assessment. Differences in each matched point add exactly to the observed total online effect. Receive trajectories after a changed outgoing shot are physically allowed to differ. All 24 cases count. This follow-up uses the already assigned TT143 assessment, not a new release set.",
    )
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists() and _read(PLAN) != rule:
        raise ValueError("Changed point assignments")
    _write(PLAN, rule)


def run():
    design = _read(PLAN)
    parent = live.ROOT / "assessment.json.gz"
    doc = _read(parent)
    cards = design["assessment"]
    if (
        len(doc["rows"]) != 24
        or doc["cards"] != cards
        or design["initial"] != _hash(live.TRAINED)
    ):
        raise ValueError("Incomplete actual carried stream")
    out = (
        _read(OUT)
        if OUT.exists()
        else dict(
            ready=doc["ready"],
            cards=cards,
            mode="frozen",
            plan=_hash(PLAN),
            source=_hash(parent),
            rows=[],
        )
    )
    if out["source"] != _hash(parent) or out["plan"] != _hash(PLAN):
        raise ValueError("Changed paid course")
    source = live.TRAINED
    bank = load_rows(source)
    with np.load(source.with_suffix(".npz")) as f:
        serial = int(f["serial"])
    with np.load(tt.mpc.BANK) as f:
        raw = tt.mpc.DeepField(f, "local")
    ready = np.asarray(doc["ready"])
    with tt.school.enabled(), tt.mpc.centered(ready):
        a = tt.mpc.arena()
        cam, rig, *limits = tt.mpc.resources(a)
        actor = tt.actor_factory(raw, limits, "stock", held=[c["id"] for c in cards])
        try:
            rows = doc["rows"]
            end = load_rows(parent)
            for i, initial in enumerate(
                integrity.previous_states(bank, end, rows, serial)
            ):
                if i < len(out["rows"]):
                    continue
                c = cards[i]
                paid = rows[i]
                actor.serial = serial + i
                actor.priors.online.clear()
                actor.priors.online.extend(initial)
                if actor.priors.digest() != paid["memory"]["before"]:
                    raise ValueError("Different starting experience")
                r = tt.mpc.play(
                    a,
                    cam,
                    rig,
                    *limits,
                    ready,
                    c,
                    paid["shot"],
                    raw,
                    actor,
                    tt.course.OPTIC,
                    "frozen",
                    240,
                    20,
                )
                if (
                    r["memory"]["before"] != paid["memory"]["before"]
                    or r["memory"]["after"] != r["memory"]["before"]
                ):
                    raise ValueError("Bank was not frozen at its factual boundary")
                # These actors must agree until the first real paid opportunity.
                # The measured opening supplies an initial opponent-bound ball excluded from the learner score.
                timeline = paid["score"]["shots"]
                first_score = next(
                    (s["landing"] for s in timeline if s["side"] == 1), None
                )
                n = (
                    len(paid["actions"])
                    if first_score is None
                    else int(first_score / tt.mpc.DT)
                )
                if paid["actions"][:n] != r["actions"][:n]:
                    raise ValueError(
                        "Actor differed before a new motor lesson could affect its action"
                    )
                validate(c, r)
                out["rows"].append(r)
                _write(OUT, out)
                print(
                    i + 1,
                    c["id"],
                    paid["score"]["learner"],
                    r["score"]["learner"],
                    flush=True,
                )
        finally:
            actor.close()
            cam.renderer._gl_context.make_current()
            cam.close()
            a.close()


def report():
    cards = _read(PLAN)["assessment"]
    paths = dict(
        initial=live.previous.ROOT / "ordinary-after-search.json.gz",
        boundary=OUT,
        online=live.ROOT / "assessment.json.gz",
    )
    groups = {k: _read(p)["rows"] for k, p in paths.items()}
    z = {
        k: np.array([r["score"]["learner"] for r in rows]) for k, rows in groups.items()
    }
    if any(len(rows) != 24 for rows in groups.values()):
        raise ValueError("Incomplete comparison")
    pairs = {}
    for name, a, b in [
        ("from_earlier_games", "initial", "boundary"),
        ("during_current_game", "boundary", "online"),
        ("combined", "initial", "online"),
    ]:
        pairs[name] = dict(
            delta=paired_delta(z[b] - z[a]),
            same_offers=matched_subset(groups[a], groups[b]),
        )
    _write(
        ROOT / "results.json",
        dict(
            groups={k: summarize(cards, v) for k, v in groups.items()}, contrasts=pairs
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("seal", "run", "report"))
    {"seal": seal, "run": run, "report": report}[p.parse_args().stage]()

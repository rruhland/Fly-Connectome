"""Replicate regulation-only physical teaching starting from the earlier strong motor bank."""

import argparse
from pathlib import Path
from unittest.mock import patch

from . import tt119_short_experience as base
from . import tt124_regulation_games as pilot
from . import tt130_search_transfer as previous
from .tt4_transfer_trial import _hash, _read, _write
from .tt80_course_report import matched_subset
from .tt111_course_report import paired_delta, summarize

tt = pilot.tt
ROOT = Path("artifacts/tt148_replicate_teaching")
PLAN = ROOT / "protocol.json"
START = base.trial.prior.CARRY
ORIGINAL = base.trial.LAST
TEACH = ROOT / "teacher.json.gz"
EXAMS = {
    "old_exam": base.trial.ROOT / "after.json.gz",
    "transfer_exam": previous.standard.output("post96"),
}


def seal():
    source = _read(ORIGINAL)
    cards = source["cards"]
    if (
        len(source["rows"]) != 96
        or len({c["id"] for c in cards}) != 24
        or len({(c["id"], c["seed"], c["reply_seed"]) for c in cards}) != 96
    ):
        raise ValueError("Wrong 96-game source with 24 distinct opening recordings")
    data = dict(
        practice=cards,
        prior=_hash(START),
        ordinary=_hash(ORIGINAL),
        evidence=_hash(previous.ROOT / "transfer.json"),
        specification=dict(
            extra_search="regulation only",
            salt=tt.SALT,
            radii_m=tt.RADII,
            budget=tt.WIDTHS,
        ),
        rule="Apply the TT124 regulation-only extra joint search, already fixed, to the earlier motor checkpoint that produced 67 on its first ordinary game. Play the entire original 96-point TT107 continuous training course, including every zero. Its 24 recorded openings each appear four times with separate independently drawn goal streams. This is a named historical training course. Only single-launch reactive points count for record witnessing. Evaluate the acquired 96-game bank with all extra search removed and the controller frozen on both independently preassigned standard exams of 24 points each. Existing ordinary training and both ordinary examinations supply the controls. Neither best-game nor pilot filtering is permitted.",
    )
    for k, p in EXAMS.items():
        ds = _read(p)
        if len(ds["rows"]) != 24 and k == "old_exam":
            raise ValueError("Incomplete exam")
        data[k] = ds["cards"][:24]
        if len({c["id"] for c in data[k]}) != 24 or {c["id"] for c in data[k]} & {
            c["id"] for c in cards
        }:
            raise ValueError("Repeated/overlapping practice and exam release")
    if {c["id"] for c in data["old_exam"]} & {c["id"] for c in data["transfer_exam"]}:
        raise ValueError("Exam releases overlap")
    data["specification"]["radii_m"] = list(tt.RADII)
    data["specification"]["budget"] = list(tt.WIDTHS)
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists() and _read(PLAN) != data:
        raise ValueError("Changed independent training replication")
    _write(PLAN, data)


class Teacher(tt.opt.Player):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, population=None, bank=None, mode="regulation", **kwargs)


def teaching_course(a, source, plan, output):
    ordinary = tt.mpc.play

    def with_search(*args, **kwargs):
        actor = args[10]
        if actor.population is None:
            actor.population = pilot.TimedPopulation(
                tt.opt.MotorPrior(), args[4], args[5], args[3]
            )
        result = ordinary(*args, **kwargs)
        result["extra_search"] = actor.expanded
        return result

    with (
        patch.object(base.season, "Player", Teacher),
        patch.object(tt.opt, "RNG", tt.SALT),
        patch.object(tt.mpc, "play", with_search),
    ):
        base.evaluate(a, source, plan, output)


def parity(a):
    from tempfile import TemporaryDirectory

    source = _read(pilot.OUT)["rows"][0]
    teacher = source["arms"]["regulation"]
    a.deck = "practice"
    a.n = 1
    a.mode = "live"
    a.resume = False
    with TemporaryDirectory() as temp:
        plan = Path(temp) / "assigned.json"
        dest = Path(temp) / "observed.json.gz"
        _write(plan, dict(practice=[source["card"]]))
        teaching_course(a, tt.CARRY, plan, dest)
        row = _read(dest)["rows"][0]
        if (
            row["actions"] != teacher["actions"]
            or not pilot.same_trace(row["events"], teacher["events"])
            or row["memory"] != teacher["memory"]
            or row["placements"] != teacher["placements"]
        ):
            raise ValueError("Teacher wrapper differs from the original")
        _write(
            ROOT / "compatibility.json",
            dict(
                source=_hash(pilot.OUT),
                id=source["card"]["id"],
                controls=len(row["actions"]),
                updates=row["planner"]["updates"],
                paid=row["score"]["learner"],
                exact_actions=True,
                exact_placements=True,
                exact_final_motor_memory=True,
            ),
        )


def train(a):
    design = _read(PLAN)
    if (
        design["prior"] != _hash(START)
        or design["ordinary"] != _hash(ORIGINAL)
        or _read(ROOT / "compatibility.json")["source"] != _hash(pilot.OUT)
    ):
        raise ValueError("Training ancestry changed")
    a.deck = "practice"
    a.n = 96
    a.mode = "live"
    a.resume = a.resume and TEACH.exists()
    teaching_course(a, START, PLAN, TEACH)


def compare(paths, cards):
    groups = {}
    for k, p in paths.items():
        doc = _read(p)
        if doc["cards"][: len(cards)] != cards or len(doc["rows"]) < len(cards):
            raise ValueError("Incomplete or different assignment")
        groups[k] = doc["rows"][: len(cards)]
    a, b = groups.values()
    return dict(
        groups={k: summarize(cards, rows) for k, rows in groups.items()},
        delta=paired_delta(
            [
                v["score"]["learner"] - u["score"]["learner"]
                for u, v in zip(a, b, strict=True)
            ]
        ),
        shared_offers=matched_subset(a, b),
    )


def exam(a):
    d = _read(TEACH)
    plan = _read(PLAN)
    if d["cards"] != plan["practice"] or len(d["rows"]) != 96:
        raise ValueError("Need full teacher training")
    a.deck = a.stage
    a.n = 24
    a.mode = "frozen"
    path = ROOT / (a.stage + ".json.gz")
    a.resume = a.resume and path.exists()
    base.evaluate(a, TEACH, PLAN, path)


def training_cost():
    plan = _read(PLAN)
    d = _read(TEACH)
    if d["cards"] != plan["practice"] or len(d["rows"]) != 96:
        raise ValueError("Incomplete training")
    out = compare(dict(ordinary=ORIGINAL, teacher=TEACH), plan["practice"])
    notes = [(r, n) for r in d["rows"] for n in r["extra_search"]]
    counts = dict(
        windows=len(notes),
        issued=sum(bool(n["issued"]) for _, n in notes),
        searched_games=sum(bool(r["extra_search"]) for r in d["rows"]),
        games_with_issued_changes=sum(
            any(n["issued"] for n in r["extra_search"]) for r in d["rows"]
        ),
        candidates=sum(level["candidates"] for _, n in notes for level in n["levels"]),
        nominal_native_frames=sum(
            level["native_frames"] for _, n in notes for level in n["levels"]
        ),
        search_cpu_seconds=sum(n["cpu_s"] for _, n in notes),
    )
    out["extra_joint_search"] = counts
    dest = TEACH.with_suffix("").with_suffix(".npz")
    if _hash(dest) != d["checkpoint_sha256"]:
        raise ValueError("Training checkpoint mismatch")
    out["final_checkpoint"] = d["checkpoint_sha256"]
    _write(ROOT / "training.json", out)
    return out


def report():
    d = _read(PLAN)
    result = {"training": training_cost()}
    for k, p in EXAMS.items():
        result[k] = compare(dict(ordinary=p, teacher=ROOT / (k + ".json.gz")), d[k])
    _write(ROOT / "results.json", result)


def verify_exam():
    from .tt143_matched_rescue import verify

    summary = _read(ROOT / "results.json")
    for k, p in EXAMS.items():
        counts = summary[k]["shared_offers"]["outcomes"]
        if counts.get("0_to_1", 0) + counts.get("1_to_0", 0):
            verify(
                dict(ordinary=p, teacher=ROOT / (k + ".json.gz")),
                _read(PLAN)[k],
                counts,
                ROOT,
                k + "-shared",
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "stage", choices=("plan", "parity", "train", "cost", *EXAMS, "report", "verify")
    )
    p.add_argument("--feeds", type=Path, default=Path("/tmp/tt25-rallies.json"))
    p.add_argument("--resume", action="store_true")
    p.set_defaults(cap=240)
    a = p.parse_args()
    if a.stage == "plan":
        seal()
    elif a.stage == "parity":
        parity(a)
    elif a.stage == "train":
        train(a)
    elif a.stage == "verify":
        verify_exam()
    elif a.stage == "cost":
        training_cost()
    elif a.stage == "report":
        report()
    else:
        exam(a)

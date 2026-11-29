"""Separate the motor experience acquired during reuse learning from label lookup at test time."""

import argparse
from pathlib import Path
from unittest.mock import patch

from . import tt207_reuse_retention as exam
from .tt4_transfer_trial import _hash, _read, _write
from .tt111_course_report import summarize

ROOT = Path("artifacts/tt218_reuse_components")
PLAN = ROOT / "protocol.json"
SOURCE = exam.SOURCES["reuse"]


def seal():
    if not _read(exam.ROOT / "results.json")["improved"]:
        raise ValueError("The held transfer result was absent")
    orig = _read(exam.PLAN)
    design = dict(
        assessment=orig["assessment"],
        motor=_hash(SOURCE),
        bank=_hash(SOURCE.with_suffix("").with_suffix(".npz")),
        parent=_hash(exam.PLAN),
        measured=_hash(exam.ROOT / "results.json"),
        rule=(
            "Qualify why the 187 versus 110 retained gain occurred. Play all 24 assigned TT207 post-24 exam draws "
            "with the attained reuse-trained motor bank, freezing it and masking only its accumulated explicit "
            "reuse-label table. Keep the actual receiver, seven admitted roots, closest-two rule, 28-search budget, "
            "RGB preprocessing and ordinary per-point stochastic sequence. The masked learner still asks for the "
            "same candidate pool and cannot acquire new labels while frozen. Compare complete games against the "
            "two already finished frozen controls on the identical test roster. Intermediate differences decompose "
            "the observed total along this particular ablation order; the mask does not undo earlier effects of "
            "reuse on the training trajectory. Record physically identical opportunities, both players and full "
            "evidence even when no change occurs."
        ),
    )
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists() and _read(PLAN) != design:
        raise ValueError("Assignment changed")
    _write(PLAN, design)


def run(a):
    p = _read(PLAN)
    if (
        _hash(SOURCE) != p["motor"]
        or _hash(SOURCE.with_suffix("").with_suffix(".npz")) != p["bank"]
    ):
        raise ValueError("Different motor experience")
    out = ROOT / "masked.json.gz"
    a.resume = out.exists()
    learner = exam.trial.course.campaign.stream.learner
    with patch.object(learner.season, "Player", exam.trial.Player):
        learner.evaluate(a, SOURCE, PLAN, out)


def report():
    cards = _read(PLAN)["assessment"]
    files = {
        "ordinary": exam.ROOT / "ordinary.json.gz",
        "masked": ROOT / "masked.json.gz",
        "reuse": exam.ROOT / "reuse.json.gz",
    }
    groups = {k: exam.trial.course.rows(p, cards, True) for k, p in files.items()}
    if groups["masked"][0]["memory"]["before"] != groups["reuse"][0]["memory"][
        "before"
    ] or exam.trial.examples(groups["masked"]):
        raise ValueError("Changed more than reuse-label availability")
    comparisons = {}
    for a, b in (("ordinary", "masked"), ("masked", "reuse")):
        comp = exam.trial.course.campaign.compare(cards, groups[a], groups[b])
        comp["identical_whole_commands"] = sum(
            x["actions"] == y["actions"]
            for x, y in zip(groups[a], groups[b], strict=True)
        )
        comparisons[f"{a}_to_{b}"] = comp
    _write(
        ROOT / "results.json",
        dict(
            groups={k: summarize(cards, v) for k, v in groups.items()},
            comparisons=comparisons,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("seal", "run", "report"))
    p.add_argument("--feeds", type=Path, default=Path("/tmp/tt25-rallies.json"))
    p.set_defaults(n=24, mode="frozen", cap=240, deck="assessment")
    a = p.parse_args()
    if a.stage == "seal":
        seal()
    elif a.stage == "run":
        run(a)
    else:
        report()

"""Let the first three earned movements affect a point; consolidate subsequent successes for the next one."""

import argparse
from collections import deque
from pathlib import Path
from unittest.mock import patch

from . import tt143_carry_the_teacher as course
from . import tt151_motor_consolidation as memory
from . import tt165_rally_age as stages
from .tt4_transfer_trial import _hash, _read, _write
from .tt80_course_report import matched_subset
from .tt111_course_report import paired_delta, summarize, validate

ROOT = Path("artifacts/tt166_stable_rally_learning")
PLAN = ROOT / "protocol.json"
OUT = ROOT / "live.json.gz"


class Player(course.learner.season.Player):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        original = self.priors.keep

        def earn(archive, tag):
            learned = original(archive, tag)
            if tag[-1] == 3:
                self.stable = deque(
                    self.priors.online, maxlen=self.priors.online.maxlen
                )
                self.diag["consolidation_started"] += 1
            return learned

        self.priors.keep = earn

    def begin(self):
        self.stable = None
        super().begin()

    def search(self, *args, **kwargs):
        if self.stable is None:
            return super().search(*args, **kwargs)
        durable = self.priors.online
        self.priors.online = self.stable
        try:
            self.diag["consolidated_searches"] += 1
            return super().search(*args, **kwargs)
        finally:
            self.priors.online = durable


def seal():
    control = course.ROOT / "teacher.json.gz"
    boundary = memory.ROOT / "boundary.json.gz"
    coverage = _read(stages.ROOT / "results.json")
    if coverage["immediate_effect_by_stage"]["15"]["own_delta"] >= 0:
        raise ValueError("No evidence of a late learning penalty")
    cards = _read(course.PLAN)["practice"]
    packet = dict(
        practice=cards,
        controls=[_hash(control), _hash(boundary)],
        source=_hash(course.TRAINED),
        prior=_hash(stages.ROOT / "results.json"),
        rule="Use the restored teacher bank and the same 48 true uniform reactive points as TT143. All paid movements continue to enter permanent memory inside and across games. Within a point, read ordinary immediate motor updates through the third actually paid movement, then keep that attained memory view for searches until the point ends. Standard closed-loop sensing and joint replanning continue on every ball. On next game, read every earned movement again, including later acquisitions. The third return was fixed by the independent TT125 early-credit comparison. Compare against ordinary immediate and whole-point-deferred schedules and stratify effects by rally length. The previous 24 matched-boundary games that motivated this do not overlap these 48 launches. A longer fresh course is warranted only if total and median match or exceed both controls, total strictly improves on immediate, and the number reaching 15 does not fall.",
    )
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists() and _read(PLAN) != packet:
        raise ValueError("Changed retained research assignment")
    _write(PLAN, packet)


def run(a):
    d = _read(PLAN)
    if d["source"] != _hash(course.TRAINED):
        raise ValueError("Starting checkpoint changed")
    a.resume = OUT.exists()
    with patch.object(course.learner.season, "Player", Player):
        course.learner.evaluate(a, course.TRAINED, PLAN, OUT)


def report():
    plan = _read(PLAN)
    files = [course.ROOT / "teacher.json.gz", memory.ROOT / "boundary.json.gz", OUT]
    if [_hash(p) for p in files[:2]] != plan["controls"]:
        raise ValueError("Control changed")
    docs = [_read(p) for p in files]
    groups = {}
    for name, d in zip(("immediate", "deferred", "stable"), docs, strict=True):
        if len(d["rows"]) != 48 or d["cards"] != plan["practice"]:
            raise ValueError("Incomplete evaluation")
        for i, (c, r) in enumerate(zip(d["cards"], d["rows"], strict=True)):
            validate(c, r)
            if i and r["memory"]["before"] != d["rows"][i - 1]["memory"]["after"]:
                raise ValueError("Durable learning reset")
            if name == "stable" and r["planner"].get("consolidation_started", 0) != int(
                r["score"]["learner"] >= 3
            ):
                raise ValueError("Expected earned consolidation switch")
        groups[name] = summarize(d["cards"], d["rows"])
    stable = groups["stable"]
    result = dict(
        groups=groups,
        comparisons={},
        advance=stable["own"] > groups["immediate"]["own"]
        and all(
            stable["own"] >= control["own"]
            and stable["median"] >= control["median"]
            and stable["at_least_15"] >= control["at_least_15"]
            for control in list(groups.values())[:2]
        ),
    )
    for name, u in zip(("immediate", "deferred"), docs[:2], strict=True):
        v = docs[-1]
        result["comparisons"][name] = dict(
            by_age=stages.effects(u, v),
            paired=paired_delta(
                [
                    b["score"]["learner"] - a["score"]["learner"]
                    for a, b in zip(u["rows"], v["rows"], strict=True)
                ]
            ),
            shared=matched_subset(u["rows"], v["rows"]),
        )
    _write(ROOT / "results.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("seal", "run", "report"))
    p.add_argument("--feeds", type=Path, default=Path("/tmp/tt25-rallies.json"))
    p.set_defaults(deck="practice", mode="live", n=48, cap=240)
    a = p.parse_args()
    if a.stage == "seal":
        seal()
    elif a.stage == "run":
        run(a)
    else:
        report()

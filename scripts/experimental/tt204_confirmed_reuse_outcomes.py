"""Does the learned pairing between an issued movement and its actual outcome matter?"""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt198_reused_motion_credit as parent
from .tt4_transfer_trial import _hash, _read, _write
from .tt111_course_report import summarize

ROOT = Path("artifacts/tt204_confirmed_reuse_outcomes")
PLAN = ROOT / "protocol.json"
SOURCE = parent.ROOT / "live.json.gz"
CACHE = parent.ROOT / "earned-reuse.json"


class Shuffled(parent.Uses):
    """The learner sees the same number of paid and failed uses, paired by chance."""

    def add(self, item):
        super().add(item)
        self._labeled = None

    def labeled_history(self):
        if not self.history:
            return ()
        if self._labeled is None:
            history = list(self.history)
            order = np.random.default_rng(20471012 + len(history)).permutation(len(history))
            self._labeled = [(motion, query, history[j][2]) for (motion, query, _), j in zip(history, order, strict=True)]
        return self._labeled


class ShuffledPlayer(parent.Player):
    table = Shuffled


def seal():
    if not _read(parent.ROOT / "results.json")["provisional"] or not _read(parent.ROOT / "verified-rescues.json")["confirmed_answered_rescue"]:
        raise ValueError("First matched course failed to qualify")
    full = _read(parent.course.PLAN)["practice"]
    course = _read(SOURCE)
    if course["cards"] != full[:24] or parent.examples(course["rows"])[-parent.CAPACITY:] != _read(CACHE):
        raise ValueError("Wrong first block or reuse memory")
    plan = dict(
        practice=full[24:48], source=_hash(SOURCE), bank=_hash(SOURCE.with_suffix("").with_suffix(".npz")),
        reuse=_hash(CACHE), primary_draws=len(set(c["reply_seed"] for c in full[:48])),
        distinct_releases=len({c["id"] for c in full[24:48]}),
        rule=(
            "Continue from the exact TT198 after-24 motor and reuse memories into the next 24 preassigned "
            "full games. Every opponent stream is fresh. Some measured releases recur. Compare actual "
            "context/movement/outcome associations to deterministic random reassignment of all earned "
            "outcomes among each control's own recorded context/movement pairs. The control preserves "
            "paid and missed label counts, candidate count, regulation search, action exposure and "
            "compute budget per query. The two copies learn independently after their first changed "
            "action. Individual exposures can subsequently differ. Include every assigned game. "
            "Also compare to immediate ordinary learning on the same 24 draws from its separate first "
            "24 games. Follow up with held frozen assessment on disjoint releases if actual association "
            "improves total over both shuffled and ordinary, beats shuffled on more games than it loses, "
            "and the count reaching 15 equals or exceeds both. Report physically matched changes and "
            "both players irrespective of threshold."
        ),
    )
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists() and _read(PLAN) != plan:
        raise ValueError("Assignment changed")
    _write(PLAN, plan)


def run(a):
    d = _read(PLAN)
    if (_hash(SOURCE), _hash(SOURCE.with_suffix("").with_suffix(".npz")), _hash(CACHE)) != (d["source"],d["bank"],d["reuse"]):
        raise ValueError("Changed starting learner")
    out = ROOT / (a.stage + ".json.gz")
    previous = _read(CACHE)
    a.resume = out.exists()
    if a.resume:
        previous += parent.examples(_read(out)["rows"])
    cls = parent.Player if a.stage == "actual" else ShuffledPlayer
    def construct(*args, **kwargs):
        return cls(*args, prior_examples=previous, **kwargs)
    course = parent.course.campaign.stream.learner
    with patch.object(course.season, "Player", construct):
        course.evaluate(a, SOURCE, PLAN, out)


def report():
    cards = _read(PLAN)["practice"]
    rows = {}
    for label in ("actual","shuffled"):
        group = parent.course.rows(ROOT / (label + ".json.gz"), cards, False)
        if group[0]["memory"]["before"] != _read(SOURCE)["rows"][-1]["memory"]["after"]:
            raise ValueError("Motor bank restarted between blocks")
        rows[label] = group
        _write(ROOT / (label + "-reuse.json"), (_read(CACHE)+parent.examples(group))[-parent.CAPACITY:])
    d = _read(parent.course.ROOT / "live-48.json.gz")
    if d["cards"][24:48] != cards:
        raise ValueError("Ordinary course differs")
    rows["ordinary"] = d["rows"][24:48]
    metrics = {k:summarize(cards,v) for k,v in rows.items()}
    comparisons = {k:parent.course.campaign.compare(cards, rows[k], rows["actual"]) for k in ("shuffled","ordinary")}
    result = dict(scores=metrics, to_actual=comparisons)
    comparison = comparisons["shuffled"]["paired"]
    result["qualified_for_held"] = (
        metrics["actual"]["own"] > max(metrics[k]["own"] for k in comparisons)
        and comparison["better"] > comparison["worse"]
        and metrics["actual"]["at_least_15"] >= max(metrics[k]["at_least_15"] for k in comparisons)
    )
    _write(ROOT / "results.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("seal","actual","shuffled","report"))
    p.add_argument("--feeds", type=Path, default=Path("/tmp/tt25-rallies.json"))
    p.set_defaults(n=24, mode="live", cap=240, deck="practice", fresh_practice_draws=True)
    a = p.parse_args()
    if a.stage == "seal":
        seal()
    elif a.stage == "report":
        report()
    else:
        run(a)

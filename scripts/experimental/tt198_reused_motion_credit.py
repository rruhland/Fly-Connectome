"""Learn when a previously acquired joint movement works again on the current body."""

import argparse
from collections import deque
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt187_continued_ordinary_skill as course
from .tt4_transfer_trial import _hash, _read, _write
from .tt38_joint_mpc import query
from .tt111_course_report import summarize
from .tt120_native_continuation import ContinuePlayer

ROOT = Path("artifacts/tt198_reused_motion_credit")
PLAN = ROOT / "protocol.json"
N = 24
CAPACITY = 256


def signature(goals):
    return sha256(np.asarray(goals, dtype="<f8").tobytes()).hexdigest()


class Uses:
    """Store an observed context, the particular reused motion, and its later outcome."""

    def __init__(self, previous=()):
        self.history = deque(maxlen=CAPACITY)
        for item in previous:
            self.add(item)

    def add(self, item):
        self.history.append((item["motion"], np.asarray(item["query"]), item["paid"]))

    def labeled_history(self):
        return self.history

    def select(self, candidates, key, limit):
        ids = [signature(motion) if online else None for motion, online in candidates]
        scores = np.arange(len(ids), dtype=float)
        # The two most similar roots remain. Utility can move other nearby roots
        # into or out of the ordinary seven places without adding a simulation.
        utility = {}
        for motion, previous, paid in self.labeled_history():
            if motion not in ids[2:]:
                continue
            distance = float(np.linalg.norm(key - previous))
            if distance > 2.5:
                continue
            w = np.exp(-0.5 * (distance / 1.25) ** 2)
            utility[motion] = utility.get(motion, 0.) + w * (1. if paid else -2.)
        for i in range(2, len(ids)):
            scores[i] -= np.clip(2.8 * utility.get(ids[i], 0.), -4., 4.)
        order = list(range(min(2, len(ids)))) + list(2 + np.argsort(scores[2:], kind="stable"))
        return order[:limit], ids


class Player(ContinuePlayer):
    table = Uses

    def __init__(self, *args, prior_examples=(), **kwargs):
        super().__init__(*args, **kwargs)
        self.uses = self.table(prior_examples)
        self.lookup = self.priors.priors
        self.priors.priors = self.retrieve
        original = self.priors.keep

        def paid(archive, tag):
            self.credit(True)
            return original(archive, tag)

        self.priors.keep = paid

    def begin(self):
        super().begin()
        self.used = None
        self.issued = {}

    def retrieve(self, x, q, reference, limit):
        options = self.lookup(x, q, reference, limit + 4)
        self.cue = query(x, q, reference)
        order, ids = self.uses.select(options, self.cue, limit)
        self.issued = {id(options[i][0]): ids[i] for i in order if ids[i] is not None}
        self.diag["reuse_queries"] += 1
        self.diag["changed_slate"] += int(order != list(range(min(limit, len(options)))))
        self.diag["replaced_root"] += int(any(i >= limit for i in order))
        return [options[i] for i in order]

    def step(self, tick, eye, x, q, reference, base):
        answer = super().step(tick, eye, x, q, reference, base)
        if self.best is None or self.tick != tick or not self.notes or self.notes[-1].get("chosen") != "credited":
            return answer
        # Identity distinguishes a truly accepted original paid root from a
        # derivative, a warm continuation, or an unselected neighbor.
        motion = self.issued.get(id(self.best))
        if motion is None or not np.array_equal(answer, self.best[0]):
            raise ValueError("Selected credited motion lacks an actually issued first command")
        if np.any(answer[:5] != reference[:5]):
            self.used = self.notes[-1], motion, self.cue.copy()
        return answer

    def credit(self, paid):
        if self.used is not None:
            note, motion, cue = self.used
            item = dict(motion=motion, query=cue.tolist(), paid=paid)
            note["reuse_outcome"] = item
            self.uses.add(item)
            self.diag["reuse_paid" if paid else "reuse_missed"] += 1
        self.used = None

    def missed(self, archive):
        self.credit(False)


def examples(rows):
    return [n["reuse_outcome"] for row in rows for n in row["searches"] if "reuse_outcome" in n]


def seal():
    cards = _read(course.PLAN)["practice"][:N]
    plan = dict(
        practice=cards, parent=_hash(course.START), parent_bank=_hash(course.START.with_suffix("").with_suffix(".npz")),
        rule=(
            "Start from the TT180 physically acquired after-48 bank with an empty context/outcome table. "
            "Play the first 24 TT187 points with a persistent table of the last 256 confirmed direct "
            "uses of earlier paid joint paths. On each earned return or real terminal miss, bind its "
            "outcome to the most recently reselected exact credited root that produced an actual joint "
            "reference on this approach. Other intervening actions may also contribute. Update the standard "
            "motor bank on all actual returns as usual. Each search sees the same number of candidates "
            "as ordinary control, with the closest two always retained. No context receives credit for "
            "being merely nominated, for an unissued prediction, or from a referee trajectory. Test whether "
            "these direct experiences can improve short and long points. Advance a fresh equal-budget "
            "control on the next 24 only if total and median both improve, games reaching 15 do not "
            "fall, and at least one physically identical incoming miss becomes a paid, answered return. "
            "Do not conflate changes on later diverging balls with immediate motor rescues."
        ),
    )
    ROOT.mkdir(exist_ok=True)
    if PLAN.exists() and _read(PLAN) != plan:
        raise ValueError("Assigned practice changed")
    _write(PLAN, plan)


def run(a):
    d = _read(PLAN)
    if _hash(course.START) != d["parent"] or _hash(course.START.with_suffix("").with_suffix(".npz")) != d["parent_bank"]:
        raise ValueError("Acquired motor bank changed")
    output = ROOT / "live.json.gz"
    a.resume = output.exists()
    history = examples(_read(output)["rows"]) if a.resume else []
    make = lambda *v, **kw: Player(*v, prior_examples=history, **kw)
    with patch.object(course.campaign.stream.learner.season, "Player", make):
        course.campaign.stream.learner.evaluate(a, course.START, PLAN, output)


def report():
    cards = _read(PLAN)["practice"]
    changed = course.rows(ROOT / "live.json.gz", cards, False)
    saved = _read(course.ROOT / "live-24.json.gz")
    ordinary = saved["rows"]
    if len(ordinary) != N or saved["cards"][:N] != cards or ordinary[0]["memory"]["before"] != changed[0]["memory"]["before"]:
        raise ValueError("Original 24 are not a matched comparison")
    totals = [summarize(cards, r) for r in (ordinary, changed)]
    comparison = course.campaign.compare(cards, ordinary, changed)
    actual = examples(changed)
    _write(ROOT / "earned-reuse.json", actual[-CAPACITY:])
    result = dict(
        ordinary=totals[0], active=totals[1], paired=comparison,
        earned_labels=len(actual), paid_labels=sum(r["paid"] for r in actual),
        searches={k:sum(r["planner"].get(k, 0) for r in changed)
                  for k in ("reuse_queries", "changed_slate", "replaced_root", "reuse_paid", "reuse_missed")},
        next_check="An otherwise qualifying paired 0-to-1 still requires independent replay and an actual opponent answer.",
        provisional=bool(totals[1]["own"] > totals[0]["own"] and totals[1]["median"] > totals[0]["median"]
                         and totals[1]["at_least_15"] >= totals[0]["at_least_15"]
                         and comparison["shared"]["outcomes"].get("0_to_1", 0)),
    )
    _write(ROOT / "results.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("seal", "run", "report"))
    p.add_argument("--feeds", type=Path, default=Path("/tmp/tt25-rallies.json"))
    p.set_defaults(n=N, cap=240, mode="live", deck="practice")
    a = p.parse_args()
    if a.stage == "seal":
        seal()
    elif a.stage == "run":
        run(a)
    else:
        report()

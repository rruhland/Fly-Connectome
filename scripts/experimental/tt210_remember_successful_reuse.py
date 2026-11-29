"""Recover a motion that worked twice when its paid fragment has left working memory."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt204_confirmed_reuse_outcomes as previous
from .tt4_transfer_trial import _hash, _read, _write
from .tt111_course_report import summarize

base = previous.parent
ROOT = Path("artifacts/tt210_remember_successful_reuse")
PLAN = ROOT / "protocol.json"
SOURCE = previous.ROOT / "actual.json.gz"
CACHE = previous.ROOT / "actual-reuse.json"
ARCHIVE = ROOT / "confirmed-programs.npz"
RADIUS = 1.25


def select_old(cue, history, available):
    """Use actual reuse evidence local to this observed context, including failures."""
    evidence = {}
    closest = {}
    for motion, old, paid in history:
        if motion not in available:
            continue
        d = float(np.linalg.norm(cue - old))
        if d > RADIUS:
            continue
        weight = float(np.exp(-0.5 * (d / RADIUS) ** 2))
        evidence[motion] = evidence.get(motion, 0.0) + weight * (1 if paid else -2)
        if paid:
            closest[motion] = min(closest.get(motion, np.inf), d)
    supported = [m for m in closest if evidence[m] > 0]
    return min(supported, key=closest.get, default=None)


class Player(base.Player):
    def __init__(self, *args, programs, allow_old, **kw):
        super().__init__(*args, **kw)
        self.programs = dict(programs)
        self.allow_old = allow_old
        self.bank_stamp = None
        self.recent = set()

    def begin(self):
        super().begin()
        self.pending_program = None
        self.offered_old = None

    def retrieve(self, x, q, reference, limit):
        options = super().retrieve(x, q, reference, limit)
        bank = self.priors.online
        newest = bank[-1] if bank else None
        if newest is not self.bank_stamp:
            self.bank_stamp = newest
            self.recent = {base.signature(g) for _, g, _ in bank}
        self.offered_old = None
        if self.allow_old and len(options) >= 3:
            motion = select_old(
                self.cue, self.uses.history, self.programs.keys() - self.recent
            )
            if motion is not None:
                new = self.programs[motion].copy()
                self.issued.pop(id(options[-1][0]), None)
                self.issued[id(new)] = motion
                options[-1] = (new, True)
                self.offered_old = motion
                self.diag["old_reuse_proposed"] += 1
        return options

    def step(self, tick, eye, x, q, reference, base_ref):
        action = super().step(tick, eye, x, q, reference, base_ref)
        if self.used is not None and self.used[0]["tick"] == tick:
            _, motion, _ = self.used
            self.pending_program = self.best.copy()
            if base.signature(self.pending_program) != motion:
                raise ValueError(
                    "Learned outcome must describe the program actually issued"
                )
            if motion == self.offered_old:
                self.diag["old_reuse_issued"] += 1
                self.used[0]["reactivated_old"] = True
        return action

    def credit(self, paid):
        issued = self.used
        program = self.pending_program
        super().credit(paid)
        if issued is None:
            return
        note, motion, _ = issued
        if program is None or base.signature(program) != motion:
            raise ValueError("Lost issued motion at outcome")
        note["used_joint_program"] = program.tolist()
        self.programs[motion] = program
        retained = {name for name, _, _ in self.uses.history}
        self.programs = {m: g for m, g in self.programs.items() if m in retained}
        self.pending_program = None


def seal():
    raw = _read(CACHE)
    needed = {v["motion"] for v in raw}
    found = {}
    inputs = [
        base.course.START.with_suffix("").with_suffix(".npz"),
        base.ROOT / "live-12.npz",
        base.ROOT / "live.npz",
        previous.ROOT / "actual-12.npz",
        previous.ROOT / "actual.npz",
    ]
    for path in inputs:
        with np.load(path) as z:
            for g in z["goals"]:
                key = base.signature(g)
                if key in needed:
                    found[key] = g
    if found.keys() != needed:
        raise ValueError(
            "An actual reused action is missing from the physical practice checkpoints"
        )
    with np.load(inputs[-1]) as z:
        current = {base.signature(g) for g in z["goals"]}
    ROOT.mkdir(exist_ok=True)
    keys = sorted(found)
    if not ARCHIVE.exists():
        np.savez_compressed(ARCHIVE, keys=keys, goals=[found[k] for k in keys])
    with np.load(ARCHIVE) as z:
        if list(z["keys"]) != keys or any(
            base.signature(g) != k for k, g in zip(z["keys"], z["goals"], strict=True)
        ):
            raise ValueError("Changed confirmed joint actions")
    full = _read(base.course.PLAN)["practice"]
    plan = dict(
        practice=full[48:72],
        parent=_hash(SOURCE),
        bank=_hash(inputs[-1]),
        labels=_hash(CACHE),
        programs=_hash(ARCHIVE),
        prior_entries=len(raw),
        distinct_programs=len(keys),
        distinct_forgotten_paid=len(
            {v["motion"] for v in raw if v["paid"] and v["motion"] not in current}
        ),
        rule=(
            "From the same actual TT204 attained motor and reuse memories, continue two online arms through "
            "the next 24 full-range preassigned reactive point streams. One uses ordinary TT198 retrieval. "
            "The other can recover one previously issued and positively reused joint program once all copies "
            "have disappeared from the 768 earning window. Work from the latest 256 real reuse labels. "
            "Only recover a program within 1.25 normalized public context units and positive local signed "
            "utility. Replace only the last root, retaining both nearest roots and equal search size. Include "
            "all episodes and actual opponent answers. Test if long memory raises median and total without "
            "reducing the count reaching 15; require at least one new, physically identical paid and answered "
            "arrival before a larger continuation. A past failure can veto eligibility. This expands storage "
            "for experienced actions without reserving any working-memory slots or adding extra trial rollouts."
        ),
    )
    if PLAN.exists() and _read(PLAN) != plan:
        raise ValueError("Changed learner or course")
    _write(PLAN, plan)


def run(a):
    p = _read(PLAN)
    if any(
        _hash(f) != p[k]
        for f, k in (
            (SOURCE, "parent"),
            (SOURCE.with_suffix("").with_suffix(".npz"), "bank"),
            (CACHE, "labels"),
            (ARCHIVE, "programs"),
        )
    ):
        raise ValueError("Changed acquired programs or source")
    prior = _read(CACHE)
    with np.load(ARCHIVE) as z:
        programs = dict(zip(z["keys"].tolist(), z["goals"], strict=True))
    out = ROOT / (a.stage + ".json.gz")
    a.resume = out.exists()
    if a.resume:
        rows = _read(out)["rows"]
        prior += base.examples(rows)
        for r in rows:
            for note in r["searches"]:
                if "used_joint_program" in note:
                    g = np.asarray(note["used_joint_program"])
                    if base.signature(g) != note["reuse_outcome"]["motion"]:
                        raise ValueError("Lost paid or failed action on resume")
                    programs[base.signature(g)] = g
    actor = lambda *v, **kw: Player(
        *v,
        programs=programs,
        allow_old=a.stage == "remember",
        prior_examples=prior,
        **kw,
    )
    learner = base.course.campaign.stream.learner
    with patch.object(learner.season, "Player", actor):
        learner.evaluate(a, SOURCE, PLAN, out)


def report():
    cards = _read(PLAN)["practice"]
    rows = {
        k: base.course.rows(ROOT / (k + ".json.gz"), cards, False)
        for k in ("recent", "remember")
    }
    metrics = {k: summarize(cards, v) for k, v in rows.items()}
    for k, group in rows.items():
        if group[0]["memory"]["before"] != _read(SOURCE)["rows"][-1]["memory"]["after"]:
            raise ValueError("Wrong continuing bank")
        metrics[k]["old_nominations"] = sum(
            r["planner"].get("old_reuse_proposed", 0) for r in group
        )
        metrics[k]["old_direct_issues"] = sum(
            r["planner"].get("old_reuse_issued", 0) for r in group
        )
        _write(
            ROOT / (k + "-reuse.json"),
            (_read(CACHE) + base.examples(group))[-base.CAPACITY :],
        )
    diff = base.course.campaign.compare(cards, rows["recent"], rows["remember"])
    a, b = metrics["recent"], metrics["remember"]
    gate = (
        b["own"] > a["own"]
        and b["median"] > a["median"]
        and b["at_least_15"] >= a["at_least_15"]
        and bool(diff["shared"]["outcomes"].get("0_to_1", 0))
    )
    _write(
        ROOT / "results.json",
        dict(groups=metrics, comparison=diff, requires_answered_replay=gate),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("seal", "recent", "remember", "report"))
    parser.add_argument("--feeds", type=Path, default=Path("/tmp/tt25-rallies.json"))
    parser.set_defaults(
        n=24, cap=240, mode="live", deck="practice", fresh_practice_draws=True
    )
    a = parser.parse_args()
    if a.stage == "seal":
        seal()
    elif a.stage == "report":
        report()
    else:
        run(a)

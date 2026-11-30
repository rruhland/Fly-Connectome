"""Compare short and unrestricted training histories on the same held match streams at two ages."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt211_open_short_scaffold as short
from .tt4_transfer_trial import _hash, _read, _write
from .tt49_cumulative_memory import identical, load_rows
from .tt111_course_report import paired_delta, records, summarize
from .tt119_short_experience import bank_model
from .tt179_generalization_curve import coverage

ROOT = Path("artifacts/tt229_matched_curriculum_retention")
PLAN = ROOT / "protocol.json"
AFTER = ROOT / "ordinary-32.json.gz"
BEFORE = short.full.START


def seal():
    cards = short.checked()["assessment"]
    snapshots = [short.full.ROOT / f"live-{n}.json.gz" for n in (24, 36)]
    docs = [_read(p) for p in snapshots]
    first, final = [load_rows(p) for p in snapshots]
    r = docs[1]["rows"]
    if docs[0]["rows"] != r[:24] or len(r) != 36:
        raise ValueError("Different full-practice history")
    counts = [row["planner"].get("credited_fragments", 0) for row in r[24:]]
    overlap = len(final) - sum(counts)
    if not 0 < overlap <= len(first) or not all(
        identical(a, b) for a, b in zip(first[-overlap:], final[:overlap], strict=True)
    ):
        raise ValueError("Cannot reconstruct without losing original motor experience")
    with np.load(short.weights(snapshots[0])) as weights:
        state = bank_model(first, int(weights["serial"]))
    cursor = overlap
    target = None
    for i, (row, n) in enumerate(zip(r[24:], counts, strict=True), 25):
        if state.priors.digest() != row["memory"]["before"]:
            raise ValueError("Motor history mismatch before earned action")
        state.serial += 1
        earned = final[cursor : cursor + n]
        if any(tag[:2] != ("live", state.serial) for _, _, tag in earned):
            raise ValueError("Foreign earned fragment")
        state.priors.online.extend(earned)
        cursor += n
        if state.priors.digest() != row["memory"]["after"]:
            raise ValueError("Motor history mismatch after earned action")
        if i == 32:
            target = bank_model(list(state.priors.online), state.serial)
    ROOT.mkdir(exist_ok=True)
    checksum = short.course.save(target, short.weights(AFTER))
    _write(
        AFTER,
        dict(
            cards=docs[1]["cards"][:32],
            rows=r[:32],
            serial=target.serial,
            checkpoint_sha256=checksum,
        ),
    )
    plan = dict(
        assessment=cards,
        source_before=_hash(BEFORE),
        source_after=_hash(AFTER),
        weights=checksum,
        course=_hash(short.PLAN),
        reconstruction=[_hash(v) for v in snapshots],
        rule=(
            "TT211 showed retained improvement for the short-trained arm after 32 unrestricted games. Test whether "
            "the unrestricted-trained arm also improves at the same game boundary. Both original histories had "
            "294 practice receives, then the same 32 full assignments. Reconstruct the ordinary learner immediately "
            "after game 32 by exact validated FIFO fragment add/evict between its immutable 24- and 36-game "
            "snapshots. Confirm every point's before/after digest including future 33–36 without using those added "
            "movements in 32. Freeze both ordinary checkpoints on the same 16 held TT211 streams. Report all "
            "four conditions, proximal and retained contrasts and paired difference of changes across release. "
            "These are new comparison arms on an existing held test and observed short learner results."
        ),
    )
    if PLAN.exists() and _read(PLAN) != plan:
        raise ValueError("Changed matched curriculum comparison")
    _write(PLAN, plan)


def run(stage, feeds):
    p = _read(PLAN)
    src = BEFORE if stage == "before" else AFTER
    if _hash(src) != p["source_" + stage] or _hash(short.PLAN) != p["course"]:
        raise ValueError("Changed training source or assignment")
    out = ROOT / f"{stage}.json.gz"
    a = argparse.Namespace(
        n=len(p["assessment"]),
        deck="assessment",
        mode="frozen",
        cap=240,
        feeds=feeds,
        resume=out.exists(),
    )
    with patch.object(short.season, "Player", short.ContinuePlayer):
        short.drill.history.learner.evaluate(a, src, PLAN, out)
    records(out, PLAN, "assessment")


def report():
    cards = _read(PLAN)["assessment"]
    groups = {}
    for stage in ("before", "after"):
        for name, dir, src in (
            ("short", short.ROOT, short.START if stage == "before" else short.LIVE),
            ("ordinary", ROOT, BEFORE if stage == "before" else AFTER),
        ):
            d = _read(dir / f"{stage}.json.gz")
            short.id_line(d, cards, _read(src)["rows"][-1]["memory"]["after"], True)
            groups[name + "_" + stage] = d["rows"]
    sb, sa, ob, oa = (
        groups[k]
        for k in ("short_before", "short_after", "ordinary_before", "ordinary_after")
    )
    score = lambda r: r["score"]["learner"]
    changes = [
        (score(s2) - score(s1)) - (score(o2) - score(o1))
        for s1, s2, o1, o2 in zip(sb, sa, ob, oa, strict=True)
    ]
    _write(
        ROOT / "results.json",
        dict(
            groups={k: summarize(cards, v) for k, v in groups.items()},
            consistent_plane_coverage={k: coverage(v) for k, v in groups.items()},
            paired={
                k: short.compared(cards, a, b)
                for k, a, b in (
                    ("final_short_over_ordinary", oa, sa),
                    ("initial_short_over_ordinary", ob, sb),
                    ("ordinary_change", ob, oa),
                    ("short_change", sb, sa),
                )
            },
            difference_in_changes=paired_delta(changes),
            release_differences=changes,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("seal", "before", "after", "report"))
    p.add_argument("--feeds", type=Path, default=Path("/tmp/tt25-rallies.json"))
    a = p.parse_args()
    if a.stage == "seal":
        seal()
    elif a.stage == "report":
        report()
    else:
        run(a.stage, a.feeds)

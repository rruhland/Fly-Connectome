"""Offline numeric Ready v3 replay with practice between recorded attempts.

No live input. The recorded, acknowledged references drive the response learner
even when a proposed action differs. Keep any local observations and report private.
"""
import argparse
import gzip
import json
from pathlib import Path
import re

from .motion_school122_panel import Session, NAMES, prior, active, body, weights

NOTE = ("Offline replay. Each measured response follows the logged target. "
        "No physical bounce score, release permission or readiness decision.")


def report(records, *, local=True):
    model = prior.settings()
    if local:
        # Reuse the earlier chronological, one-reference, no-mixed-recording check.
        valid = active.policy.Session(model)
    history = Session("table")
    log = []
    for i, doc in enumerate(records, 1):
        if local:
            valid.consume(doc)
        choice = history.choice
        actor = body.install(model, weights()[choice])
        row = active.replay(doc, actor, history.curve)
        baseline = active.replay(doc, model, history.curve)
        assert len(row.proposals) == len(baseline.proposals)
        counts = dict(overlap=0, changed_vs_logged=0, changed_vs_earlier=0)
        for n, (a, b) in enumerate(zip(row.proposals, baseline.proposals, strict=True)):
            step = row.attempt.steps[n]
            receipt, obs = step.receipt, step.observation
            if a.enabled and receipt and receipt.valid and obs.active:
                counts["overlap"] += 1
                proposal = active.base.counts(a.change, (0.,)*5)
                observed = active.base.counts(receipt.issued, obs.ref)
                counts["changed_vs_logged"] += proposal != observed
                counts["changed_vs_earlier"] += a.change != b.change
        # Apply only at the end. No score from a physical recording.
        lesson = history.next(row)
        error = None if not lesson else [round(x/lesson["n"], 4) for x in lesson["abs_error"]]
        log.append(dict(offer=i, synthetic=doc.get("synthetic", False),
            readings=len(row.attempt.steps), intervals=lesson.get("n", 0),
            earlier_fit_absolute_error=error, active_weights=NAMES[choice],
            practice_episodes=672 if lesson else 0, next_weights=NAMES[history.choice],
            total_lessons=history.arm.updates, skipped=list(row.attempt.reasons) if not lesson else [],
            **counts))
    return dict(notice=NOTE, offers=log)


def demo():
    # The CL2092 simulation stores independent time origins at each reset.
    with gzip.open(prior.ROOT/"proxy-0.json.gz") as f:
        docs = json.load(f)["groups"]["ready"]
    return report([row["record"] for row in docs], local=False)


def copies(folder, names):
    # Local numeric copies only. A single input directory keeps files separate
    # from the repository and avoids interpreting names as arbitrary paths.
    folder = Path(folder)
    if not folder.is_dir() or folder.is_symlink() or not names:
        raise ValueError("Expected a local recording folder")
    for name in names:
        if (not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,239}\.json", name, re.IGNORECASE)
                or re.fullmatch(r"CON|PRN|AUX|NUL|COM[0-9]|LPT[0-9]", name.split(".")[0].upper())):
            raise ValueError("Expected a plain local name")
        yield active.reader.load(folder/name)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    modes = parser.add_subparsers(dest="role", required=True)
    modes.add_parser("demo")
    local = modes.add_parser("review")
    local.add_argument("folder", type=Path)
    local.add_argument("names", nargs="+")
    args = parser.parse_args()
    try:
        data = demo() if args.role == "demo" else report(copies(args.folder, args.names))
    except (ValueError, ArithmeticError, OSError, TypeError, AttributeError,
            IndexError, KeyError, RecursionError):
        parser.error("Validation failed. Use saved complete Ready v3 copies in order from one session.")
    print(json.dumps(data, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

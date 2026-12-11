"""Share a native TT595 point only after independently reproducing every target motor choice."""
import argparse
import copy
from pathlib import Path
from statistics import median
from time import process_time

from . import tt595_live_course as course
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json

ROOT = Path("artifacts/tt597_live_miss_ablation")
PLAN = ROOT / "protocol.json"
PHYSICAL = ("card", "shot", "actions", "events", "placements", "opening_count", "closing_count",
            "counted_times", "offers", "reason", "terminal", "visits", "pending", "feedback",
            "motor", "next_index", "readout_after")


class NoNewFaults(course.F.Readout):
    def ingest(self, z, weight=1., save=True):
        if save and z["channel"] in ("legal", "next") and z["value"] == 0.:
            return
        super().ingest(z, weight, save)


def seal():
    ROOT.mkdir(exist_ok=True)
    pins = {str(p): _hash(p) for p in (Path(__file__), course.PLAN, course.BANK)}
    if PLAN.exists():
        if _read(PLAN)["pins"] != pins:
            raise ValueError("Sealed comparison changed")
        return
    _write(PLAN, dict(pins=pins, roster="All 192 preassigned TT595 starts in original order, final 24 primary.",
        target="Hold archive, seven actions, public sensors, tickets, payoff and continuous physics fixed. "
               "Remove only NEW explicit zero legal/actual-next training labels, retain truly observed positives "
               "and all ordinary consequences. Preserve stock warm starts and normal win carry. "
               "Compare natural closing and prior-miss dependency with full TT595 carry.",
        commissioning="Replay original carry from reset native points. First 48 independently native carry streams "
                      "are held only for verification after each target game. No target archive as donor in commissioning.",
        ablation="Try full carry or reset donor points from same draw. Compute target decisions in event order "
                 "using only acquired target weights and preassigned tickets. If a law differs, discard all "
                 "speculative updates and simulate the entire point from its original service with true target policy. "
                 "Seal before running ablation. Reuse includes pending motor commands even on a nonoffer. "
                 "Report reused points, native fallback and history. No checkpoint substitution, no copied target value."))


def shadow(point, card, shot, index, count, ordinal, tickets, book):
    if (point["card"], point["shot"], point["point_index"], point["opening_count"]) != (card, shot, index, count):
        return None
    if point["reason"] == "timeout":
        return None
    # A speculative copy needs only matrix state. The real chronological history stays with book.
    probe = copy.copy(book)
    probe.theta, probe.P, probe.n = book.theta.copy(), book.P.copy(), book.n.copy()
    probe.history = []
    new = copy.copy(point)
    new["motor"] = dict(point["motor"], live_initial_counts=book.n.tolist())
    settled = []
    pending = point["pending"]
    decisions = [*point["visits"], *([pending] if pending is not None else [])]
    transactions = iter(point["feedback"])
    event = next(transactions, None)
    for i, old in enumerate(decisions):
        while event is not None and event["at"] < old["t"]:
            probe.ingest(event)
            event = next(transactions, None)
        if old["ordinal"] != ordinal + i:
            raise ValueError("Unexpected public visit order")
        if old["x"] is None or old["forced_neutral"]:
            k = course.F.ZERO
            notes = dict(explore=False, exploit=k, used=k)
        else:
            k, notes = probe.decision(old["x"], *tickets[old["ordinal"]])
        if k != old["arm"]:
            return None
        settled.append(dict(old, choice=notes))
    while event is not None:
        probe.ingest(event)
        event = next(transactions, None)
    new["pending"] = settled.pop() if pending is not None else None
    new["visits"] = settled
    new["reuse_origin_cpu_s"] = point["point_cpu_s"]
    new["point_cpu_s"] = new["point_wall_s"] = 0.
    book.theta, book.P, book.n = probe.theta, probe.P, probe.n
    book.history.extend(probe.history)
    return new


def run(mode, limit, core):
    seal()
    plan = course.check()
    h = _hash(course.PLAN)
    course.F.S.C.worker([core])
    book = (NoNewFaults if mode == "no_faults" else course.F.Readout)(_read(course.BANK))
    ledger = []
    cpu = process_time()
    for i in range(limit):
        path = ROOT / f"{mode}-{i:03}.json.gz"
        if path.exists():
            entry = _read(path)
            if entry["initial"] != book.stamp() or entry["protocol"] != _hash(PLAN):
                raise ValueError("Invalid saved target history")
            for pt in entry["points"]:
                for e in pt["feedback"]:
                    book.ingest(e)
            if book.stamp() != entry["end"]:
                raise ValueError("Failed to restore complete learner")
            ledger.append(entry["metrics"])
            continue
        roles = ("reset",) if mode == "commission" else ("carry", "reset")
        source = [_read(course.destination("live", i, role)) for role in roles]
        if any(q["protocol"] != h or not q["complete"] or q["i"] != i for q in source):
            raise ValueError("Incomplete donor or different game/protocol")
        d, k = course.context(plan, "live", i)
        tickets = course.tickets(plan, i, "carry", "live")
        initial = book.stamp()
        pts, uses = [], []
        count = order = 0
        start = process_time()
        while True:
            j = len(pts)
            card, shot = course.F.S.match.serve(d, k, j)
            pt, origin = None, None
            for role, donor in zip(roles, source, strict=True):
                if j < len(donor["points"]):
                    pt = shadow(donor["points"][j], card, shot, j, count, order, tickets, book)
                    if pt is not None:
                        origin = role
                        break
            if pt is None:
                pt = course.F.point(card, shot, j, count, book, order, tickets)
            pt["readout_after"] = book.stamp()
            course.audit_labels(pt)
            pts.append(pt)
            uses.append(origin)
            if pt["reason"] == "timeout":
                raise ValueError("Unresolved true streak")
            count, order = pt["closing_count"], pt["next_index"]
            if pt["reason"] == "arm_fault":
                break
        if mode == "commission":
            actual = _read(course.destination("live", i, "carry"))
            if count != actual["returns"] or initial != actual["start_model"] or not actual["complete"]:
                raise ValueError("Native target streak mismatch")
            for a, b in zip(pts, actual["points"], strict=True):
                for field in PHYSICAL:
                    if digest_json(a[field]) != digest_json(b[field]):
                        raise ValueError(f"Target mismatch {i}/{a['point_index']}/{field}")
        else:
            actual = source[0]
        metrics = dict(i=i, score=count, reference=actual["returns"], origins=uses, cpu=process_time()-start,
                       donor_cpu=sum(p["point_cpu_s"] for p in source[0]["points"]),
                       native_reference_cpu=sum(p["point_cpu_s"] for p in actual["points"]))
        _write(path, dict(protocol=_hash(PLAN), mode=mode, points=pts, initial=initial, end=book.stamp(), metrics=metrics))
        ledger.append(metrics)
        if (i+1) % 12 == 0:
            print(mode, i+1, sum(r["score"] for r in ledger), flush=True)
    deck = ledger[course.PRACTICE:] if limit > course.PRACTICE else ledger
    scores = [r["score"] for r in deck]
    baseline = [r["reference"] for r in deck]
    metrics = dict(starts=len(ledger), exam_n=len(deck), median=median(scores), zeros=scores.count(0),
                   scores=scores, reference=baseline, total=sum(scores),
                   total_points=sum(len(r["origins"]) for r in ledger),
                   reused=sum(z is not None for r in ledger for z in r["origins"]),
                   reference_cpu=sum(r["native_reference_cpu"] for r in ledger),
                   donor_cpu=sum(r["donor_cpu"] for r in ledger), marginal_cpu=sum(r["cpu"] for r in ledger),
                   complete_history_updates=len(book.history), end=book.stamp(), invocation_cpu=process_time()-cpu)
    _write(ROOT / f"{mode}-{limit}-summary.json", metrics)
    print(mode, metrics, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("seal", "commission", "no_faults"))
    cli.add_argument("--limit", type=int, default=48)
    cli.add_argument("--core", type=int, default=1)
    args = cli.parse_args()
    if args.mode == "seal":
        seal()
    else:
        run(args.mode, args.limit, args.core)

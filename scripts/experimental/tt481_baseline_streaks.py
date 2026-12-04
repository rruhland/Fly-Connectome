"""Full carried streaks for preassigned starts from the opponent qualification."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import median

from . import tt462_streak_match as match, tt462_streak_witness as referee
from . import tt478_short_qualification as panel
from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path("artifacts/tt481_baseline_streaks")
PLAN = ROOT / "protocol.json"


def seal():
    source = panel.enroll()
    pins = dict(source=_hash(panel.PLAN), arm=_hash(match.checkpoint("carried")))
    if PLAN.exists():
        plan = _read(PLAN)
        if plan["pins"] != pins:
            raise ValueError("Changed evaluation or arm")
        return plan
    cards = source["assessment"][192:216]
    if len(cards) != 24 or any((panel.RUNDIR / f"{c['index']:03d}.json.gz").exists() for c in cards):
        raise ValueError("All selected streams must still be unplayed")
    plan = dict(seed=4811204, assessment=cards, pins=pins,
                shots={str(c["id"]): source["shots"][str(c["id"])] for c in cards},
                continuation_ids=[c["id"] for c in source["assessment"][240:]],
                scope="Frozen TT458 baseline only. Share the assigned first point with the reliability study. "
                "Play each preassigned subsequent serve in the same stream until the first playable arm fault.")
    ROOT.mkdir(exist_ok=True)
    _write(PLAN, plan)
    return plan


def run(plan, core):
    match.motor.worker([core])
    rows = []
    for i, card in enumerate(plan["assessment"]):
        path = ROOT / f"streak-{i:02d}.json.gz"
        data = _read(path) if path.exists() else dict(complete=False, points=[], plan=_hash(PLAN))
        if data["plan"] != _hash(PLAN):
            raise ValueError("Mismatched streak schedule")
        count = match.verify_stream(data, plan, i)
        while not data["complete"]:
            leg = len(data["points"])
            c, s = match.serve(plan, i, leg)
            if leg == 0:
                point = panel.get(c)["point"]
            else:
                with panel.partner.enabled([]):
                    point = match.play_one(match.motor.WORLD[0], c, s, "carried", count)
            correct = referee.update_count(count, referee.native_stats(point["events"]))
            if correct["closing"] != point["closing_count"] or correct["reason"] != point["reason"]:
                raise ValueError("Independent referee differs from the live count")
            count = correct["closing"]
            data["points"].append(dict(point, point_index=leg))
            data.update(complete=point["reason"] == "arm_fault", returns=count)
            match.verify_stream(data, plan, i)
            _write(path, data)
        points = data["points"]
        rows.append(dict(start=card["id"], width=card["exposure"], scored=count,
                         point_scores=[len(p["counted_times"]) for p in points],
                         endings=[p["reason"] for p in points]))
    values = [r["scored"] for r in rows]
    _write(ROOT / "results.json", dict(rows=rows, total=sum(values), median=median(values),
                                       zero=values.count(0), maximum=max(values)))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("seal", "run"))
    parser.add_argument("--core", type=int, default=0)
    args = parser.parse_args()
    plan = seal()
    if args.mode == "run":
        run(plan, args.core)

"""Measure whether carried current-fault labels alone change earned returns."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import median
from unittest.mock import patch

from . import tt574_fault_feedback as matched
from .tt4_transfer_trial import _hash, _read, _write

ROOT = matched.ROOT
PLAN = ROOT / "fault-only-protocol.json"
online = matched.online
public = matched.public


class FaultExperience(online.Experience):
    def update(self, feedback):
        super().update([label for label in feedback if not label["legal"]])


def file(role, index):
    return ROOT / f"fault-only-{index:02}.json.gz"


def play(core):
    inherited = _read(public.PLAN)
    protocol = dict(inherited, source=_hash(public.PLAN),
        pins={**inherited["pins"], str(Path(__file__)): _hash(Path(__file__))},
        comparison="One complementary retrospective arm on the entire original roster. Keep only current "
        "legal=0 observations in the online update. Same original sensorimotor initialization, signed "
        "commands and exploration mechanism. Paid comparison and all-event comparator are separately saved.")
    if PLAN.exists() and _read(PLAN) != protocol:
        raise ValueError("Course identity changed")
    if not PLAN.exists():
        _write(PLAN, protocol)
    with patch.multiple(online, PLAN=PLAN, file=file, Experience=FaultExperience, settle=public.settle):
        online.play("carried", core)


def report():
    previous = None
    deck = online.C.A.check()["deck"]["online"]
    rows = []
    model = _read(online.C.MODEL)["groups"]["balanced"]
    for index, card in enumerate(deck["assessment"]):
        z = _read(file("", index))
        if not z["complete"] or z["protocol"] != _hash(PLAN) or (previous is not None and z["start"] != previous):
            raise ValueError("Incomplete fault-only physical timeline")
        online.C.A.S.match.verify_stream(z, deck, index)
        state = FaultExperience(model, z["start"])
        for point in z["points"]:
            labels, _ = public.settle(point)
            if labels != point["score_feedback"]:
                raise ValueError("Public ledger mismatch")
            state.update(labels)
        if state.dump() != z["current"]:
            raise ValueError("Fault-only endpoint mismatch")
        if index == 0 and z["points"][0]["actions"] != _read(public.file("frozen", 0))["points"][0]["actions"]:
            raise ValueError("Control differed before the first update")
        others = {k:_read(public.file(k,index))["returns"] for k in ("carried","frozen")}
        rows.append(dict(id=card["id"], score=z["returns"], **others, sha256=_hash(file("",index))))
        previous = z["current"]
    values = [r["score"] for r in rows]
    delta = [r["score"]-r["frozen"] for r in rows]
    summary = dict(total=sum(values), median=median(values), zeros=values.count(0), best=max(values),
                   updates=previous["used"], longer_than_frozen=sum(d>0 for d in delta),
                   shorter_than_frozen=sum(d<0 for d in delta), equal_to_frozen=delta.count(0))
    _write(ROOT/"fault-only-results.json",dict(rows=rows, summary=summary, protocol=_hash(PLAN)))
    print(summary)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("play", "report"))
    parser.add_argument("--core", type=int, default=3)
    args = parser.parse_args()
    play(args.core) if args.stage == "play" else report()

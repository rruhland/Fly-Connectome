"""Physically compare identical carried pupils with and without updating on an arm fault."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import median
from unittest.mock import patch

from . import tt571_public_online as public
from .tt4_transfer_trial import _hash, _read, _write

online = public.original
ROOT = Path("artifacts/tt574_fault_feedback")
PLAN = ROOT / "protocol.json"


def file(role, index):
    return ROOT / f"success-only-{index:02}.json.gz"


class PaidExperience(online.Experience):
    def update(self, feedback):
        super().update([label for label in feedback if label["legal"]])


def play(core):
    public.seal()
    ROOT.mkdir(exist_ok=True)
    protocol = _read(public.PLAN)
    protocol = dict(protocol, pins={**protocol["pins"], str(Path(__file__)): _hash(Path(__file__))},
        source=_hash(public.PLAN),
        comparison="Retrospective mechanism test on all 24 original assigned streams, fixed before this role ran. "
        "Change only the online update: skip current legal=0 labels. Keep all observed awards, their same "
        "following-score targets, shared initial weights, motor lottery, court, and natural chronology. "
        "Thus this isolates direct zero-outcome updates, not every possible use of failure.")
    if PLAN.exists() and _read(PLAN) != protocol:
        raise ValueError("Course identity changed")
    if not PLAN.exists():
        _write(PLAN, protocol)
    with patch.multiple(online, PLAN=PLAN, file=file, Experience=PaidExperience, settle=public.settle):
        online.play("carried", core)


def report():
    deck = online.C.A.check()["deck"]["online"]
    rows = []
    prior = None
    for index, card in enumerate(deck["assessment"]):
        paths = {"all": public.file("carried", index), "paid_only": file("carried", index),
                 "reset": public.file("reset", index)}
        row = {"id": card["id"], "roles": {}}
        for role, path in paths.items():
            z = _read(path)
            if not z["complete"]:
                raise ValueError("Incomplete physical streak")
            online.C.A.S.match.verify_stream(z, deck, index)
            labels = []
            for point in z["points"]:
                recorded, _ = public.settle(point)
                if recorded != point["score_feedback"]:
                    raise ValueError("Public label mismatch")
                labels.extend(recorded)
            if role == "paid_only":
                if prior is not None and z["start"] != prior:
                    raise ValueError("Broken chronological carriage")
                model = _read(online.C.MODEL)["groups"]["balanced"]
                check = PaidExperience(model, z["start"])
                for point in z["points"]:
                    check.update(point["score_feedback"])
                if check.dump() != z["current"]:
                    raise ValueError("Unexpected or missing update")
                if index == 0 and z["points"][0]["actions"] != _read(paths["all"])["points"][0]["actions"]:
                    raise ValueError("Initial play differed before any update")
                prior = z["current"]
            row["roles"][role] = dict(returns=z["returns"], observations=len(labels),
                faults=sum(not a["legal"] for a in labels), sha256=_hash(path))
        rows.append(row)
    summary = {}
    for role in paths:
        scores = [r["roles"][role]["returns"] for r in rows]
        summary[role] = dict(total=sum(scores), median=median(scores), zeros=scores.count(0), best=max(scores))
    delta = [r["roles"]["all"]["returns"]-r["roles"]["paid_only"]["returns"] for r in rows]
    pairs = dict(longer=sum(v>0 for v in delta), shorter=sum(v<0 for v in delta), equal=delta.count(0))
    _write(ROOT/"results.json", dict(protocol=_hash(PLAN), rows=rows, summary=summary, all_vs_paid_only=pairs))
    print(summary, pairs)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("play", "report"))
    parser.add_argument("--core", type=int, default=4)
    args = parser.parse_args()
    play(args.core) if args.stage == "play" else report()

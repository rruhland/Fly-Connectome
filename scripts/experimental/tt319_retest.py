"""Retest all twelve actual practice openings from each attained bank."""
from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

from . import tt316_native_driver as fast, tt319_focused_practice as study
from .tt4_transfer_trial import _hash, _read, _write

ROOT = study.ROOT / "retest"
PLAN = ROOT / "protocol.json"
BANKS = {"all_credit": study.prior.tape("live"), "focused": study.LIVE}
GAME = study.prior.game
CAP = 3  # Far delivery, learner landing, far powered answer.


def seal():
    study.check("live")
    practice = study.prior.checked(study.prior.PLAN)
    inputs = [study.prior.PLAN, study.PLAN, *BANKS.values(), *(GAME.weights(f) for f in BANKS.values())]
    plan = dict(assessment=practice["practice"], shots=practice["shots"], ready=practice["ready"], cap=CAP,
                inputs={str(path):_hash(path) for path in inputs},
                scope="Known training launches, in original order. Freeze both final checkpoints and replay "
                      "through a powered reply or natural end. Test whether the specific paid movements persist.")
    if PLAN.exists():
        if plan != _read(PLAN):
            raise ValueError("Changed retest assignment")
    else:
        ROOT.mkdir(parents=True, exist_ok=True)
        _write(PLAN, plan)
    return plan


def play(role):
    plan = seal()
    def measurements(path):
        if Path(path) != GAME.FEEDS:
            raise ValueError("Changed initial shot source")
        return {int(k): v for k,v in plan["shots"].items()}
    def check_retest(previous, cards, **_):
        if previous != plan["assessment"] or cards != previous:
            raise ValueError("A retention retest must repeat its own full practice assignment exactly")
    with (patch.object(GAME.COURSE, "check_carried_releases", check_retest),
          patch.object(GAME, "checked", lambda:plan), patch.object(GAME, "CAP", CAP),
          patch.object(GAME.MP, "measured_launches", measurements),
          patch.object(GAME.opponent, "portfolio", study.prior.commission.menu), fast.enabled()):
        GAME.evaluate(role=role, plan=PLAN, path=ROOT/(role+".json.gz"), source=BANKS[role],
                      draw_count=len(plan["assessment"]))


def report():
    p = seal()
    ref = study.prior.checked(study.prior.PLAN)
    result = {}
    for role, source in BANKS.items():
        path = ROOT / (role+".json.gz")
        d = _read(path)
        initial = _read(source)["rows"][-1]["memory"]["after"]
        if (d["plan_sha256"] != _hash(PLAN) or d["carry_sha256"] != _hash(source)
            or d["cards"] != p["assessment"] or d["checkpoint_sha256"] != _hash(GAME.weights(path))
            or d["cap"] != CAP or len(d["rows"]) != len(d["cards"])):
            raise ValueError("Missing course assignment or frozen state")
        for c,row in zip(d["cards"],d["rows"],strict=True):
            if row["shot"]!=p["shots"][str(c["id"])] or any(row["memory"][k]!=initial for k in ("before","after")):
                raise ValueError("Frozen retest diverged from recorded start")
        panel = study.prior.aggregate(d,ref,stationary=study.prior.COMMISSION,practice_law=True)
        if panel["counts"]["commissioned_opening_exact"]!=len(d["cards"]):
            raise ValueError("Original low flight not reproduced")
        result[role] = dict(counts=panel["counts"],rows=[dict(id=q["id"],opening=q["offers"][0],
                                    undelivered=q["far_requests_without_a_legal_delivery"]) for q in panel["rows"]])
    _write(ROOT/"results.json",result)


if __name__ == "__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("seal",*BANKS,"report"))
    s=parser.parse_args().stage
    if s=="seal": seal()
    elif s=="report": report()
    else: play(s)

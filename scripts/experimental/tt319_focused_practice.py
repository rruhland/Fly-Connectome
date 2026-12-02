"""Keep only the practiced opening's motor credit during complete low-right games."""
from argparse import ArgumentParser
from ast import literal_eval
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import tt314_low_course as prior
from .tt39_carry_joints import Carried
from .tt4_transfer_trial import _hash, _read, _write

ROOT=Path("artifacts/tt319_focused_practice")
PLAN=ROOT/"protocol.json"
LIVE=ROOT/"live.json.gz"
ROLES=("live","low","ordinary")


def seal():
    if PLAN.exists():
        p=_read(PLAN)
        if any(_hash(Path(f))!=v for f,v in p["inputs"].items()):
            raise ValueError("Scoped comparison changed")
        return p
    base=prior.seal()
    held=prior.seal_held()
    ordinary=prior.checked(prior.ORDINARY_PLAN)
    pins=[prior.PLAN,prior.HELD_PLAN,prior.ORDINARY_PLAN,prior.SOURCE,prior.game.weights(prior.SOURCE),
          prior.tape("live"),prior.tape("frozen")]
    p=dict(practice=base["practice"],assessment=held["assessment"],cap=base["cap"],ready=base["ready"],
           shots=base["shots"]|held["shots"],min_practice_starts=len(base["practice"]),dose=10**8,
           ordinary=ordinary["assessment"],inputs={str(f):_hash(f) for f in pins},
           intervention="Identical twelve verified low-right whole practice points from TT314 entrance. "
                        "Normal FIFO update at the first actual paid arm return of each practice point. "
                        "Later strokes still play the point out, observe original sensors and receive real rewards, "
                        "but cannot write further movements to the archive. Frozen 16 known-assignment low and 8 ordinary "
                        "reassessments use original TT314 comparators. Prompted by observed credit dilution in TT314; "
                        "these held assignments precede this follow-up. This is an explicit practice scaffold.")
    ROOT.mkdir(parents=True,exist_ok=True)
    _write(PLAN,p);return p


def run(role):
    p=seal();live=role=="live";source=prior.SOURCE if live else LIVE
    dest=ROOT/(role+".json.gz")
    actual_plan=PLAN if role!="ordinary" else prior.ORDINARY_PLAN
    cfg=p if role!="ordinary" else prior.checked(actual_plan)
    deck=cfg["practice" if live else "assessment"]
    if not live:
        check("live")
    def measurements(path):
        if Path(path)!=prior.game.FEEDS:
            raise ValueError("Unexpected source")
        return {int(k):v for k,v in cfg["shots"].items()}
    original=Carried.keep
    def focused(bank, archive, leg):
        if leg[0]!="live" or leg[2]<1:
            raise ValueError("Unexpected source of course credit")
        return original(bank,archive,leg) if leg[2]==1 else 0

    with (patch.object(prior.game.MP,"measured_launches",measurements),patch.object(prior.game,"FORKS",()),
          patch.object(prior.game,"checked",lambda:cfg),
          patch.object(prior.game.opponent,"portfolio",prior.commission.menu) if role!="ordinary" else nullcontext(),
          patch.object(Carried,"keep",focused) if live else nullcontext()):
        prior.game.evaluate(role=role,plan=actual_plan,path=dest,source=source,draw_count=len(deck),live=live)
    check(role)


def check(role):
    seal()
    live = role == "live"
    dest = ROOT / (role + ".json.gz")
    source = prior.SOURCE if live else LIVE
    plan = prior.ORDINARY_PLAN if role == "ordinary" else PLAN
    cfg = _read(plan)
    deck = cfg["practice" if live else "assessment"]
    tape = _read(dest)
    current = _read(source)["rows"][-1]["memory"]["after"]
    if (tape["cards"] != deck or tape["carry_sha256"] != _hash(source)
        or tape["plan_sha256"] != _hash(plan) or tape["cap"] != prior.game.CAP
        or tape["checkpoint_sha256"] != _hash(prior.game.weights(dest))):
        raise ValueError("Wrong assignment, source, or evaluation checkpoint")
    for row, card in zip(tape["rows"], deck, strict=True):
        memory = row["memory"]
        if (row["shot"] != cfg["shots"][str(card["id"])] or memory["before"] != current
            or not live and memory["after"] != current):
            raise ValueError("Unexpected motor memory or shot")
        current = memory["after"]

    fields = ("states", "goals", "tags")
    with np.load(prior.game.weights(dest)) as end, np.load(prior.game.weights(source)) as start:
        if not live:
            if any(not np.array_equal(start[k], end[k]) for k in fields):
                raise ValueError("Frozen examination modified the archive")
            return tape
        credits = [r["planner"].get("credited_fragments", 0) for r in tape["rows"]]
        n = sum(credits)
        if not 0 < n < len(start["states"]) or any(
            not np.array_equal(start[k][n:], end[k][:-n]) for k in fields
        ):
            raise ValueError("Learned memory does not match its FIFO predecessor")
        serial = int(start["serial"])
        tags = [literal_eval(t) for t in end["tags"][-n:]]
        if int(end["serial"]) != serial + len(deck) or any(t[0] != "live" or t[2] != 1 for t in tags):
            raise ValueError("Unexpected course clock or reward rank")
        actual_serials = [t[1] for t in tags]
        expected = [serial + i for i, count in enumerate(credits, 1) for _ in range(count)]
        if actual_serials != expected:
            raise ValueError("Stored credits disagree with actual per-game writes")
    return tape


def report():
    comparisons = {
        "live": (prior.tape("frozen"), prior.tape("live"), prior.PLAN, prior.COMMISSION),
        "low": (prior.tape("held-before"), prior.tape("held-after"), prior.HELD_PLAN,
                prior.TT315 / "practice.json.gz"),
        "ordinary": (prior.ordinary.tape("before"), prior.tape("ordinary-after"),
                     prior.ORDINARY_PLAN, None),
    }
    result = {}
    for role, (before, whole, plan_path, stationary) in comparisons.items():
        focused = check(role)
        reference_plan = prior.checked(plan_path)
        tapes = [_read(before), _read(whole), focused]
        groups = {}
        for name, evidence in zip(("entrance", "all_credit", "focused"), tapes, strict=True):
            if evidence["cards"] != focused["cards"]:
                raise ValueError("Unmatched assignment")
            panel = prior.aggregate(evidence, reference_plan, stationary=stationary,
                                    practice_law=role != "ordinary")
            if stationary and panel["counts"]["commissioned_opening_exact"] != len(evidence["cards"]):
                raise ValueError("Commissioned opening changed during active play")
            games = []
            for point in panel["rows"]:
                opening = next((q for q in point["offers"] if q["opening"]), None)
                games.append(dict(id=point["id"], score=point["score"],
                                  opening_paid=bool(opening and opening["paid"]),
                                  first_contact=opening["contact_ball_center"] if opening else None,
                                  opening_answered=bool(opening and opening["paid_then_powered_legal_reply"]),
                                  first_incoming=opening["actual_incoming_sha256"] if opening else None,
                                  failed_deliveries=point["far_requests_without_a_legal_delivery"],
                                  terminal=point["terminal"]))
            counts = panel["counts"]
            groups[name] = dict(scores=[q["score"][0] for q in games], median=panel["median_own"],
                                total=counts["own"], far=counts["far"], first=counts["opening_own_return"],
                                updates=counts["new_earned_fragments"], counts=counts, games=games)
        matches = []
        for a, b, c in zip(*(v["rows"] for v in tapes), strict=True):
            matches.append(dict(id=a["shot"]["id"], entrance_focused=prior.game.same_offers(a, c),
                                all_focused=prior.game.same_offers(b, c)))
        result[role] = dict(groups=groups, matched=matches)
    _write(ROOT / "results.json", result)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("seal",*ROLES,"report"))
    s=parser.parse_args().stage
    if s=="seal":seal()
    elif s=="report":report()
    else:run(s)

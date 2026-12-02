"""Test earned memories on every held entrance path's actual rally-ending miss."""
from pathlib import Path
from unittest.mock import patch

from . import tt362_practice_attribution as pairs
from .tt4_transfer_trial import _hash, _read, _write


ROOT = Path("artifacts/tt368_fresh_terminal_receives")
PLAN = ROOT / "protocol.json"
BANKS = {"ordinary": pairs.control.tape("ordinary-train"), "high": pairs.prior.h.tape("live")}
SOURCE = pairs.control.tape("fresh-entry")


def roster():
    doc = _read(SOURCE)
    if len(doc["rows"]) != 8 or doc["carry_sha256"] != _hash(pairs.prior.h.SOURCE):
        raise ValueError("Expected the full held entrance cohort")
    cases = []
    other_endings = []
    for card, row in zip(doc["cards"], doc["rows"], strict=True):
        offers = row["placements"]["delivered"]
        if not offers or offers[-1]["near_landed"]:
            other_endings.append(dict(id=card["id"], score=row["score"]["learner"],
                                      end=row["events"][-1], last_request=row["placements"]["requested"][-1:]))
            continue
        target = offers[-1]
        leg = target["leg"]
        if leg == 0 or leg != row["score"]["learner"] or not offers[-2]["near_landed"]:
            raise ValueError("Need an identical already-earned previous award on this cohort")
        cases.append(dict(release=card["id"], leg=leg, source=str(SOURCE), ancestor=str(pairs.prior.h.SOURCE),
                          shot=row["shot"], card=card, class_="all held terminal missed balls", cap=2*leg+3,
                          expect=pairs.replay.teacher.arrival(row["events"],target)))
    inputs = [Path(__file__), Path(pairs.replay.__file__), SOURCE, pairs.control.PLAN, pairs.prior.h.SOURCE, *BANKS.values()]
    return dict(cases=cases, other_endings=other_endings,
                inputs={str(p):_hash(p) for p in inputs}, weights={str(f):_hash(pairs.replay.t.weights(f)) for f in BANKS.values()},
                design="All eight held TT360 entrance full games. Include every terminal missed delivery regardless of side, height or training result. Expose each practice bank at exactly the previous real earned legal return. Check unchanged physical receipt, new legal return and powered answer separately. Opponent faults with no final missed offer remain explicit. Existing whole-game scores influenced this follow-up question. No tuning or learning here.")


def run():
    ROOT.mkdir(parents=True, exist_ok=True)
    plan = roster()
    if PLAN.exists() and _read(PLAN) != plan:
        raise ValueError("Changed source, mechanism or cohort")
    _write(PLAN, plan)
    scores = []
    with (patch.object(pairs.replay, "PLAN", PLAN), patch.object(pairs.replay, "ROOT", ROOT),
          patch.object(pairs.replay, "BANK", BANKS)):
        for case in plan["cases"]:
            for bank in BANKS:
                outcome = pairs.replay.branch(case, bank)
                if not outcome["exact_prev_award"] or not outcome["exact_target"]:
                    raise ValueError("Physical receipt or prior score changed")
                scores.append(outcome)
                _write(ROOT/"results.json", dict(plan=_hash(PLAN), rows=scores,
                       complete=len(scores) == len(plan["cases"])*len(BANKS)))
                print(case["release"],bank,outcome["changed_command_ticks"],outcome["paid"],outcome["powered_answer"],flush=True)


if __name__ == "__main__":
    run()

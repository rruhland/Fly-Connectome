"""Rebuild TT242's chronology from immutable public decision and referee receipts."""
from collections import Counter, defaultdict

import numpy as np

from . import tt242_incremental_reserve as run
from .tt4_transfer_trial import _hash, _write
from .tt42_feedback_verification import verify_row


OUTPUT = run.ROOT / "credit-audit.json"


def game_labels(card, row, bank, live, totals, target):
    verify_row(card, row)
    offers = row["placements"]["delivered"]
    end = run.terminal_event(row["events"])
    valid_ticks = {d["step"]: d for d in row["events"] if d["kind"] == "legal_return" and d["side"] == 1}
    timeline = []
    for d in row["decisions"]:
        if d["eligible"]:
            timeline.append((d["tick"], 1, d))
        if d["closed_at"] < d["tick"]:
            raise ValueError("A decision settled before its visible trigger")
        if d["offer_tick"] is not None:
            offer = offers[d["expected_leg"]]
            legal = offer["near_bounce"]
            if not d["tick"] < legal["step"] <= d["closed_at"] or legal["step"] != d["offer_tick"]:
                raise ValueError("Referee offer did not causally follow matching public choice")
            if d["paid"] is True:
                post = valid_ticks.get(d["closed_at"])
                if not post or not offer["near_landed"] or post["time"] <= offer["near_contact"]["time"]:
                    raise ValueError("Settled paid decision lacks an actual near-racket legal landing")
            elif d["paid"] is False and (end["kind"], end["step"]) != ("point", d["closed_at"]):
                raise ValueError("A miss label is not the natural unresolved endpoint")
        elif d["paid"] is not None:
            raise ValueError("Unrealized incoming ball cannot teach")
        if d["eligible"] and d["paid"] is not None:
            timeline.append((d["closed_at"], 0, d))
        if d["issued"]:
            prefix = "opening" if not d["expected_leg"] else "later"
            if not 0 < d["issued"] <= run.MAX_AGE:
                raise ValueError("Issued motor ticks exceeded the budget")
            if d["offer_tick"] is not None:
                offer = offers[d["expected_leg"]]
                early = offer["far_contact"]["step"] > d["tick"]
                totals[f"{prefix}/start_before_far"] += bool(early)
                totals[f"{prefix}/reserve_on_legal"] += 1
                if d["paid"] and d["expected_leg"]+1 < len(offers):
                    totals[f"{prefix}/reserve_paid_and_answered"] += 1
            if "handoff" in d:
                err = max(abs(np.asarray(d["handoff"]["q"])[:5]-target))
                totals[f"{prefix}/handoff_error_total"] += float(err)
                totals[f"{prefix}/handoff_error_count"] += 1
    for _, moment, d in sorted(timeline, key=lambda it: it[:2]):
        if moment == 1:
            arm, probability, preferred, support, rate = bank.select(d["context"], live)
            if (arm, probability, preferred, support, rate) != (
                    d["arm"], d["probability"], d["preferred"], d["support"], d["prediction"]):
                raise ValueError("Saved action requires different prior chronology or assignment RNG")
            totals["real_decisions_rebuilt"] += 1
            totals["reserve_preferred"] += preferred
            totals["reserve_issued"] += int(d["issued"] > 0)
        elif live:
            bank.learn(d, d["paid"])
            totals["actual_incremental_labels_rebuilt"] += 1


def departures(pair):
    """Report why total score differences do not identify matched-receive ability."""
    base, policy = (pair["arms"][k] for k in ("ordinary", "learned"))
    sides = [base, policy]
    phys = [r["placements"]["delivered"] for r in sides]
    score = [r["score"]["learner"] for r in sides]
    ans = dict(id=pair["card"]["id"], score=score, delta=score[1]-score[0],
               shared_prefix=0, earliest_changed_own_legal_shot=None, first_unshared_offer=None)
    for a, b in zip(*phys):
        if run.camera.fp(a) != run.camera.fp(b):
            ans["first_unshared_offer"] = dict(leg=a["leg"], same_requested_aim=a["target"] == b["target"],
                ordinary_deep=a["receive_line"], learned_deep=b["receive_line"],
                near_paid=[a["near_landed"], b["near_landed"]])
            break
        ans["shared_prefix"] += 1
        if not a["near_landed"] or not b["near_landed"] or ans["earliest_changed_own_legal_shot"]:
            continue
        strikes = []
        for row, offer in zip(sides, (a,b), strict=True):
            hit = offer["near_contact"]["time"]
            shot = next(s for s in row["score"]["shots"] if s["side"] == 1 and s["hit"] == hit)
            strikes.append({k:shot[k] for k in ("outgoing_mps", "spin_rad_s", "contact_xyz", "landing_xyz")})
        if strikes[0] != strikes[1]:
            ans["earliest_changed_own_legal_shot"] = dict(leg=a["leg"], ordinary=strikes[0], learned=strikes[1])
    return ans


def audit():
    run_plan = run.checked()
    p = run.read_progress(run.COURSE, "practice")
    h = run.read_progress(run.EXAM, "exam")
    totals = defaultdict(Counter)
    target = np.asarray(run_plan["reserve"])
    bank = run.Bank()
    for c, r in zip(run_plan["practice"], p["rows"]):
        if c != r["card"]:
            raise ValueError("Unregistered practice assignment")
        name = "practice-first" if c["index"] < run.N//2 else "practice-second"
        game_labels(c, r["row"], bank, True, totals[name], target)
    if p["rows"] and bank.snapshot() != p["selector"]:
        raise ValueError("Final reserve checkpoint does not match rebuilt causal history")
    for c, r in zip(run_plan["assessment"], h["rows"]):
        if c != r["card"]:
            raise ValueError("Unregistered held assignment")
        game_labels(c, r["arms"]["learned"], bank, False, totals["held"], target)
    if p["rows"] and bank.snapshot() != p["selector"]:
        raise ValueError("Held outcomes changed the learned checkpoint")
    result = dict(protocol=_hash(run.PLAN), practice=len(p["rows"]), held=len(h["rows"]),
                  receipts={str(x): _hash(x) for x in (run.COURSE, run.EXAM) if x.exists()},
                  reconstructed=dict(totals), held_score_departures=[departures(q) for q in h["rows"]])
    _write(OUTPUT, result)
    print("TT242 rebuilt chronological causal trace", result, flush=True)


if __name__ == "__main__":
    audit()

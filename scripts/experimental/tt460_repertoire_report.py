"""Audit full TT460 points and physical motor-memory retention."""
from collections import Counter
from statistics import median

import numpy as np

from . import tt460_opening_repertoire as experiment
from .tt4_transfer_trial import _read, _write
from .tt_rally_credit import rally_outcomes

R=experiment.ROOT


def physical_by_arrival(r):
    return {experiment.P.arrival(r["events"],v):z for z,v in
            zip(rally_outcomes(r["events"]),r["placements"]["delivered"],strict=True)}


def totals(rows):
    grades=[r["grade"] for r in rows]
    return dict(games=len(rows),credits=sum(g["own"] for g in grades),median=median(g["own"] for g in grades),
                zeros=sum(g["own"]==0 for g in grades),at_least_five=sum(g["own"]>=5 for g in grades),
                best=max(g["own"] for g in grades),opening_faults=sum(g["opening"]==0 for g in grades),
                absent_feeds=sum(g["opening"] is None for g in grades),played_openings=sum(g["opening"] is not None for g in grades),
                winning_returns=sum(g["won_on_return"] for g in grades),powered=sum(g["powered"] for g in grades),
                issued_games=sum(bool(r["changes"]) for r in rows))


def report():
    p=experiment.seal();practice=_read(experiment.PRACTICE);model=_read(experiment.MODEL)
    base={r["id"]:r for r in _read(R/"held-base.json.gz")["rows"]}
    roles={a:{r["id"]:r for r in _read(R/f"held-{a}.json.gz")["rows"]} for a in experiment.ROLES}
    keep={a:{r["id"]:r for r in _read(R/f"lifetime-{a}.json.gz")["rows"]} for a in experiment.ROLES}
    assert list(base)==[r["id"] for r in p["held"]["assessment"]]
    assert all(list(x)==list(base) for x in roles.values())
    assert len(practice["paid"])==len(p["known_paid"]) and len(practice["misses"])==len(p["chronological"])
    result=dict(course=dict(missed=len(practice["misses"]),known_paid=len(practice["paid"]),
                            no_cue=[r["id"] for r in practice["misses"] if r["key"] is None],
                            originally_untouched=sum(not r["base"]["first"]["touch"] for r in practice["misses"]),
                            physical_branches=sum(r["physical_branches"] for r in practice["misses"]),
                            paid_action_forced=sum("forced" in r for r in practice["paid"]),
                            paid_action_lost_if_overridden=sum(r.get("forced",{}).get("first",{}).get("reward")==0
                                                               for r in practice["paid"])),
                held={"base":totals(list(base.values()))},
                by_band={"base":{a:totals([r for r in base.values() if r["band"]==a]) for a in experiment.BANDS}},
                lifetime={},paired={})
    for a,test in roles.items():
        unseen=[];previously_paid=[];gains=[];losses=[];changed=[];different=[]
        for i,new in test.items():
            old=base[i];aa,bb=physical_by_arrival(old),physical_by_arrival(new)
            matched=experiment.same_feed(old,new)
            if not matched:
                different.append(dict(id=i,old=old["first"],new=new["first"],issued=new["choice"]))
            if aa and bb and matched:
                # Native solver-state tolerance is the same as the paired acquisition audit.
                a0,b0=next(iter(aa)),next(iter(bb))
                if a0!=b0:bb[a0]=bb.pop(b0)
            c1,c2=old["first"],new["first"]
            if matched and c1["reward"]==0 and c2["reward"]==1:
                unseen.append(dict(id=i,band=new["band"],old_touch=c1["touch"],new_powered=c2["powered"],
                                   won_on_return=c2["won_on_return"],chosen=new["choice"],length=new["grade"]["own"]))
            elif c1["reward"]==1 and c2["reward"]!=1:
                previously_paid.append(dict(id=i,band=new["band"],was_winner=c1["won_on_return"],chosen=new["choice"]))
            for k in aa.keys() & bb.keys():
                if aa[k]["legal"]!=bb[k]["legal"]:
                    item=dict(id=i,arrival=k,public_index=aa[k]["public_index"],
                              won_on_return=(bb[k] if bb[k]["legal"] else aa[k])["won_on_return"],
                              powered=(bb[k] if bb[k]["legal"] else aa[k])["powered"])
                    (gains if bb[k]["legal"] else losses).append(item)
            if old["actions"]!=new["actions"]:
                key=np.asarray(new["key"])
                neighbors=[(float(experiment.distance(z["key"],key)), z["id"])
                           for z in model["roles"][a] if z["chosen"]==new["choice"]]
                nearest=min(neighbors) if neighbors else None
                changed.append(dict(id=i,band=new["band"],chosen=new["choice"],old=old["grade"],new=new["grade"],
                                    nearest_paid_distance=float(min(experiment.distance([z["key"] for z in model["paid"]],key))),
                                    nearest_same_correction_distance=nearest[0] if nearest else None,
                                    nearest_same_correction_practice_launch=nearest[1] if nearest else None))
        result["held"][a]=totals(list(test.values()))
        result["paired"][a]=dict(openings_earned=unseen,openings_lost=previously_paid,exact_earned=gains,
                                  exact_lost=losses,changed=changed,unmatched_openings=different)
        result["by_band"][a]={k:totals([r for r in test.values() if r["band"]==k]) for k in experiment.BANDS}
        course=practice["misses"];learn=[(i,r,r[a]) for i,r in enumerate(course) if r[a]["acquired"] is not None]
        retained=[]
        for i,r,x in learn:
            replay=keep[a][r["id"]]; exact=replay["retention"]
            retained.append(dict(id=r["id"],option=x["acquired"],chronological_position=i+1,
                                 exact=exact["exact_actions"] and exact["exact_events"],
                                 legal=replay["first"]["reward"]==1,
                                 later_distinct_missed_openings=len(course)-i-1,
                                 later_chosen_attempts=sum(len(s[a]["trials"]) for s in course[i+1:]),
                                 attempts_to_purchase=len(x["trials"]),initial_touch=r["base"]["first"]["touch"],
                                 powered=keep[a][r["id"]]["first"]["powered"],
                                 won_on_return=keep[a][r["id"]]["first"]["won_on_return"]))
        protected=[r for r in practice["paid"] if r["key"] is not None]
        refs=[keep[a][r["id"]] for r in protected]
        assert len(keep[a])==len(retained)+len(refs)
        result["lifetime"][a]=dict(physical_case_replays=retained,strict_exact_retention=sum(r["exact"] for r in retained),
                                    old_paid_strict_exact=sum(r["retention"]["exact_actions"] and r["retention"]["exact_events"] for r in refs),
                                    old_paid_legal=sum(r["first"]["reward"]==1 for r in refs),old_paid_cases=len(refs),
                                    no_cue_no_change=len(practice["paid"])-len(protected),
                                    attempted_choices=sum(len(r[a]["trials"]) for r in course),
                                    distinct_paid_directions=dict(Counter(r["option"] for r in retained)))
    _write(R/"results.json",result)
    for k in ("course","held","lifetime","paired"):print(k,result[k])


if __name__=="__main__":report()

"""Locate the physical effect of a new arm on the first truly shared playable delivery."""
from collections import Counter
from statistics import median
from pathlib import Path

import numpy as np

from . import tt568_full_streaks as course
from .tt4_transfer_trial import _read, _write, _hash
from .tt568_held_witness import departure


def first_arrival(stream):
    for point in stream["points"]:
        deliveries=point["placements"]["delivered"]
        if not deliveries:
            continue
        target=course.lesson.R.pair_result(point,0)
        if target is None:
            raise ValueError("Unresolved first offer")
        hit=deliveries[0]["near_contact"]
        event=None
        if hit:
            event=next((e for e in point["events"] if e["time"]>hit["time"] and e["kind"] in ("bounce","net","point")),None)
        label="legal" if target["legal"] else ("untouched" if hit is None else (
            "net" if event is not None and event["kind"]=="net" else point["terminal"]["reason"]))
        return dict(id=point["card"]["id"],incoming=target["incoming"],legal=target["legal"],powered=target["powered"],
                    category=label,departure=departure(point["events"],deliveries[0]))
    raise ValueError("Full streak without a playable terminal")


def summary(rows):
    changes=Counter()
    for r in rows:
        a,b=r["tt553"],r["paired"]
        changes[a["category"]+" to "+b["category"]]+=1
    dv=[np.subtract(r["paired"]["departure"]["velocity"], r["tt553"]["departure"]["velocity"]).tolist()
        for r in rows if r["paired"]["departure"] and r["tt553"]["departure"]]
    return dict(n=len(rows),old_paid=sum(r["tt553"]["legal"] for r in rows),
                paired_paid=sum(r["paired"]["legal"] for r in rows),
                saves=sum(r["paired"]["legal"] and not r["tt553"]["legal"] for r in rows),
                losses=sum(r["tt553"]["legal"] and not r["paired"]["legal"] for r in rows),
                categories=dict(changes),measured_paired_departures=len(dv),
                median_change_in_xyz_m_per_s=[median(v[j] for v in dv) for j in range(3)] if dv else None,
                upward_velocity_increased=sum(v[2]>0 for v in dv))


def main():
    p=course.check()
    panels={}
    for stage,size in (("fresh",24),("retention",12)):
        rows=[]
        for i in range(size):
            arms={}
            for role in course.active(stage):
                path=course.path(stage,i,role)
                tape=_read(path)
                if not tape["complete"]:
                    raise ValueError("Await completed assigned streak")
                arms[role]=first_arrival(tape)
                arms[role]["returns"]=tape["returns"]
                arms[role]["answered_total"]=sum(o["legal"] and o["powered"] for p in tape["points"]
                                                 for o in course.rally_outcomes(p["events"]))
                arms[role]["tape_sha256"]=_hash(path)
            if len({(r["id"],r["incoming"]) for r in arms.values()})!=1:
                raise ValueError("Different actual initial delivery")
            deck,idx,_=course.context(p,stage,i)
            rows.append(dict(width=deck["assessment"][idx]["exposure"],**arms))
        panels[stage]=dict(rows=rows,all=summary(rows),
                           by_width={w:summary([r for r in rows if r["width"]==w]) for w in ("compact","lateral")})
    prior_path=Path("artifacts/tt556_relative_replication/two-cohort-survival.json")
    older=_read(prior_path)["rows"]
    present=panels["fresh"]["rows"]
    exposures=[first_arrival(_read(Path(row["path"])))["incoming"] for row in older]
    exposures.extend(r["tt553"]["incoming"] for r in present)
    if len(set(exposures))!=72:
        raise ValueError("Expected distinct physical first arrivals in the three cohorts")
    scores=[(r["width"],r["returns"]) for r in older]+[(r["width"],r["tt553"]["returns"]) for r in present]
    pooled={}
    for width in ("both","compact","lateral"):
        numbers=[n for w,n in scores if width=="both" or w==width]
        pooled[width]=dict(n=len(numbers),median=median(numbers),zeros=numbers.count(0),legal=sum(numbers),
                           reached={str(k):sum(v>=k for v in numbers) for k in (1,2,5,10,20,30,50,100)})
    strata={}
    for r in older:
        strata.setdefault((r["panel"],r["width"]),[]).append([r["answers"],r["returns"]])
    for r in present:
        strata.setdefault(("fixed-lineage exam",r["width"]),[]).append([r["tt553"]["answered_total"],r["tt553"]["returns"]])
    rng=np.random.default_rng(56810632)
    boot=np.zeros((20000,2),dtype=int)
    observed=np.zeros(2,dtype=int)
    for records in strata.values():
        counts=np.array(records)
        observed+=counts.sum(axis=0)
        boot+=counts[rng.integers(len(counts),size=(len(boot),len(counts)))].sum(axis=1)
    reliability=dict(answers=int(observed[0]),legal=int(observed[1]),misses=int(observed[1]-observed[0]),
                     rate=float(observed[0]/observed[1]),whole_streak_cluster95=np.quantile(boot[:,0]/boot[:,1],[.025,.975]).tolist(),
                     resampling="20,000 stratified whole-streak bootstrap resamples within width and cohort")
    _write(course.ROOT/"opening-departures.json",dict(protocol_sha256=_hash(course.PLAN),panels=panels,
           earlier_48_sha256=_hash(prior_path),opponent_on_72_frozen_tt553=reliability,same_frozen_arm_72_distinct_starts=pooled,
           note="Only a physically matched initial playable receipt per starting streak. Later arm actions and "
                "opponent shots generally diverge. Net denotes the first object hit after racket separation on a "
                "terminal fault. These evaluator-only native measurements were never used for fitting."))
    print({k:p["all"] for k,p in panels.items()})


if __name__=="__main__":
    main()

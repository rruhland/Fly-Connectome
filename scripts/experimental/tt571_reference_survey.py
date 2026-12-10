"""Verify the retained TT553 over four prospectively assigned mixed full-streak cohorts."""
from pathlib import Path
from statistics import median

import numpy as np

from .tt4_transfer_trial import _read, _hash, _write
from .tt_rally_credit import rally_outcomes
from .tt568_opening_departures import first_arrival
from . import tt571_consolidation as course

PANELS=(("TT556","tt556_relative_replication","fresh","learned"),
        ("TT565","tt565_committed_course","train","tt553"),
        ("TT568","tt568_full_streaks","fresh","tt553"),
        ("TT571","tt571_actuated_course","frozen-fresh","tt553"))


def summarize(rows):
    scores=[r["score"] for r in rows]
    return dict(streaks=len(rows),median=median(scores),legal=sum(scores),answered=sum(r["answers"] for r in rows),
                immediate_faults=scores.count(0),reached={str(k):sum(v>=k for v in scores) for k in (5,10,20,30,50,100)})


def main():
    rows=[]
    for label,directory,prefix,role in PANELS:
        for index in range(24):
            path=Path("artifacts")/directory/f"{prefix}-{index:02d}-{role}.json.gz"
            tape=_read(path)
            if not tape["complete"] or tape["points"][-1]["reason"]!="arm_fault":
                raise ValueError("Expected naturally finished complete streak")
            outcomes=[r for p in tape["points"] for r in rally_outcomes(p["events"])]
            if sum(o["legal"] for o in outcomes)!=tape["returns"]:
                raise ValueError("Different earned score")
            card=tape["points"][0]["card"]
            rows.append(dict(panel=label,index=index,start=card["id"],width=card["exposure"],
                             incoming=first_arrival(tape)["incoming"],score=tape["returns"],
                             answers=sum(o["legal"] and o["powered"] for o in outcomes),sha256=_hash(path)))
    if len({r["start"] for r in rows})!=96 or len({r["incoming"] for r in rows})!=96:
        raise ValueError("Repeated opening release or first playable incoming ball")
    rng=np.random.default_rng(571096)
    boot=np.zeros((20000,2),int)
    for label,*_ in PANELS:
        for width in ("compact","lateral"):
            vals=np.asarray([(r["answers"],r["score"]) for r in rows if (r["panel"],r["width"])==(label,width)])
            if len(vals)!=12:
                raise ValueError("Unbalanced width stratum")
            boot+=vals[rng.integers(12,size=(len(boot),12))].sum(axis=1)
    total=summarize(rows)
    bands=np.quantile(boot[:,0]/boot[:,1],[.025,.975]).tolist()
    out=dict(all=total,widths={w:summarize([r for r in rows if r["width"]==w]) for w in ("compact","lateral")},
             opponent_measured=total["answered"]/total["legal"],opponent_cluster95=bands,
             uncertainty="Percentile interval, 20,000 bootstraps of whole streaks stratified by width and roster",
             rows=rows)
    _write(course.ROOT/"retained-arm-96-streaks.json",out)
    print(total,bands)


if __name__=="__main__":
    main()

"""Count whole earned streaks and actual opponent replies across the retained arm's ordinary cohorts."""
from pathlib import Path

import numpy as np

from . import tt571_reference_survey as history, tt573_expanded_course as expanded
from .tt568_opening_departures import first_arrival
from .tt4_transfer_trial import _hash, _read, _write
from .tt_rally_credit import rally_outcomes


def measured(rows):
    counts=history.summarize(rows)
    rng=np.random.default_rng(573144)
    boot=np.zeros((20000,2),int)
    for group in sorted({(r["panel"],r["width"]) for r in rows}):
        values=np.array([[r["answers"],r["score"]] for r in rows if (r["panel"],r["width"])==group])
        boot+=values[rng.integers(len(values),size=(len(boot),len(values)))].sum(axis=1)
    counts["opponent_cluster95"]=np.quantile(boot[:,0]/boot[:,1],[.025,.975]).tolist()
    return counts


def main():
    initial=_read(history.course.ROOT/"retained-arm-96-streaks.json")
    rows=list(initial["rows"])
    for panel,folder,pattern in (("TT573-new",expanded.ROOT/"whole","fresh-{:02d}-tt553.json.gz"),
                                ("TT571-online",history.course.ROOT,"online-reference-tt553-{:02d}.json.gz")):
        for i in range(24):
            path=folder/pattern.format(i)
            game=_read(path)
            if not game["complete"] or game["points"][-1]["reason"]!="arm_fault":
                raise ValueError("Missing naturally finished streak")
            q=game["points"][0]
            balls=[s for p in game["points"] for s in rally_outcomes(p["events"])]
            if sum(s["legal"] for s in balls)!=game["returns"]:
                raise ValueError("Legal award mismatch")
            rows.append(dict(panel=panel,index=i,start=q["card"]["id"],width=q["card"]["exposure"],
                incoming=first_arrival(game)["incoming"],score=game["returns"],answers=sum(s["powered"] for s in balls),
                sha256=_hash(path)))
    if len({r["start"] for r in rows})!=144 or len({r["incoming"] for r in rows})!=144:
        raise ValueError("Release or arrival repeated")
    prior=[r for r in rows if r["panel"]!="TT571-online"]
    result=dict(five_prior_assigned=measured(prior), including_post_hoc_comparator=measured(rows),
        note="Entire cohorts. The earlier TT571 online roster was preassigned, but the TT553 comparator "
             "on it was added after the online treatments were observed. The five-cohort subtotal separates it. "
             "Intervals resample entire streaks stratified by launch width and roster, 20,000 draws.", rows=rows)
    _write(expanded.ROOT/"retained-progress.json",result)
    print(result["five_prior_assigned"],result["including_post_hoc_comparator"])


if __name__=="__main__":
    main()

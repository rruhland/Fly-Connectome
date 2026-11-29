"""Trace the two opposing TT126 rally swings without new simulated games."""

from math import dist

from .tt126_reversal_io import DT, ROOT, _hash, _read, _write


def turn(r, leg):
    offered=r["placements"]["delivered"]; x=offered[leg]; events=r["events"]
    first=events.index(x["near_bounce"])
    last=events.index(offered[leg+1]["far_contact"]) if leg+1<len(offered) else len(events)
    phase=events[first:last]
    at=x["near_contact"]
    sep=next((v for v in phase if v["kind"]=="separation" and v.get("collider")=="learner_racket"),None)
    land=next((v for v in phase if v["kind"]=="legal_return" and v["side"]==1),None)
    end=next((v for v in phase if v["kind"]=="point"),None)
    failures=[v for v in phase if v["kind"] in ("net","fixture_contact")]
    rival_phase=events[events.index(x["far_contact"]):first]
    rival=next((v for v in rival_phase if v["kind"]=="separation" and v.get("collider")=="rival_racket"),None)
    assert x["near_landed"]==(land is not None)
    return dict(leg=leg+1, paid=x["near_landed"], far_hit=x["far_contact"], far_departure=rival,
                near_bounce=x["near_bounce"], receive_line=x["receive_line"], learner_contact=at,
                center_to_contact_m=None if at is None else dist(at["location"],at["racket"]),
                outgoing=sep, paid_landing=land, observed_obstructions=failures, terminal=end)


def trace(pair, n, first_miss):
    a,b=(pair["arms"][name] for name in ("standard","early")); t=next(
        t for t,(u,v) in enumerate(zip(a["actions"],b["actions"])) if u!=v)
    source=dict()
    for k,r in pair["arms"].items():
        source[k]=dict(score=r["score"]["learner"], first_command=r["actions"][t],
                       first_nonzero_tick=next(j for j,u in enumerate(r["actions"]) if max(map(abs,u))>1e-9),
                       turns=[turn(r,j) for j in range(n)],
                       requested=[(v["draw"],v["target"]) for v in r["placements"]["requested"][:n]])
    a,b=(source[name] for name in ("standard","early")); n=next(
        i for i,(u,v) in enumerate(zip(a["turns"],b["turns"],strict=True)) if u["paid"]!=v["paid"])+1
    assert n==first_miss and a["requested"]==b["requested"]
    matching=[all(x[k]==y[k] for k in ("far_hit","far_departure","near_bounce","receive_line"))
              for x,y in zip(a["turns"],b["turns"],strict=True)]
    assert matching==[True]+[False]*(len(matching)-1)
    return dict(id=pair["card"]["id"], first_changed_command_tick=t, first_changed_command_s=t*DT,
                first_paid_difference_leg=n, exact_same_received_ball=matching, arms=source)


def run():
    path=ROOT/"games.json.gz"; d=_read(path)
    if not d["complete"]:raise ValueError("Complete sealed game results before outgoing analysis")
    row={q["card"]["id"]:q for q in d["rows"]}
    _write(ROOT/"outgoing-trace.json",dict(source=_hash(path), role="Receipt-only analysis. Center-to-contact is a 3-D offset, not a signed edge margin. Later receipts are genuinely different offered balls.",
        rows=[trace(row[6928],2,2),trace(row[9129],4,4)]))


if __name__=="__main__":run()

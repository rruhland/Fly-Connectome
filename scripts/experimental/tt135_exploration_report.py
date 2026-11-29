"""Summarize first, second and fifth paid returns without mixing in new aims."""

from collections import Counter
from math import dist

from .tt135_paid_exploration import MODES, OUT, PLAN, REDRAW, ROOT, _hash, _read, _write, decision, discovery, distances


def threshold_points(scores):
    reach = [next((j for j,v in enumerate(scores,1) if v>=k),None) for k in (1,2,5)]
    totals = [sum(scores[:i]) for i in range(1,len(scores)+1)]
    learn = [next((j for j,v in enumerate(totals,1) if v>=k),None) for k in (1,2,5)]
    return dict(first_point_reaching_1_2_5=reach,points_until_1_2_5_cumulative=learn)


def first_outcome(r):
    if not (offer:=r["placements"]["delivered"]):
        return None
    first = offer[0]
    if (c:=first["near_contact"]) is None:
        return dict(touch=False,paid=first["near_landed"],terminal=r["events"][-1].get("reason"))
    events = r["events"]
    i = events.index(c)
    j = events.index(offer[1]["far_contact"]) if len(offer)>1 else len(events)
    sep = next((v for v in events[i:j] if v["kind"]=="separation" and v.get("collider")=="learner_racket"),None)
    return dict(touch=True,paid=first["near_landed"],contact_t=c["time"],
                center_to_contact_m=dist(c["location"],c["racket"]),
                observed_outgoing_mps=None if sep is None else sep["velocity"],
                terminal=r["events"][-1].get("reason") if not first["near_landed"] else None)


def take(d, plan):
    cases = []
    all_scores = {k:[] for k in MODES}
    for j,item in enumerate(plan["items"]):
        initial = next((r["native"] for r in d["initial"] if r["index"]==j),None)
        if initial is None:
            continue
        baseline = initial["score"]["learner"]
        arms = {}
        for k in MODES:
            trials = [v["arms"][k] for v in d["trials"] if v["index"]==j]
            s = [r["score"]["learner"] for r in trials]
            marks = [r["decision"] for r in trials]
            all_scores[k]+=s
            arms[k] = dict(scores=s,choices=[v.get("choice") if v else None for v in marks],
                           executed_ticks=[v["issued"] if v else 0 for v in marks],
                           valid_options=[v["support"] if v else None for v in marks],
                           actual_opening=[first_outcome(r) for r in trials],
                           **threshold_points([baseline]+s))
        cases.append(dict(id=item["id"],stratum=item["stratum"],baseline=baseline,arms=arms,
                          first_gate=initial["decision"],first_baseline_outcome=first_outcome(initial),
                          physical_opening_matches=[v["matched"] for v in d["trials"] if v["index"]==j]))
    dsum = dict(receipt=_hash(OUT),complete=d["complete"],library=d.get("libraries"),cases=cases,
                qualifying_rescues={k:sorted(discovery(d,k)) for k in MODES[1:]},
                same_opening_first_counts={k:dict(Counter(f'{int(v["stock"])}_to_{int(v["experiment"])}'
                  for r in d["trials"] for v in (r["matched"][k],) if v["same_incoming"])) for k in MODES[1:]},
                scores={k:dict(total=sum(s),threshold_counts=[sum(x>=y for x in s) for y in (1,2,5)]) for k,s in all_scores.items()},
                redraw_eligible=d.get("redraw_eligible"),stop=d.get("stop"))
    if REDRAW.exists():
        y = _read(REDRAW)
        dsum["redraw"] = dict(receipt=_hash(REDRAW),complete=y["complete"], rows=[
            dict(id=r["id"],score={k:a["score"]["learner"] for k,a in r["arms"].items()},
                 options={k: list(decision(a)) for k,a in r["arms"].items()}, same_incoming=r["same_incoming"])
            for r in y["rows"]])
    return dsum


def retained_summary():
    path = ROOT/"retained.json.gz"
    full = _read(path)
    if not full["complete"]:
        raise ValueError("Complete the sealed retention test before summarizing transfer")
    rows=[]
    lesson=full["rows"][0]["arms"]["reward"]["decision"]
    for v in full["rows"]:
        arms = {}
        for k,a in v["arms"].items():
            c = a["decision"] or {}
            arms[k] = dict(score=a["score"]["learner"], choice=c.get("choice"), issued=c.get("issued",0),
                           physical=first_outcome(a))
        x = v["arms"]["stock"]["placements"]["delivered"]
        line = x[0]["receive_line"] if x else None
        gate = v["arms"]["stock"]["decision"]
        base = v["arms"]["stock"]
        rows.append(dict(id=v["card"]["id"],seed=v["card"]["seed"],
                         exact_teaching_first=v.get("selective_exact_recall"),
                         same_incoming=v["paired_incoming"], receive_line=line, arms=arms,
                         full_command_and_event_match={k:all(a[j]==base[j] for j in ("actions","events"))
                             for k,a in v["arms"].items()},
                         cue_distance_to_lesson=float(distances([lesson["key"]],gate["key"])[0])
                         if lesson and gate else None))
    order=tuple(rows[0]["arms"])
    counts=lambda x:{k:[sum(v["arms"][k]["score"] for v in x),sum(v["arms"][k]["issued"]>0 for v in x)] for k in order}
    out=dict(source=_hash(path),complete=full["complete"],rows=rows,
             repeat_identical_first=counts(rows[:1]),independent_first=counts(rows[1:]),
             summary_layout="[total learner returns, points with selected intervention]",independent_points=len(rows)-1)
    _write(ROOT/"retained-summary.json",out)
    return out


def main():
    d = take(_read(OUT), _read(PLAN))
    _write(ROOT/"summary.json",d)
    print("complete",d["complete"],d["qualifying_rescues"],d["same_opening_first_counts"],d["scores"],d["redraw_eligible"])
    p = ROOT/"retained.json.gz"
    if p.exists() and _read(p)["complete"]:
        out=retained_summary()
        print("retention",out["repeat_identical_first"],out["independent_points"],out["independent_first"])


if __name__ == "__main__":main()

"""Summarize first, second and fifth paid returns without mixing in new aims."""

from collections import Counter

from .tt135_paid_exploration import MODES, OUT, PLAN, REDRAW, ROOT, _hash, _read, _write, decision, discovery


def threshold_points(scores):
    reach = [next((j for j,v in enumerate(scores,1) if v>=k),None) for k in (1,2,5)]
    totals = [sum(scores[:i]) for i in range(1,len(scores)+1)]
    learn = [next((j for j,v in enumerate(totals,1) if v>=k),None) for k in (1,2,5)]
    return dict(first_point_reaching_1_2_5=reach,points_until_1_2_5_cumulative=learn)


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
                           **threshold_points([baseline]+s))
        cases.append(dict(id=item["id"],stratum=item["stratum"],baseline=baseline,arms=arms,
                          first_gate=initial["decision"],physical_opening_matches=[v["matched"] for v in d["trials"] if v["index"]==j]))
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


def main():
    d = take(_read(OUT), _read(PLAN))
    _write(ROOT/"summary.json",d)
    print("complete",d["complete"],d["qualifying_rescues"],d["same_opening_first_counts"],d["scores"],d["redraw_eligible"])


if __name__ == "__main__":main()

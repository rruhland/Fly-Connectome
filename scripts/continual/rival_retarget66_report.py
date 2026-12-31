"""CL2066. Matched motion, retained wins, causal timing and the limits of hindsight."""
from collections import Counter
from pathlib import Path
from time import process_time

import numpy as np

from . import rival_retarget66_late as late
from .rival_retarget66_late import study, first, trial, checked, ROOT
from .rival_clock38_history import save

SUMMARY = ROOT/"rise.json"
ARM = ("archive", "fixed", "carry", "frozen", "cold", "raw", "future_late", "future", "symmetric")


def compare(rows, metrics, early):
    report = first.describe(rows, metrics)
    use = ARM if not early else ARM[:-1]
    report["roles"] = {k:report["roles"].get(k) or first.changes(rows, k, "fixed") for k in use}
    report["controls"] = {k:first.changes(rows, "carry", k)
                          for k in ("frozen","cold","raw","future","future_late")}
    return report


def joined(samples, originals, results, panel, early):
    for s,r,a in zip(samples, originals, results, strict=True):
        assert a["index"] == r["index"] == s["index"]
        body = dict(r, panel=panel, roles=r["roles"].copy(), results=r["results"].copy())
        body["results"].update({"new_"+k:v for k,v in a["results"].items()})
        for k in (*late.ROLES,"symmetric","future_late"):
            role = "early_"+k if early and k in late.ROLES else k
            key = a["roles"][role]
            body["roles"][k] = r["roles"]["fixed"] if key == "fixed" else "new_"+key
            result = first.movement(body, k)
            assert np.max(np.abs(result["tape"])) <= .8
        yield body


def accuracy(data):
    events = [e for e in data if e[0]["forecast"] is not None]
    status = Counter()
    errors = []
    for a, s, row in events:
        reading = a["forecast"]
        k = reading["tick"]
        order = s["observed"]-k
        status["earlier" if order > 0 else "same" if order == 0 else "after"] += 1
        assert reading["learned"] == (order > 0)
        if order > 0:
            errors.append(dict(**reading["values"], fixed=s["fixed"], early=s["estimates"]["carry"],
                               target=s["teacher"]))
    def summary(values):
        if not values:
            return None
        return {k:np.mean(np.abs([np.subtract(r[k], r["target"]) for r in values]), axis=0).tolist()
                for k in (*late.ROLES, "fixed", "early")}
    return dict(n=len(data), observed=len(events), order=status, errors=summary(errors),
                first_five=summary(errors[:5]))


def diagnostics(rows):
    def status(r,key):
        return first.score(r,key)[1]
    misses = [r for r in rows if not status(r,"fixed")]
    def rescued(key):
        return {tuple([r["panel"], *r["index"]]) for r in misses if status(r,key)}
    opportunity, full, late_opportunity, active = map(rescued, ("future","full","future_late","carry"))
    return dict(lost=len(misses), earlier_opportunity=len(opportunity), full=len(full),
                both_earlier=len(full & opportunity), late_opportunity=len(late_opportunity),
                still_available=len(opportunity & late_opportunity),
                also_realized=len(active & late_opportunity),
                late_only=sorted(late_opportunity-opportunity),
                earlier_only=sorted(opportunity-late_opportunity),
                unrecovered=sorted(tuple([r["panel"],*r["index"]]) for r in misses if
                    not any(status(r,k) for k in ("full","future","future_late","carry","symmetric"))))


def analyze():
    from . import rival_center_score as metrics
    files = {Path(__file__), Path(metrics.__file__), Path(metrics.metrics.__file__)}
    incoming = checked(study.EVIDENCE, files)
    data = checked(late.MOTION, files)
    originals = {k:checked(trial.path(k), files)["rows"] for k in study.SOURCE}
    combined = {}
    for key in ("late","early"):
        early = key == "early"
        rows, reports, forecast = [], {}, {}
        inputs = []
        for p in study.SOURCE:
            entries = data["audit"][p]
            samples = incoming["panels"][p]
            batch = list(joined(samples, originals[p], entries, p, early))
            reports[p] = compare(batch, metrics, early)
            details = list(zip(entries, samples, batch, strict=True))
            forecast[p] = accuracy(details)
            inputs.extend(details)
            rows.extend(batch)
        assert len(rows) == 200 and sum(len(a["results"])*3 for a, _, _ in inputs)==data["checks"]
        total = compare(rows, metrics, early)
        prediction = incoming["pass_forecast"]
        causal = accuracy(inputs)
        if not early:
            prediction &= all(causal["errors"]["carry"][k] < .9*causal["errors"]["fixed"][k]
                              for k in (1,2))
        timing = Counter()
        after_contact = []
        for r,s,x in inputs:
            read = r["controls"]["early_carry" if early else "carry"]
            if read["weight"]:
                timing["early" if read["k"]==4 else "late"] += 1
            grade = first.movement(x, "carry")["grades"][0]
            if grade["hit"] and s["observed"] >= grade["approach"][0]*60.:
                after_contact.append([x["panel"], *x["index"]])
        combined[key] = dict(total=total, panels=reports, decision=first.gate(total, reports, prediction),
            diagnostic=diagnostics(rows), forecast=forecast, pooled=causal, timing=timing,
            label_after_contact=after_contact)
        print(key, combined[key]["decision"], timing, causal["order"])
        print({k:(v["total"],v["gained"][1],v["lost"][1]) for k,v in total["roles"].items()})
    save(SUMMARY, dict(**combined, practice=data["practice"], checks=data["checks"],
                       cpu=dict(native=data["cpu"], scoring=process_time()), pins=study.pins(files)))


if __name__=="__main__":
    analyze()

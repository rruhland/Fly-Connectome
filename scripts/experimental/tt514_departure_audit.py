"""Retrospective physical measurements of the direct-arm and mentor departures."""
from collections import defaultdict
from pathlib import Path
import gzip
import json

import numpy as np


def load(path):
    with gzip.open(path) as f:
        return json.load(f)


def observed_flights(game):
    events=game["events"]
    boundaries=[e["time"] for e in events if e["kind"]=="legal_return" and e["side"]==-1]
    terminal=next((e for e in reversed(events) if e["kind"] in ("point","let","timeout")), {})
    for i, start in enumerate(boundaries):
        stop=boundaries[i+1] if i+1<len(boundaries) else float("inf")
        part=[e for e in events if start<=e["time"]<stop]
        paid=any(e["kind"]=="legal_return" and e["side"]==1 for e in part)
        category="legal" if paid else terminal.get("reason","unresolved")
        hit=next((e for e in part if e["kind"]=="contact" and e["side"]==1),None)
        departure=next((e for e in part if e["kind"]=="separation" and e.get("collider")=="learner_racket"),None)
        if departure and (hit is None or departure["time"]<hit["time"]):
            raise ValueError("No corresponding arm contact")
        yield category,hit,departure


def collect(files,teacher):
    values=defaultdict(list)
    count=defaultdict(int)
    for path in files:
        doc=load(path)
        for game in ([doc["record"]] if teacher else doc["points"]):
            for reason,hit,dep in observed_flights(game):
                count[reason]+=1
                if dep:
                    # Diagnostic only. Neither the learner nor its fitting process receives these quantities.
                    rim=float(np.linalg.norm(np.array(hit["location"])-np.array(hit["racket"])))
                    values[reason].append([*dep["velocity"],dep["ball"][2],rim])
    return {k:dict(offers=n,with_measured_departure=len(values[k]),
                   median=np.median(values[k],axis=0).round(4).tolist() if values[k] else None)
            for k,n in count.items()}


if __name__=="__main__":
    root=Path("artifacts")
    original=sorted((root/"tt503_factored_servo").glob("streak-??-phased.json.gz"))
    expanded=sorted((root/"tt507_paid_phase_course/transfer").glob("new-??-original.json.gz"))
    teacher=sorted((root/"tt476_teacher_capacity/teacher").glob("[0-9][0-9][0-9].json.gz"))
    if (len(original),len(expanded),len(teacher))!=(24,16,12):
        raise ValueError("Require all preassigned starts")
    result=dict(fields=["lateral m/s","forward m/s","upward m/s","height m","contact-to-racket-origin distance m"],
                current=collect(original+expanded,False),mentor=collect(teacher,True),
                note="Each receipt is owned by its official opposing legal award. Shot-weighted medians, different "
                     "induced trajectories; native diagnostics only. Mentor includes points ending at its time cap.")
    (root/"tt514_flight_margin/departure-audit.json").write_text(json.dumps(result,indent=2)+"\n")

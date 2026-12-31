"""CL1982. Post hoc withdrawal check, with independent responsive replays."""
from time import process_time

import numpy as np

from . import support_arc_challenge as trial
from . import support_arc_report as report
from .support_arc_retreat import withdrew, Retreat
from .support_arc_challenge import field, audit, pilot, observer, sim


def first(view):
    for k, r in enumerate(view["traces"]):
        if r["flags"]["arc"]:
            names = ("side", "wrist", "initial_side", "initial_wrist")
            if withdrew(*(observer.Arc(**r["info"][name]) for name in names)):
                return k


def replay(i, extra, case):
    params, flags = trial.profile(i, extra)
    view = trial.HeldView(i, case, flags)
    motor = field.session.Session(np.load(field.audit.MOTORS["broad"])["weights"])
    motor.vision = Retreat()
    feed = trial.Delivery(view, motor.vision)
    row, events, dense = field.run(params, motor, feed, details=True)
    audit.measure(row, params, dense)
    seen = [dict(gate=dict(read=obs.time, stamp=f.stamp, verified=req.enabled),
                 ball=f.ball, face=f.face)
            for obs, req, _ in events for f in obs.frames]
    row["landmarks"] = audit.desk_landmarks.sim_landmarks(seen)
    row.update(index=i, extra=extra, case=case)
    return row


def check(view, original):
    k = first(view)
    earlier = view["first"]["arc"]
    equal = (k==earlier==original["start"] and original["active"])
    waited = k is None and not original["confirm"] and not original["active"]
    verify = report.key(view)==(2,.04,"drop")
    result = dict(index=view["index"], case=view["case"], extra=view["extra"],
                  first=k, earlier=earlier, same_start=equal, waited=waited)
    if verify or not (equal or waited):
        trial_row = replay(*report.key(view))
        if verify:
            assert equal
            assert all(v==original[a] for a,v in trial_row.items() if a!="confirm")
        result["replay"] = trial_row
    return result


def run():
    import cv2
    cv2.setNumThreads(1)
    start = process_time()
    rows = []
    for i in range(0,trial.N,3):
        group = f"{i:02d}-{i+3:02d}"
        views = report.read("passive-"+group)["rows"]
        offers = report.read("responsive-"+group)["rows"]
        index = {report.key(r): r["results"]["arc"] for r in offers}
        for r in views:
            if r["case"] in sim.POSITIVE:
                rows.append(check(r,index[report.key(r)]))
        print(group, len(rows), sum("replay" in r for r in rows), round(process_time()-start,2), flush=True)
    pilot.store("retreat", dict(rows=rows, cpu=process_time()-start))


def summary(views, episodes, changes):
    by_key = {report.key(r): r for r in changes["rows"]}
    assert len(by_key)==len(episodes)==len(changes["rows"])
    active = []
    for e in episodes:
        match = by_key[report.key(e)]
        prior = e["results"]["arc"]
        now = match.get("replay", prior)
        # No statement about additional confirmations after starting in a
        # reused run. Only the existence of confirmation enters the summary.
        active.append(dict(index=e["index"], results=dict(e["results"], retreat=now)))
    results = {}
    for label,lo,hi in (("development",0,9), ("last",9,12), ("all",0,12)):
        samples = [r for r in views if lo<=r["index"]<hi]
        responses = [r for r in active if lo<=r["index"]<hi]
        stats = {}
        for name, cases in (("positive",sim.POSITIVE), ("visible",set(trial.NEGATIVE)-set(trial.ALIGNED)),
                            ("hidden",trial.ALIGNED)):
            matches = [r for r in samples if r["case"] in cases]
            starts = [first(r) for r in matches]
            stats[name] = dict(n=len(matches), cues=sum(x is not None for x in starts),
                               delayed=sum(x is not None and x!=r["first"]["arc"]
                                           for x,r in zip(starts,matches)),
                               earlier=sum(r["first"]["arc"] is not None for r in matches))
        results[label] = dict(views=stats, active=report.panel(responses,("arc","retreat")),
                              paired={k: report.contrast(responses,k,"retreat")
                                      for k in ("arc","strict","cross")})
    results["rerenders"] = sum("replay" in v for v in by_key.values())
    return results


if __name__=="__main__":
    run()

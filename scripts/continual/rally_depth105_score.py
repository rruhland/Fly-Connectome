"""CL2105. Paired first-return scoring with separate historical and new draws."""
from pathlib import Path
from time import process_time
import numpy as np

from . import rally_depth105_archive as archive, rally_reuse_score as metrics
from .rally_depth105_archive import teacher, score, audit, study, io, ROOT
from .rally_depth105_play import STREAM, ROLES

REPORT = ROOT/"summary.json"


def grade(data, key):
    return data["results"].get(key,data["results"]["prior"])


def historical(rows):
    result = {}
    for role in ("prior","acquired","online"):
        values = np.array([[g["win"] for g in grade(r,role)["grades"]] for r in rows])
        assert values.shape == (120,17)
        result[role] = dict(n=len(values), nominal=values[:,0].sum(),
                    stable=values.all(1).sum(), total=values.sum())
    changed = [r for r in rows if r["active"]]
    detail = []
    for row in changed:
        item = dict(index=row["index"], amounts=row["active"])
        for k,v in row["results"].items():
            g = v["grades"][0]
            item[k] = dict(win=g["win"], stress=sum(z["win"] for z in v["grades"]),
                     clearance=v["clearance"], t=g["approach"][0], height=g["approach"][3],
                     forward=g["exit"][3], vertical=g["exit"][4], radius_mm=g["exit"][-1]*1000)
        detail.append(item)
    windows = [dict(results={k:{field:value for field,value in a.items() if field not in ("pre","poses")}
                             for k,a in r["results"].items()}) for r in changed]
    return dict(totals=result, cases=detail, motion=score.command.motion(windows,tuple(result)))


def game(row,role):
    return row["records"][row["roles"][role]["record"]]


def final(row,role):
    return game(row,role)["points"][-1]


def contrast(rows, learner, comparison):
    gained, lost, actions, measured, motion = [],[],[],[],[]
    for r in rows:
        a,b = game(r,learner), game(r,comparison)
        i = r["i"]
        change = audit.pair(a,b)
        if change is not None:
            actions.append(i)
            poses = [np.array([o[2] for o in p["obs"]]) for p in (a["points"][-1],b["points"][-1])]
            n = min(map(len,poses))
            difference = np.linalg.norm(poses[0][:n]-poses[1][:n], axis=1)
            if np.max(difference) > 1.e-9:
                measured.append(i)
            motion.append(dict(i=i,first=change,maximum=float(np.max(difference))))
        if a["win"] != b["win"]:
            assert change is not None
            (gained if a["win"] else lost).append(i)
    return dict(gained=gained,lost=lost,changed=actions,measured=measured,
                trim=max(0,len(gained)-1)-len(lost),differences=motion)


def physical(rows,role):
    points, encounters, cost = [],[],[]
    total = dict(legal=0, answered=0, touched=0, fallback=0, activated=0)
    for row in rows:
        p = final(row,role)
        g = game(row,role)
        info = row["roles"][role]
        total["legal"] += int(g["win"])
        total["answered"] += int(g["answered"])
        total["activated"] += int(info.get("onset") is not None)
        total["fallback"] += sum(m.get("selected_index") not in (None,0)
                        for m in p["placements"]["requested"] if m["leg"])
        hit = p["placements"]["delivered"][0]["near_contact"]
        total["touched"] += int(bool(hit))
        if hit:
            exit_event = next((e for e in p["events"] if e["kind"]=="separation"
                               and e.get("collider")=="learner_racket" and e["time"]>=hit["time"]),None)
            encounters.append(dict(i=row["i"],ball=hit["ball"],incoming=hit["incoming"],
                         velocity=exit_event.get("velocity") if exit_event else None))
        points.extend(g["points"])
        if role in row["records"]:
            cost.extend(p["cost_ns"])
    return dict(**total, faults=len(rows)-total["legal"], n=len(rows),
                fault_ids=[r["i"] for r in rows if not game(r,role)["win"]],
                encounters=encounters, motion=metrics.motion([dict(points=points)]),
                p99_ms=float(np.quantile(cost,.99)/1e6) if cost else None,
                lessons=len(rows[-1]["roles"][role]["state"].get("openings",[])))


def shadow(checks):
    d = [c for row in checks for record in row["records"].values() for c in record["checks"]]
    return dict(samples=sum(c["n"] for c in d),points=len(d),
                nearest_mm=min((v[0] for c in d for v in c["nearest"].values()),default=.025)*1000,
                overlaps=sum(bool(c["overlap"]) for c in d))


def matched(rows,roles):
    points = {k:[] for k in roles}
    for r in rows:
        starts, ends = [], []
        for k in roles:
            p = final(r,k)
            start = r["roles"][k]["role_requests"][0]["tick"] - sum(
                  len(pt["obs"]) for pt in game(r,k)["points"][:-1])
            hit = p["placements"]["delivered"][0]["near_contact"]
            starts.append(start)
            ends.append(hit["step"] if hit else min(start+46,len(p["obs"])))
        assert len(set(starts)) == 1
        for k in roles:
            p = final(r,k)
            points[k].append(dict(obs=p["obs"][start:min(ends)],
                                  actions=p["actions"][start:min(ends)-1]))
    return {k:metrics.motion([dict(points=v)]) for k,v in points.items()}


def comparison(rows, roles, checks):
    changes = {k:contrast(rows,k,"prior") for k in roles if k!="prior"}
    if "online" in roles:
        changes["outcome"] = contrast(rows,"online","acquired")
        changes["all_updates"] = contrast(rows,"online","frozen")
    active = [r for r in rows if r["roles"]["acquired"]["onset"] is not None]
    return dict(n=len(rows),roles={k:physical(rows,k) for k in roles}, contrasts=changes,
                clearance=shadow(checks), motion=matched(active,roles) if active else {},
                activated=[r["i"] for r in active])


def distribution(rows):
    def entry(row):
        p = final(row,"prior")
        r = row["roles"]["prior"]["role_requests"][0]
        m = p["placements"]["delivered"][0]
        return dict(i=row["i"], exposure=p["card"]["exposure"], f=r["choice"]["f"],
                    bounce=m["near_bounce"]["ball"], velocity=m["near_bounce"]["velocity"],
                    risk=row["roles"]["acquired"]["risk"])
    values = [entry(r) for r in rows]
    groups = dict(early=lambda v:v["i"]<96,late=lambda v:v["i"]>=96,
              center=lambda v:abs(v["f"][0])<=.15, wide=lambda v:abs(v["f"][0])>.15,
              long=lambda v:v["f"][2]>.48, short=lambda v:v["f"][2]<=.48,
              compact=lambda v:v["exposure"]=="compact", lateral=lambda v:v["exposure"]=="lateral")
    scores = {}
    for key,rule in groups.items():
        selected = [rows[v["i"]] for v in values if rule(v)]
        scores[key] = dict(n=len(selected),**{k:sum(game(r,k)["win"] for r in selected) for k in ROLES})
    return dict(values=values, groups=scores,
        unavailable=sum(len(game(r,"prior")["points"])-1 for r in rows))


def run():
    files = {Path(__file__),Path(metrics.__file__),Path(score.command.__file__)}
    cpu = 0.
    def take(path):
        nonlocal cpu
        data = io.checked(path,files)
        cpu += data["cpu"]
        return data
    risk = take(archive.DETAILS)
    trial = take(teacher.prior.teacher.PRACTICE)
    closure = take(teacher.prior.OUT)
    margin = take(teacher.OUT)
    take(study.MODEL)
    records = take(archive.LOCAL)
    older = take(archive.RESPONSE)
    clear = take(archive.PROOF)
    # The proof process was exec'd in the same shell after response, so
    # its child CPU includes response. Report the two as one subtotal.
    cpu -= older['cpu']
    # Lock plus manifest are consecutive snapshots of one command.
    io.checked(study.INTENT,files)
    take(study.MANIFEST)
    trials, unsupported, elapsed = [],[],0.
    for i in range(0,STREAM.starts,16):
        data = io.checked(study.path(i),files)
        trials.extend(data["rows"])
        unsupported.extend(data["missing"])
        elapsed += data["elapsed"]
    cpu += data["cpu"]
    checked = take(audit.OUT)
    assert [r["i"] for r in trials] == list(range(STREAM.starts))
    current = comparison(trials,ROLES,checked["results"])
    assert not unsupported and not checked["missing"]
    advances = {}
    for k in ("online","acquired"):
        c = current["contrasts"][k]
        advances[k] = bool(c["gained"] and not c["lost"] and not current["clearance"]["overlaps"])
    result = dict(practice=dict(mae=risk["mae"], n=len(risk["rows"]),
          checks=[r["checks"] for r in (trial,closure,margin,records)]),
          historical=historical(records["rows"]),
          response=comparison(older["rows"],("prior","acquired"),clear["results"]),
          pilot=current, distribution=distribution(trials), advance=advances,
          play_cpu=elapsed, prior_cpu=cpu, cpu_seconds=cpu+process_time(), missing=unsupported)
    print(result["historical"]["totals"],current["activated"],advances,round(cpu,2))
    print(result["distribution"]["groups"])
    for k,d in current["roles"].items():
        print(k,d["legal"],d["answered"],d["fault_ids"])
    io.save(REPORT,files,**result)


if __name__=="__main__":
    run()

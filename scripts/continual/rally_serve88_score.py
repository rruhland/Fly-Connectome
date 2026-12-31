"""CL2088. Compare pressure, execution, awards and transfer on every eligible row."""
from pathlib import Path
import numpy as np

from . import rally_serve88_trial as trial, rival_center_score as command
from . import rally_serve88_clearance as shadow
from .rally_serve88_trial import ROOT, source, history, NAMES

INITIAL = ROOT/"initial.json"
CONFIRM = ROOT/"confirm.json.gz"
FINAL = ROOT/"summary.json"
COLUMNS = ("speed_m_s","aim_deg","loft_deg","landing_x_m","landing_y_m","radius_mm")


def resolved(row,role):
    return row["results"][row["roles"][role]]


def flight(g):
    vx,vy,vz = g["exit"][2:5]
    return [np.linalg.norm([vx,vy,vz]),np.degrees(np.arctan2(vx,vy)),
            np.degrees(np.arctan2(vz,np.hypot(vx,vy))),*g["landing"][:2],1000.*g["exit"][8]]


def describe(values):
    if len(values) == 0:
        return None
    return dict(n=len(values),mean=np.mean(values,0),low=np.min(values,0),high=np.max(values,0),
                median=np.median(values,0),p95=np.percentile(values,95,axis=0))


def group(rows,role):
    result = [resolved(r,role) for r in rows]
    grades = [v["grades"] for v in result]
    matrix = np.array([[g["win"] for g in row] for row in grades],dtype=bool)
    assert matrix.shape==(len(rows),17)
    clearance = [v["clearance"] for v in result]
    nominal = [flight(g[0]) for g in grades if g[0]["win"]]
    return dict(n=len(rows),nominal=matrix[:,0].sum(),stress=matrix.sum(),
                robust=matrix.all(1).sum(),hits=sum(g[0]["hit"] for g in grades),
                minimum=min(c["minimum"] for c in clearance),samples=sum(c["samples"] for c in clearance),
                negative=sum(c["negative"] for c in clearance),exit=describe(nominal))


def change(rows,old,new="student"):
    pairs = []
    outcomes = []
    for r in rows:
        a,b = [resolved(r,k)["grades"] for k in (old,new)]
        if a[0]["win"] and b[0]["win"]:
            pairs.append(np.subtract(flight(b[0]),flight(a[0])))
        u,v = [np.asarray([g["win"] for g in grades]) for grades in (a,b)]
        outcomes.append((r["index"],u,v))
    shifts = {}
    for name,select in (("nominal",lambda x:x[0]),("robust",lambda x:x.all())):
        shifts[name] = dict(gain=[i for i,u,v in outcomes if select(v) and not select(u)],
                            loss=[i for i,u,v in outcomes if select(u) and not select(v)])
    shifts["stress"] = dict(gain=sum((v&~u).sum() for _,u,v in outcomes),
                            loss=sum((u&~v).sum() for _,u,v in outcomes))
    return dict(**shifts,delta=describe(pairs),absolute=describe(np.abs(pairs)))


def compare(rows):
    counts = {k:group(rows,k) for k in NAMES}
    moves = {k:change(rows,k) for k in NAMES if k!="student"}
    return dict(n=len(rows),changed=sum(r["onset"] is not None for r in rows),
                count=counts,change=moves)


def analyze(data):
    rows = data["rows"]
    active = [r for r in rows if r["onset"] is not None]
    rest = [r for r in rows if r["onset"] is None]
    assert all(r["roles"]["current"] == r["roles"]["student"] for r in rest)
    assert tuple(data["heights"]) == trial.HEIGHTS
    assert data["checks"]==17*sum(len(r["results"]) for r in rows)
    cases = [dict(results={k:resolved(r,k) for k in NAMES}) for r in active]
    functions = {"all":lambda r:True, "active":lambda r:r["onset"] is not None,
                 "center":lambda r:abs(r["f"][0])<=.15, "wide":lambda r:abs(r["f"][0])>.15,
                 "short":lambda r:r["bounce"][1]>-.685, "deep":lambda r:r["bounce"][1]<=-.685,
                 "outward":lambda r:r["onset"]!=r["inbound"],
                 "inbound":lambda r:r["onset"] is not None and r["onset"]==r["inbound"],
                 "development":lambda r:r["index"][0] in source.DEV}
    for panel in sorted({r["index"][0] for r in rows}):
        functions[panel] = lambda r,panel=panel:r["index"][0]==panel
    groups = {}
    for k,select in functions.items():
        picked = list(filter(select,rows))
        if picked:
            groups[k]=compare(picked)
    pending = []
    for r in rows:
        wins = {k:np.array([g["win"] for g in resolved(r,k)["grades"]]) for k in NAMES}
        if not all(all(v) for v in wins.values()):
            pending.append(dict(index=r["index"],lateral=r["f"][0],height=r["f"][1],
                                depth=r["bounce"][1],reserve=r["reserve"],
                                active=r["onset"] is not None, lead=r["cue"]-r["onset"] if r["onset"] is not None else 0,
                                failed={k:np.array(trial.HEIGHTS)[~v] for k,v in wins.items()}))
    return dict(groups=groups,uncertain=pending,checks=data["checks"],issued=sum(r["matched"] for r in rows),
                motion=command.motion(cases,NAMES) if cases else {},columns=COLUMNS)


def live(files,rows):
    observed = source.checked(shadow.responsive.OUTPUT,files)
    replay = source.checked(shadow.OUTPUT,files)
    checks = [history.read(Path(r["path"]))["record"] for r in observed["rows"]]
    ids = [r["index"] for r in rows if r["onset"] is not None]
    assert ids == [r["index"] for r in checks] == [r["index"] for r in replay["rows"]]
    depths,lateral,velocity,targets = [],[],[],[]
    for row in checks:
        if not row["answered"]:
            continue
        p = row["placements"]["delivered"][1]
        bounce = p["near_bounce"]
        targets.append(p["target"])
        lateral.append(bounce["ball"][0])
        depths.append(bounce["ball"][1])
        velocity.append(np.linalg.norm(bounce["velocity"]))
    return dict(n=len(checks),wins=sum(r["returns"] for r in checks),
                answered=sum(r["answered"] for r in checks),reissued=sum(len(r["obs"]) for r in checks),
                before_hit=sum(r["prefix_checked"] for r in checks),
                optical_updates=sum(r["after"]["n"]-r["prior"]["n"] for r in checks),
                unsupported=observed["unsupported"],reply=describe(list(zip(lateral,depths,velocity,strict=True))),
                target=describe(targets),timing_us=describe([t/1.e3 for r in checks for t in r["cost_ns"]]),
                shadow_samples=sum(r["n"] for r in replay["rows"]),
                minimum=min(x[0] for r in replay["rows"] for x in r["nearest"].values()),
                overlap=[r["index"] for r in replay["rows"] if r["overlap"]])


def initial():
    files = {Path(__file__),Path(command.__file__),Path(command.metrics.__file__)}
    data = source.checked(trial.RESULT,files)
    report = analyze(data)
    results = live(files,data["rows"])
    source.save(INITIAL,files,report=report,live=results)
    print(results)


def confirm(lock):
    files = set()
    source.checked(lock,files)
    source.checked(INITIAL,files)
    data = source.checked(CONFIRM,files)
    report = analyze(data)
    stages = [ROOT/f"{k}-{p}.json" for k in ("prefix","rise") for p in ("later","confirmed")]
    stages.extend([trial.fit.FIT,trial.probe.PROBE,trial.RESULT,shadow.responsive.OUTPUT,shadow.OUTPUT,
                   INITIAL,lock,CONFIRM])
    elapsed = {str(p):source.checked(p,set())["cpu"] for p in stages}
    source.save(FINAL,files,report=report,stages=elapsed,retained=sum(elapsed.values())+history.cpu())


if __name__=="__main__":
    initial()

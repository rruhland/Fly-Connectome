"""CL2094. Keep every scheduled write, miss and altered native witness."""
from collections import Counter
from pathlib import Path
import numpy as np

from . import rally_contact94_trial as trial, rally_reuse_score as smooth
from .rally_contact94_trial import ROOT,save,checked,history

DEVELOP = ROOT/"development.json"


def value(row,role):
    return row["results"][row["roles"][role]]


def grade(row,role):
    return value(row,role)["grades"][0]


def earned(row,role,stable=False):
    return all(g["win"] for g in value(row,role)["grades"][:3 if stable else 1])


def compare(rows,role,base="archive",stable=False):
    saves,losses = [],[]
    net = Counter()
    for row in rows:
        d = int(earned(row,role,stable))-int(earned(row,base,stable))
        net[tuple(row["index"][:2])]+=d
        if d:
            (saves if d>0 else losses).append(row["index"])
    total = sum(net.values())
    return dict(gained=saves,displaced=losses,net=total,trimmed=total-max(0,max(net.values(),default=0)))


def velocity(g):
    vx,vy,vz = g["exit"][2:5]
    return [np.linalg.norm([vx,vy,vz]),vy,np.degrees(np.arctan2(vx,vy)),
            np.degrees(np.arctan2(vz,np.hypot(vx,vy))),*g["landing"][:2],g["exit"][8]*1000.]


def pressure(rows,role):
    def report(values):
        if not len(values):
            return None
        return dict(n=len(values),mean=np.mean(values,0),quantiles=np.percentile(values,[10,50,90],axis=0))
    wins = [r for r in rows if grade(r,role)["win"]]
    paired = [r for r in wins if grade(r,"archive")["win"] and r["roles"][role]!="archive"]
    diffs = [np.subtract(velocity(grade(r,role)),velocity(grade(r,"archive"))) for r in paired]
    return dict(absolute=report([velocity(grade(r,role)) for r in wins]),
                paired=report(diffs),magnitude=report(np.abs(diffs)))


def motion(rows,role):
    points = []
    for r in rows:
        n=min(46,*(len(v["q"]) for v in r["results"].values()))
        for v in r["results"].values():
            g=v["grades"][0]
            if g["hit"] and g["approach"][0] is not None:
                n=min(n,(round(480*g["approach"][0])+7)//8)
        assert n>4
        v=value(r,role)
        points.append(dict(actions=v["tape"][:n-1],obs=[[0,0,q] for q in v["q"][:n]]))
    return smooth.motion([dict(points=points)])


def group(rows,role,detail=False):
    grades = [grade(r,role) for r in rows]
    geometry = [value(r,role)["clearance"] for r in rows]
    records = [r["issued"].get(role) for r in rows]
    out = dict(n=len(rows),used=sum(r["roles"][role]!="archive" for r in rows),
               missing=sum(v is None for v in records) if role!="archive" else 0,
               hits=sum(g["hit"] for g in grades),wins=sum(g["win"] for g in grades),
               stable=sum(earned(r,role,True) for r in rows),
               grades=np.sum([[g["win"] for g in value(r,role)["grades"]] for r in rows],axis=0),
               shift=compare(rows,role),robust=compare(rows,role,stable=True),
               minimum=min(g["minimum"] for g in geometry),samples=sum(g["samples"] for g in geometry),
               overlap=[r["index"] for r,g in zip(rows,geometry) if g["negative"]],
               truncated=sum(g["truncated"] for g in geometry))
    if role+"_fixed" in rows[0]["roles"]:
        out["learning"]=compare(rows,role,role+"_fixed")
    if detail:
        out.update(motion=motion(rows,role),pressure=pressure(rows,role))
    return out


def summarize(data):
    rows = data["rows"]
    assert data["checks"]==sum(3*len(r["results"]) for r in rows)
    groups = {}
    changed = [r for r in rows if len(r["results"])>1]
    for panel in ["all",*data["panels"]]:
        group_rows = [r for r in rows if panel=="all" or r["index"][0]==panel]
        cells = groups[panel] = {}
        for b in ["all","changed","early",*sorted({r["branch"] for r in group_rows})]:
            subset = [r for r in group_rows if b=="all" or r["branch"]==b or
                      (b=="changed" and len(r["results"])>1) or
                      (b=="early" and r["index"][2]==0 and r["index"][3]<=2)]
            if subset:
                cells[b] = {role:group(subset,role,b in ("all","changed")) for role in rows[0]["roles"]}
    updates = Counter((r["index"][0],"wins" if r["won"] else "losses") for r in rows if r["written"])
    summary = dict(groups=groups,checks=data["checks"],updates={str(k):v for k,v in updates.items()},
                   changed=len(changed),issued=sum(r["matched"] for r in rows),
                   columns=["speed","forward","aim_deg","loft_deg","landing_x","landing_y","radius_mm"])
    return summary


def report(src,dest,extra=()):
    files = {Path(__file__),Path(smooth.__file__),*extra}
    data = checked(src,files)
    result = summarize(data)
    save(dest,files,**result)
    for k,v in result["groups"]["all"]["all"].items():
        print(k,v["wins"],v["stable"],v["used"],v["shift"],v["overlap"])


if __name__=="__main__":
    report(trial.DEVELOP,DEVELOP)

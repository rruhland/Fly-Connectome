"""CL2113. Offline metrics for isolated arms on the same historical arrivals."""
import numpy as np

from . import rally_reuse_score as metrics


def role(row,name):
    return row["results"].get(name,row["results"]["held"])


def approach(rows,name):
    points = []
    for row in rows:
        u = role(row,name)
        n = min([int(r["grades"][0]["approach"][0]*60.) for r in row["results"].values()]
                +[len(u["q"]),len(u["tape"])])
        assert n>=4
        points.append(dict(actions=u["tape"][:n-1],obs=[[None,None,q] for q in u["q"][:n]]))
    return metrics.motion([dict(points=points)])


def quantiles(x):
    return np.quantile(x,[.05,.5,.95],axis=0).tolist() if len(x) else None


def describe(grades):
    def radial(g):
        a = g["approach"]
        delta = np.subtract(a[1:4],a[4:7])
        n = np.array(a[7:10])
        return np.linalg.norm(delta-(delta@n)*n)*1000.
    v = np.array([g["exit"][2:5] for g in grades if g["win"]]).reshape(-1,3)
    xy = np.array([g["landing"][:2] for g in grades if g["win"]])
    return dict(n=len(grades),hit=sum(g["hit"] for g in grades),legal=len(v),
                radial_mm=quantiles([radial(g) for g in grades]),xyz=quantiles(v),
                speed=quantiles(np.linalg.norm(v,axis=1)),landing=quantiles(xy))


def assess(rows):
    if not rows:
        return dict(count=0)
    check = np.array([[role(r,name)["checks"] for r in rows] for name in ("held","drive")])[:,:,:,1]
    stable = check.all(2)
    base,drive = ([role(r,k)["grades"][0] for r in rows] for k in ("held","drive"))
    diff = 60.*np.subtract([g["approach"][0] for g in base],[g["approach"][0] for g in drive])
    games = sorted(set(tuple(r["index"][:2]) for r in rows))
    def net(game):
        ix = [tuple(r["index"][:2])==game for r in rows]
        sel = check[:,ix,0].sum(1)
        return int(sel[1]-sel[0])
    def side(i,arm,gs):
        cad = [role(r,arm)["clearance"] for r in rows if r["change"] is not None]
        clearance = dict(samples=sum(u["samples"] for u in cad),
                         negative=sum(u["negative"] for u in cad),
                         minimum=min((u["minimum"] for u in cad),default=None))
        h = check[i]
        return dict(**describe(gs),stable=int(stable[i].sum()),sensitivity=int(h.sum()),
                    approach=approach(rows,arm),clearance=clearance)
    def delta(v):
        return [int((v[1]&~v[0]).sum()),int((v[0]&~v[1]).sum())]
    per_game = [net(k) for k in games]
    return dict(count=len(rows),games=len(games),omit_best=sum(per_game)-max(per_game),
                held=side(0,"held",base),drive=side(1,"drive",drive),
                nominal=delta(check[:,:,0]),stable=delta(stable),individual=delta(check),
                timing=quantiles(diff),early_legal=int(((diff>=5.)&check[1,:,0]).sum()))


def summary(rows):
    affected = [r for r in rows if r["change"] is not None]
    return dict(all=assess(rows),affected=assess(affected),
                upper_faults=assess([r for r in rows if r["fault"]]),
                groups={panel:assess([r for r in rows if r["index"][0]==panel])
                        for panel in sorted(set(r["index"][0] for r in rows))})


def report(stats):
    def show(name,a):
        if a["count"]==0:
            return
        def score(arm):
            g = a[arm]
            return (g["legal"],g["stable"],g["sensitivity"],
                    round(g["approach"]["measured"]["jerk"]),g["clearance"]["negative"])
        print(name,a["count"],score("held"),score("drive"),"current",a["nominal"],
              "stable",a["stable"],"early",a["early_legal"],flush=True)
    for label in ("all","affected","upper_faults"):
        show(label,stats[label])
    for label,a in stats["groups"].items():
        show(label,a)

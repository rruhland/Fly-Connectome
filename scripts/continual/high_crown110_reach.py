"""CL2110. Estimate radial reach and achieved movement after the locked comparison."""
from pathlib import Path
import sys
import numpy as np

from . import high_crown110_probe as probe
from .high_crown110_probe import ROOT, checked, fit, sample, match, old, save


def geometry(body, shift):
    """Optimistic extension of the fitted rotary body, allowing free independent bends."""
    c = body.coef[:,0]
    roll = np.hypot(*c[11:13])
    shoulder = np.hypot(abs(c[3])+roll,c[4])
    distal = np.hypot(*c[5:7])+np.hypot(*c[7:9])+np.hypot(c[9],abs(c[10])+roll)
    return (c[:3]+shift).tolist(), float(shoulder), float(distal)


def radius(points, origin, shoulder, distal):
    d = points-origin
    rho = np.maximum(0., np.linalg.norm(d[:,:2],axis=1)-shoulder)
    gap = np.maximum(0., np.hypot(rho,d[:,2])-distal)
    return np.sqrt(np.maximum(0., gap**2-.026**2))


def measure(path,row,geom):
    held = row["results"]["held"]
    grade = held["grades"][0]
    t, *p = grade["approach"][:4]
    i = np.argmin(np.linalg.norm(path[:,1:4]-p,axis=1))
    curve = radius(path[:,1:4],*geom)
    j = int(np.argmin(curve))
    out = dict(index=row["index"], win=grade["win"], touched=grade["hit"],
               near=radius(np.array([p]),*geom)[0],
               previous=min(curve[:i+1]), best=curve[j], best_y=path[j,2],
               best_shift_ms=1000.*(path[j,0]-path[i,0]), at=path[i,0],
               aligned_mm=float(np.linalg.norm(path[i,1:4]-p)*1000.),
               aligned_ms=1000.*(path[i,0]-t), kind=(row["signal"] or {}).get("kind"))
    if "learned" in row["results"]:
        changed = row["results"]["learned"]
        start,end = row["signal"]["tick"],row["signal"]["end"]
        q = np.subtract(changed["q"][end],held["q"][end])
        u = np.subtract(changed["tape"],held["tape"])[start:end].sum(0)*(5.2/60.)
        a,b = (result["grades"][0]["approach"] for result in (held,changed))
        out.update(q=q.tolist(),integral=u.tolist(),improvement_mm=1000.*((a[3]-a[6])-(b[3]-b[6])))
    return out


def run():
    from scripts.experimental import tt29_partner_fast as fast, tt29_rally_physics as physics
    files = {ROOT/"REACH.md", Path(__file__), Path(fast.__file__), Path(physics.__file__),
             Path(fit.__file__), Path(probe.__file__)}
    known = checked(fit.TRAIN,files)
    logs = [checked(f,files)["rows"] for f in probe.FILES.values()]
    fitted = sample.high.load(files)
    geom = geometry(*fitted[:2])
    with match.native(files) as court:
        flight = fast.NativeBallFlight(court.native)
        bank = old.high.load(files)
        def states():
            for row in known["rows"]:
                yield row,fit.state(row)
            for row,s,_ in sample.cases(court,files,sample.SEALED,bank,fitted):
                yield row,s
        records = []
        seen = set()
        for (source,state),row in zip(states(),logs[0]+logs[1],strict=True):
            assert row["index"] == source["index"]
            if row["flight"] in seen:
                continue
            seen.add(row["flight"])
            a = court.native
            court.body.restore(state,a,court.hand,court.long)
            path = flight.path(a.ball,a.velocity,a.spin,1,horizon=1.)
            records.append(measure(path,row,geom))
    print("alignment",np.percentile([r["aligned_mm"] for r in records],[5,50,95,100]))
    for row in records:
        if not row["win"]:
            print(row["index"], np.round([row["near"],row["previous"],row["best"],
                row["best_y"],row["best_shift_ms"],row["aligned_mm"]],4),flush=True)
    save(ROOT/"reach.json",files,geometry=geom,rows=records)


if __name__=="__main__":
    sys.setrecursionlimit(8200)
    run()

"""Replay the two archived contour streams against hand-guided joint movement."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from scripts.continual.bounce_chord import coupling, fit, match
from scripts.continual.bounce_outline import normal


def load(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]


def ellipse(row,field):
    """Interpret stored fitted ellipses as center, full diameters and angle in degrees."""
    if not row[1] or not row[field]:
        return None
    def distance(p):
        return np.linalg.norm(np.subtract(p[:2],row[1]))
    p = min(row[field],key=distance)
    if not 85.<p[3]<390. or distance(p)>=25.:
        return None
    x,y,a,b,angle = p[:5]
    u = np.deg2rad(angle)
    axes = np.array([[np.cos(u),-np.sin(u)],[np.sin(u),np.cos(u)]])
    shape = (axes*np.square([a/2,b/2]))@axes.T
    return [x,y],shape


def outline(row,field):
    data = ellipse(row,field)
    return normal(*data) if data is not None else None


def windows(rows,encoders,field):
    """Test the actual single-attempt fitter on fixed disjoint time windows."""
    zero = encoders[0][0]
    for name,lo,hi in (("initial",20,51),("later",75,110),("held",52,65)):
        groups = []
        for start in np.arange(lo,hi-1.26,1.27)+zero:
            marks = []
            for row in rows:
                if start<=row[0]<start+1.26:
                    m = ellipse(row,field)
                    if m is not None:
                        marks.append((row[0],None,*m))
            enc = [(t,q) for t,q in encoders if start-.45<=t<=start+1.36]
            groups.append((start+.28,marks,enc))
        for delay in (.04,.34):
            measured = [coupling(m,t,[1.,0.,0.],q,delay) for t,m,q in groups]
            axes = [r["axis"] for r in measured if r is not None]
            # Agreement is internal consistency, not absolute direction accuracy.
            length = float(np.linalg.norm(np.mean(axes,axis=0))) if axes else None
            yield dict(split=name,lag_ms=round(delay*1000),windows=len(groups),
                       fits=len(axes),agreement=round(length,3) if axes else None)


def pairs(rows,encoders,field):
    """Select disjoint ~150ms intervals without inspecting their movement."""
    times,normals = [],[]
    for row in rows:
        n = outline(row,field)
        if n is not None:
            times.append(row[0])
            normals.append(n)
    ts = np.array(times)
    before,after = [],[]
    i = 0
    while i<len(ts):
        j = np.searchsorted(ts,ts[i]+.128)
        if j<len(ts) and ts[j]-ts[i]<=.18:
            before.append(i)
            after.append(j)
            i = j+1
        else:
            i += 1
    a,b = np.array(before,int),np.array(after,int)
    n = np.asarray(normals)
    # Tangent coordinates about the first visible face. The motion target
    # is apparent orientation change, never the true paddle angle.
    side = np.cross(n[0],[1.,0.,0.])
    side /= np.linalg.norm(side)
    y = (n[b]-n[a])@np.stack([np.cross(side,n[0]),side]).T
    valid = np.ones(len(a),bool)
    movement = {}
    for lag in (-100,0,20,40,60,80,100,160):
        ok,q = match(ts,encoders,lag*.001)
        valid &= ok[a]&ok[b]
        movement[lag] = q[b]-q[a]
    return ts[a]-encoders[0][0],ts[b]-encoders[0][0],valid,movement,y


def predict(x,coefficient):
    a,b = coefficient
    return x@np.array([[a,-b],[b,a]])


def evaluate(rows,encoders,field):
    start,end,valid,move,y = pairs(rows,encoders,field)
    size = np.rad2deg(np.linalg.norm(move[40],axis=1))
    moving = (size>=1.)&(size<=15.)&valid
    train = (start>=0)&(end<51)&moving
    test = (start>=75)&(end<110)&moving
    rest = (start>=52)&(end<65)&(size<.25)&valid
    model = fit(move[40][train],y[train])
    for name,keep in (("initial",train),("later",test),("held",rest)):
        truth = y[keep]
        def score(method,result):
            err = np.rad2deg(np.linalg.norm(result-truth,axis=1))
            return dict(split=name,method=method,n=len(err),
                        median_deg=round(float(np.median(err)),3),
                        p90_deg=round(float(np.percentile(err,90)),3),
                        gain=None if model is None else round(model["gain"],3))
        yield score("still",np.zeros_like(truth))
        if model is None:
            continue
        beta = model["axis"]*model["gain"]
        for lag,x in move.items():
            yield score(str(lag),predict(x[keep],beta))
        yield score("rotated",predict(move[40][keep],[-beta[1],beta[0]]))
        yield score("opposite",predict(move[40][keep],-beta))


def audit(folder,method=evaluate):
    encoders = load(folder/"joints.jsonl")
    for eye in (0,1):
        rows = load(folder/f"eye{eye}.jsonl")
        for field in (4,5):
            for result in method(rows,encoders,field):
                yield dict(eye=eye,field=field,**result)


def shifts(panels):
    """Keep the first attempt after a view change separate from later recovery."""
    from .plumb_audit import stats
    if not panels or any(p["study"] not in ("aligned","aligned_grip") or p["count"]!=8
                         for p in panels):
        raise ValueError("Expected aligned eight-drop moving camera panels")
    for phase,lo,hi in (("before",0,5),("first",5,6),("later",6,8)):
        selected = [dict(p,cases={k:dict(c,rows=c["rows"][lo:hi])
                                   for k,c in p["cases"].items()}) for p in panels]
        for s in stats(selected):
            readings = [r[s["role"]]["seeing"] for p in selected
                        for c in p["cases"].values() for r in c["rows"]]
            counts = {key:sum(v[key] for v in readings)
                      for key in ("held","locked","frames","good","wrong","missing")}
            yield dict(phase=phase,**{k:s[k] for k in ("role","n","acquired","triggered",
                       "up","settled","repeat","triple_return","adjusted")},**counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder",type=Path,default=Path("runs/ready"))
    parser.add_argument("--out",type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--windows",action="store_true")
    mode.add_argument("--shifts",nargs="+",type=Path)
    args = parser.parse_args()
    if args.shifts:
        results = list(shifts([json.loads(p.read_text(encoding="utf8")) for p in args.shifts]))
    else:
        results = list(audit(args.folder,windows if args.windows else evaluate))
    if not args.out:
        print(json.dumps(results,allow_nan=False,indent=2))
        return
    with args.out.open("w",newline="",encoding="utf-8") as f:
        writer = csv.DictWriter(f,fieldnames=results[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)


if __name__=="__main__":
    main()

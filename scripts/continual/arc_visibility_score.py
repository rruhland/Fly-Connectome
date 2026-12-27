"""CL1864. Outcome retention on public Desk length and gap stresses."""
import csv
from hashlib import sha256
from pathlib import Path
import subprocess

import numpy as np

from . import arc_visibility as mask, arc_balance_score as earlier, arc_credit_score as reader

ROOT = Path("artifacts/cl1864_arc_visibility")
SOURCE = "aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91:artifacts/real_bouncing/desk65/optical.csv"


def load():
    raw = subprocess.check_output(["git", "show", SOURCE])
    rows = list(csv.DictReader(raw.decode().splitlines()))
    patterns = {i:[mask.Delivery(float(t["read_ms"]),float(t["frame_ms"]),bool(t["ball_radius_ratio"]),
                      bool(int(t["face"]))) for t in rows if float(t["read_ms"])>=0 and int(t["id"])==i]
                for i in range(51,59)}
    return patterns,{SOURCE:sha256(raw).hexdigest()}


def summary(rows):
    truth = np.asarray([r["actual"]["n"] for pair in rows for r in pair.values()])
    outcomes = {}
    for k in mask.METHODS:
        x = [r[k] for pair in rows for r in pair.values()]
        n = np.array([v[0] for v in x])
        a, b = [], []
        for pair in rows:
            for key,r in pair.items():
                if key=="ordinary":
                    continue
                a.append(r["actual"]["n"]-pair["ordinary"]["actual"]["n"])
                b.append(r[k][0]-pair["ordinary"][k][0])
        a,b = np.asarray(a),np.asarray(b)
        gap = truth[:,None]>=np.arange(1,6)
        rank = n[:,None]>=np.arange(1,6)
        outcomes[k] = dict(n=n.sum(), under=np.maximum(0,truth-n).sum(), over=np.maximum(0,n-truth).sum(),
                 error=abs(n-truth).sum(), missing_by=((~rank)&gap).sum(0), extra_by=(rank&~gap).sum(0),
                 censored=sum(s in ("missing","censored") for _,s in x),
                 right=np.sum(a*b>0), wrong=np.sum(a*b<0), tied=np.sum((a!=0)&(b==0)),
                 false=np.sum((a==0)&(b!=0)))
    return outcomes


def main():
    patterns, git = load()
    src = earlier.ROOT/"results.json.gz"
    files = [Path(__file__), Path(mask.__file__), Path(mask.sensor.__file__), Path(reader.__file__),
             Path(earlier.__file__), Path(mask.sensor.arc.__file__), src, ROOT/"PROTOCOL.md"]
    data = reader.read(src)
    assert reader.pins(map(Path,data["pins"]))==data["pins"]
    groups = {i:[] for i in patterns}
    for name,episodes in data["groups"].items():
        for j,ref in enumerate(episodes):
            for rows in groups.values():
                rows.append({})
            for k,item in ref.items():
                p = reader.paths(name,j)[k]
                files.append(p)
                r, = reader.read(p)
                start = next((t["obs"]["now"] for t in r["trace"] if t["started"]),None)
                tape = [(t["obs"]["now"]*1000.,t["encoder"],t["stopped"]) for t in r["trace"]]
                cache = {}
                for i,pattern in patterns.items():
                    result = dict(actual=dict(seed=r["seed"],n=item["actual"]["n"]))
                    for method in mask.METHODS:
                        det = mask.cover(r["detections"],start,pattern,method)
                        key = tuple((d["gate"]["stamp"],d["ball"] is None,d["face"] is None) for d in det)
                        if key not in cache:
                            cache[key] = mask.prediction(det,tape)
                        result[method] = cache[key]
                    assert result["full"]==(item["n"]["balance"],item["reason"]["balance"])
                    groups[i][-1][k] = result
    stats = {i:summary(group) for i,group in groups.items()}
    span = {i:group[-1].read for i,group in patterns.items()}
    reader.write(ROOT/"results.json.gz",files,groups=groups,totals=stats,span=span,git=git)


if __name__=="__main__":
    main()

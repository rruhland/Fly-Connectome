"""Compare realized terminal motion with the earlier, sign-informed experiment."""
from pathlib import Path
import numpy as np

from . import rally_pursuit_native as study
from .rally_pursuit_native import ROOT,history,policy

PILOT = ROOT/"practice.json.gz"
OLD = history.ROOT/"practice.json.gz"


def evaluate():
    src = history.read(PILOT)
    old = history.read(OLD)
    files = {Path(__file__),PILOT,OLD}
    for data in (src,old):
        assert all(history.digest(k)==v for k,v in data["pins"].items())
        files.update(map(Path,data["pins"]))
    model = history.model(files)
    earlier = {(r["meta"]["uid"],r["meta"]["j"]):r for r in old["rows"]}
    limits = np.array(old["limits"])
    rows = []
    for r in src["rows"]:
        m,trials = r["meta"],r["trials"]
        f = np.array(m["f"])
        ideal = earlier[m["uid"],m["j"]]["trials"][("-" if f[0]<0 else "")+"0.55/1.0"]
        out = dict(uid=m["uid"],j=m["j"],informed=ideal["grades"][0]["win"],
                   original=trials["original"]["results"][0]["grades"][0]["hit"])
        for name in ("neutral","raised"):
            entry = trials[name]
            assert not entry["reason"]
            packets = m["packets"]
            for k in range(len(packets)+1):
                a,off,first,side = policy.early(packets[:k],limits[0],name=="raised")
                np.testing.assert_array_equal(a,np.array(entry["prefix"])[len(m["origin"]):len(m["origin"])+k])
            out["sign"] = bool(side*f[0]>0)
            for i,style in enumerate(("direct","join")):
                plan = policy.drive(model,f,np.array(m["ref"]),off,limits,len(packets)-first,style)
                np.testing.assert_array_equal(plan,entry["tapes"][i])
                rec = entry["results"][i]
                key = f"{name}_{style}"
                out[key] = dict(wins=[g["win"] for g in rec["grades"]],hit=rec["grades"][0]["hit"])
        index = round(model.code(f)[10])
        change = np.array(trials["raised"]["results"][1]["q"])[index-1:index+1]-np.array(ideal["q"])[index-1:index+1]
        out.update(read=index,error_mrad=(1000.*change[1]).tolist(),error_rate=(60.*(change[1]-change[0])).tolist())
        rows.append(out)
    return dict(rows=rows,median={k:np.median(np.abs([r[k] for r in rows]),axis=0).tolist()
                                 for k in ("error_mrad","error_rate")},pins=history.pins(files))


if __name__=="__main__":
    study.save(ROOT/"results.json.gz",evaluate())

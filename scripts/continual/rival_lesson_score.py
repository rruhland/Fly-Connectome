"""CL2033. Attribute measured changes and public estimates on both development folds."""
from pathlib import Path
import json

import numpy as np
from . import rival_lesson_trial as trial
from .rival_lesson_trial import ROOT,match,model,ROLES

REPORT=ROOT/"summary.json"


def miss(row,name):
    z=np.array(row["outcomes"][name]["grades"][0]["approach"])
    return model.error(z[1:4],z[4:10],np.sign(row["f"][0]))


def value(rows,k):
    return np.array([[g["win"] for g in r["outcomes"][k]["grades"]] for r in rows])


def contrast(keys,alt,base):
    return dict(n=int(alt.sum()),gained=[keys[i] for i in np.flatnonzero(alt&~base)],
                lost=[keys[i] for i in np.flatnonzero(base&~alt)])


def summary(rows):
    baseline=value(rows,"stock")
    keys=[r["index"] for r in rows]
    y=np.stack([miss(r,"stock") for r in rows])
    ok=np.array([r["observed"]["near"] is not None for r in rows])
    recorded=np.array([r["observed"]["near"] or [0.,0.] for r in rows])
    outward=np.array([r["observed"]["departure"] is not None for r in rows])
    choices={}
    for k in ROLES:
        grade=value(rows,k)
        shift=np.stack([miss(r,k) for r in rows])
        starts=sum(not np.array_equal(r["outcomes"][k]["tape"],r["outcomes"]["stock"]["tape"])
                   for r in rows)
        entry=dict(nominal=contrast(keys,grade[:,0],baseline[:,0]),
                   stable=contrast(keys,grade.all(1),baseline.all(1)),at_height=grade.sum(0).tolist(),
                   changed=starts,distance=float(np.linalg.norm(shift,axis=1).mean()*1000))
        if k in rows[0]["estimates"]:
            errors=np.array([r["estimates"][k] for r in rows])-y
            entry["prediction_mae_mm"]=(abs(errors).mean(0)*1000).tolist()
        choices[k]=entry
    return dict(n=len(rows),choices=choices,available=int(ok.sum()),
        measurement_mae_mm=(abs(recorded[ok]-y[ok]).mean(0)*1000).tolist(),
        outgoing=int(outward.sum()),outgoing_after_error=int((outward&~baseline[:,0]).sum()))


def run():
    files={Path(__file__)}
    sets={}
    cpu=match.env.cpu()
    all_rows=[]
    for panel in ("earlier","next"):
        records=[]
        for tag in ("fit","pilot"):
            file=ROOT/f"{tag}-{panel}.json.gz"
            data=match.env.read(file)
            assert data["pins"]==match.pins(data["pins"])
            files.update({file,*map(Path,data["pins"])})
            cpu+=data["cpu"]
            records.append(data["rows"])
        practice,rows=records
        assert all(a["match"] and a["index"]==b["index"]
                   and a["grades"][0]==b["outcomes"]["stock"]["grades"][0]
                   for a,b in zip(practice,rows,strict=True))
        shots=np.array([[c["win"] for c in a["grades"]] for a in practice])
        sets[panel]=dict(**summary(rows),correctable=int((shots.any(1)&~shots[:,0]).sum()),
                         practice_attempts=int(shots.size))
        all_rows.extend(rows)
    combined=summary(all_rows)
    print({k:[v[x]["n"] for x in ("nominal","stable")] for k,v in combined["choices"].items()})
    with REPORT.open("x") as f:
        json.dump(dict(panels=sets,combined=combined,cpu=cpu+match.env.cpu(),
                       pins=match.pins(files)),f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    run()

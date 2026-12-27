"""CL1924. Audit reissued movement while holding images and stop times fixed."""
from pathlib import Path
from unittest.mock import patch
import numpy as np

from . import joint_surplus_fit as learn, inertial_rate_score as scoring
from .joint_surplus_fit import MODEL,RESULT,MODES,pair,films,sessions,actor,fit,study

ROLES = ("base","rehearsal",*MODES,"fixed")


def replay(law,i,film,e,w,play,sim):
    cut = next((j for j,z in enumerate(e["frames"]) if z["effect"]["n"]>=1),len(e["x"]))
    def policy(x,h,weights):
        return actor.rates(e["control"],h,cut,weights)
    with patch.object(scoring,"ROLES",ROLES),patch.object(scoring.actor,"control",policy):
        return scoring.replay(law,i,film,e,w,play,sim)


def report(rows,k):
    v = scoring.audit.stats(rows,k)
    offers = {}
    for r in rows:
        offers.setdefault(r["i"],[]).append(r[k]["n"])
    assert all(len(v)==2 for v in offers.values())
    v["paired"] = sum(min(ns)>=2 for ns in offers.values())
    v["lost"] = {ref:[sum(r[k]["n"]<j<=r[ref]["n"] for r in rows) for j in range(1,4)]
                 for ref in ROLES[:2]}
    v["triples"] = [sum(min(r[k][key])>=3 for r in rows) for key in ("shifts","upper")]
    m = v["motion"]["measured"]
    print(k,v["n"],v["floor"],v["high"],v["strong"],v["reach"][:4],v["paired"],
          v["lost"]["rehearsal"],v["triples"],m["rapid"],v["motion"]["issued"]["rapid"],
          round(m["speed"],2),round(m["jerk_per_speed"]),round(v["complete"][1],3),flush=True)
    return v


def main():
    files = [Path(m.__file__) for m in (learn,fit,actor,scoring,scoring.audit,scoring.compare,
             scoring.test,scoring.motion_alternative,study)]
    files.extend([Path(__file__),MODEL,fit.MIXED,study.ROOT/"distilled_scores.json.gz"])
    warm = {(r["panel"],r["i"]):r for r in pair.read(files[-1])["rows"]}
    data = pair.read(MODEL)
    w = np.array([data["models"][k]["w"] for k in MODES])
    rows = dict(practice=[],later=[],transfer=[])
    with pair.runtime() as (play,sim):
        for law,i,film,e in fit.examples(files,play,sim):
            r = replay(law,i,film,e,w,play,sim)
            for key,ref in (("base","mixed"),("rehearsal","rehearsal")):
                np.testing.assert_array_equal(r[key]["pitch"],warm[law,i][ref]["pitch"])
            rows["practice" if i%6<4 else "later"].append(r)
        for law,i,film,e in scoring.transfer(files):
            r = replay(law,i,film,e,w,play,sim)
            np.testing.assert_array_equal(r["base"]["pitch"],e["tape"][:,1:4])
            rows["transfer"].append(r)
    reports = {name:{k:report(row,k) for k in ROLES} for name,row in rows.items()}
    sessions.base.write(RESULT,dict(rows=rows,report=reports,pins=films.src.pins(files),cpu=pair.cpu()))


if __name__=="__main__":
    main()

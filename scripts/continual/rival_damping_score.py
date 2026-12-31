"""CL1971. Analyze all changed approaches in matched movement windows."""
from pathlib import Path
from time import process_time
import numpy as np

from . import rival_reach_score as audit, rival_damping_transfer as transfer
from .rival_damping_transfer import pilot
from .rival_damping_native import history,save,ROOT


def score(data):
    rows=data["rows"]
    names=list(rows[0]["moves"])
    base=np.array([audit.legal(r["moves"]["hard"],"actual") for r in rows])
    result={}
    for name in names:
        attempts = [r["moves"][name] for r in rows]
        wins=np.array([audit.legal(r,"actual") for r in attempts])
        games=[]
        for row in rows:
            if any(a["reason"] for a in row["moves"].values()):
                continue
            full = (next(audit.windows(row["moves"][name],a)) for a in row["moves"].values())
            games.append(min(full,key=lambda g:len(g["points"][0]["actions"])))
        result[name]=dict(grades=audit.grade(wins,base),paired=len(games),
                          motion=audit.timing.motion(games),rejected=sum(bool(r["reason"]) for r in attempts))
    return result


def screen(result):
    a,b=result["filter"],result["hard"]
    ok=all(a["grades"][v]["total"]>=b["grades"][v]["total"] for v in ("nominal","stable"))
    return ok and all(a["motion"]["measured"][v]<b["motion"]["measured"][v]
                      for v in ("rapid_rate","jerk","absolute"))


def assess():
    t0=process_time()
    train,test = [history.read(p) for p in (pilot.PRACTICE,transfer.OUT)]
    assert all(history.digest(k)==v for data in (train,test) for k,v in data["pins"].items())
    a,b=score(train),score(test)
    inputs = {Path(__file__),pilot.PRACTICE,transfer.OUT,Path(audit.__file__),
              Path(audit.timing.__file__),Path(audit.timing.prior.__file__)}
    return dict(practice=a,transfer=b,passed=screen(a) and screen(b),
                cpu=train["cpu"]+test["cpu"]+process_time()-t0,pins=history.pins(inputs))


if __name__=="__main__":
    data=assess()
    save(ROOT/"results.json.gz",data)
    for name,v in data["transfer"].items():
        print(name,v["motion"]["issued"],v["grades"])
    print(data["cpu"],data["passed"])

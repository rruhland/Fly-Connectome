"""CL1908. Allow an unchanged score at the other material for a shared choice."""
from pathlib import Path
import numpy as np
from . import motor_rehearsal_score as score, material_partition_cost as cost
from .motor_rehearsal_score import pair, train, films, sessions, MENU

OUT = score.RESULT.with_name("joint.json.gz")


def eligible(row):
    ref = row["base"]
    for k in MENU:
        v = row[k]
        good = all((np.asarray(v[n])>=ref[n]).all() for n in ("shifts","upper"))
        if good and all(cost.permitted(ref,v)):
            yield k


def main():
    x,y = pair.read(train.RESULT),pair.read(score.RESULT)
    pairs = []
    for panel in ("practice","later"):
        rows = {(a["i"],a["panel"]):dict(a,**b) for a,b in
                zip(x["rows"][panel],y["rows"][panel],strict=True)}
        for t in y["common"][panel]:
            i = t["i"]
            a,b = (rows[i,k] for k in ("constant","speed"))
            ca,cb = map(set,map(eligible,(a,b)))
            assert "base" in ca&cb
            common = max(a[k]["n"]+b[k]["n"] for k in ca&cb)
            both = max(a[k]["n"] for k in ca)+max(b[k]["n"] for k in cb)
            assert t["tail"]["shared"]<=common<=both==t["tail"]["separate"]
            pairs.append(dict(i=i,panel=panel,base=t["tail"]["base"],common=common,both=both,
                              constant=sorted(ca),speed=sorted(cb)))
    files = [Path(__file__),Path(cost.__file__),Path(score.__file__),train.RESULT,score.RESULT]
    sessions.base.write(OUT,dict(rows=pairs,pins=films.src.pins(files),cpu=pair.cpu()))


if __name__=="__main__":
    main()

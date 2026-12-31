"""Native diagnosis and offline practice only. True paths never enter the motor."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import long_rally133_cases as prior

ROOT = Path("artifacts/cl2138_shared_reach")
PLAN = ROOT/"PROTOCOL.md"
PILOT = ROOT/"diagnostic.json.gz"
read,write = prior.read,prior.write


def restore(row):
    return {k:np.asarray(v) for k,v in row["cut"].items()}


def gather():
    from scripts.experimental import tt29_partner_fast as flight, tt29_rally_physics as dynamics
    files = {Path(__file__),PLAN,Path(flight.__file__),Path(dynamics.__file__),
             Path(flight.__file__).with_suffix(".cpp")}
    data = read(prior.ROOT/"pilot-pilot.json.gz",files)
    matched = {r["key"]:r for r in data["rows"]}
    rows = []
    with prior.match.native(files) as court:
        a = court.native
        path = flight.NativeBallFlight(a)
        limits = court.limits
        for row,state,tape,obs in prior.cases(prior.FIRST,files,set()):
            first = matched.pop(row["key"])
            for k in ("won","hit","n","branch","index"):
                assert row[k]==first[k]
            if row["won"]:
                continue
            # The diagnostic teacher may observe the incoming flight. The reference
            # player has already been reissued and natively regraded by CL2133.
            court.body.restore(state,a,court.hand,court.long)
            x = path.path(a.ball,a.velocity,a.spin,1,horizon=1.)
            old = first["options"]["old"]["grades"][0]
            near = old["approach"][1:4]
            err = np.min(np.linalg.norm(x[:,1:4]-near,axis=1))
            assert err<.012,(row["index"],err)
            pos = np.flatnonzero(x[:,2]<-1.53)
            if not len(pos) or not pos[0]:
                raise ValueError("missing reference plane")
            k = pos[0]
            f = x[k-1]+(-1.53-x[k-1,2])*(x[k]-x[k-1])/(x[k,2]-x[k-1,2])
            true = np.r_[f[1],f[3],f[0],f[4:7]]
            rows.append(dict(row,cut=state,path=x[::2],old=old,tape=tape,truth=true,err=err,
                             q=[o[2][:5] for o in obs[:5]],ref=[o[3][:5] for o in obs[:5]],
                             track=[o[1] for o in obs]))
            print(row["index"],row["branch"],np.round(true,3),round(err*1.e3,2),flush=True)
    assert not matched
    write(PILOT,files,rows=rows,limits=limits,cpu=process_time())


if __name__=="__main__":
    sys.setrecursionlimit(8000)
    gather()

"""Privileged incoming trajectories for offline motor practice and error diagnosis."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import shared_reach138_observe as history
from .shared_reach138_cases import ROOT,read,write,prior

OUT = ROOT/"flight.json.gz"


def state(row,name):
    return {k:np.asarray(v) for k,v in row[name].items()}


def practice(files):
    observed = read(history.PRACTICE,files)["rows"]
    flights = {s["key"]:s for s in read(OUT,files)["rows"]}
    rows = []
    for row in observed:
        sample = flights.pop(row["key"])
        assert sample["index"]==row["index"]
        rows.append(dict(row,**sample))
    assert not flights
    return rows


def gather():
    from scripts.experimental import tt29_partner_fast as flight, tt29_rally_physics as dynamics
    files = {Path(__file__),Path(flight.__file__),Path(dynamics.__file__),
             Path(flight.__file__).with_suffix(".cpp")}
    expected = {r["key"]:r["index"] for r in read(history.PRACTICE,files)["rows"]}
    rows = []
    with prior.match.native(files) as court:
        a = court.native
        path = flight.NativeBallFlight(a)
        for row,start,cut in history.exchange(history.GROUPS,files,set()):
            if row["key"] not in expected:
                continue
            assert expected.pop(row["key"])==row["index"]
            court.body.restore(cut,a,court.hand,court.long)
            x = path.path(a.ball,a.velocity,a.spin,1,horizon=1.)
            pos = np.flatnonzero(x[:,2]<-1.53)
            if len(pos) and pos[0]:
                k = pos[0]
                f = x[k-1]+(-1.53-x[k-1,2])*(x[k]-x[k-1])/(x[k,2]-x[k-1,2])
                value = np.r_[f[1],f[3],f[0],f[4:7]]
                source = "observed"
            elif len(x) and not len(pos):
                value = history.optical.flight(x[-1,1:7],True)[0]
                value[2] += x[-1,0]
                source = "low_extrapolation"
            else:
                value = row["public"]["f"]
                source = "cue_estimate"
            rows.append(dict(key=row["key"],index=row["index"],truth=value,source=source,
                             start=start,cut=cut))
            if len(rows)%250==0:
                print(len(rows),process_time(),flush=True)
        assert not expected
        limits = court.limits
    write(OUT,files,rows=rows,limits=limits,cpu=process_time())
    print(len(rows),process_time())


if __name__=="__main__":
    sys.setrecursionlimit(8000)
    gather()

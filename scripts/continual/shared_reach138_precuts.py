"""Compact historical development cuts for further controlled preparation practice."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import shared_reach138_development as field
from .shared_reach138_cases import ROOT,read,write,prior

OUT = ROOT/"precuts.json.gz"


def run():
    from scripts.experimental import tt29_partner_fast as ball, tt29_rally_physics as physics
    files = {Path(__file__),Path(field.__file__),Path(ball.__file__),Path(physics.__file__),
             Path(ball.__file__).with_suffix(".cpp")}
    earlier = read(ROOT/"first-pilot.json.gz",files)["rows"]
    newer = read(field.OUT,files)["rows"]
    samples = {r["key"]:r for r in earlier+newer}
    rows = []
    early,_,_ = field.base.load(files)
    with prior.match.native(files) as court:
        a = court.native
        flight = ball.NativeBallFlight(a)
        for r,start,cut in field.observations.exchange(prior.FIRST+prior.DEV,files,set()):
            if r["key"] not in samples:
                continue
            record = samples.pop(r["key"])
            assert record["index"]==r["index"]
            p = r["public"]
            pred = early.predict(p["visible"][:5],p["overhead"][:3])
            np.testing.assert_allclose(pred,record.get("early",record.get("predicted")),atol=1.e-8,rtol=0.)
            court.body.restore(cut,a,court.hand,court.long)
            path = flight.path(a.ball,a.velocity,a.spin,1,horizon=1.)
            i = np.flatnonzero(path[:,2]<-1.53)
            if len(i) and i[0]:
                k = i[0]
                left,right = path[k-1],path[k]
                at = left+(right-left)*(-1.53-left[2])/(right[2]-left[2])
                ideal = np.r_[at[1],at[3],at[0],at[4:7]]
                source = "observed"
            elif len(path) and not len(i):
                ideal = field.observations.optical.flight(path[-1,1:7],True)[0]
                ideal[2] += path[-1,0]
                source = "low_extrapolation"
            else:
                ideal = p["f"]
                source = "cue_estimate"
            p = dict(p,post=p["post"][:r["n"]])
            rows.append(dict(key=r["key"],index=r["index"],branch=r["branch"],n=r["n"],old=r["won"],
                        pre=r["pre"],ref=r["ref"][:1],start=start,cut=cut,public=p,predicted=pred,
                        truth=ideal,source=source,arrival=record["arrival"],front=record["front"]))
        assert not samples
    print(len(rows),sum(r["source"]!="observed" for r in rows),process_time(),flush=True)
    write(OUT,files,rows=rows,cpu=process_time())


if __name__=="__main__":
    sys.setrecursionlimit(8000)
    run()

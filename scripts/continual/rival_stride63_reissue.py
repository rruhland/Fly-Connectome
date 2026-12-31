"""Verify prequential camera eligibility independently using complete chronological archives."""
import json
from pathlib import Path
import gzip
from time import process_time
import numpy as np

from . import rival_stride63_live as app, rival_transit53_read as sample
from .rival_glide59_play import ROOT as earlier
from .rival_transit53_read import match

ROOT=Path("artifacts/cl2063_rival_stride")
PLAN=ROOT/"PROTOCOL.md"


def check(name,files):
    from . import rival_fresh
    prior,_=sample.trained(files)
    tracker=app.Track(prior,True)
    if name=="carry":
        path=earlier/"carry.json.gz"
        expected=json.load(gzip.open(path))["estimates"]
    else:
        path=sample.ROOT/"reading.json"
        expected=json.load(open(path))["groups"][name]
    files.add(path)
    previous={tuple(r["index"]):r for r in expected["rows"]}
    count=0
    for i in range(24):
        folder=rival_fresh.ROOT if name=="carry" else sample.GAMES
        p=folder/f"{name}-{i}.json.gz"
        files.add(p)
        g=json.load(gzip.open(p))["game"]
        requests={r["tick"]:r for r in g["requests"]}
        recover={r.get("recovery") for r in g["requests"]}
        t=0
        pending={}
        for pi,point in enumerate(g["points"]):
            tracker.clear()
            j=0
            for obs in point["obs"]:
                x=obs[1]
                req=requests.get(t)
                f=req["choice"]["f"] if req else None
                if req:
                    ident=(i,pi,j)
                    if ident in previous:
                        pending[t+app.vision.K]=previous.pop(ident)
                    j+=1
                if t in pending:
                    r=pending.pop(t)
                    assert tracker.map.n==prior.n+r["n"]
                    g=tracker.forecast(t,x)
                    if g is None:
                        g=tracker.live.f
                    np.testing.assert_array_equal(g,r["predictions"]["warm"])
                    count+=1
                tracker.observe(t,x,start=f,recover=t in recover)
                t+=1
        assert not pending
    assert not previous and tracker.map.n-prior.n==sum(expected["updates"])
    return dict(wide=count,added=tracker.map.n-prior.n,state=tracker.signature())


def main():
    t=process_time()
    files={Path(__file__),Path(app.__file__),Path(app.glide.__file__)}
    record={p:check(p,files) for p in ("earlier","next","carry")}
    print(record)
    with (ROOT/"public.json").open("x") as f:
        json.dump(dict(full=record,pins=match.pins(files),cpu=process_time()-t),f,indent=2)
        f.write("\n")


if __name__=="__main__":
    main()

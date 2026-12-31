"""CL2027. Offline test of trading excess velocity for passive timing recovery."""
from time import process_time
import numpy as np
from . import cycle_margin_phase as phase
from .cycle_margin_phase import flight, model, save


def candidates(p,n):
    # Six nonzero multipliers. Optimize velocity minus seconds times acceleration.
    grid = np.linspace(1.e-6,1.-1.e-6,17)/30.
    v,a,_ = phase.field(p,n,grid)
    weights = (0.,.001,.002,.004,.008,.016,.032)
    _,rates = model.solve(np.vstack([v-w*a for w in weights]))
    return np.unique(rates,axis=0)


def evaluate(p,n):
    law = "combined"
    options = candidates(p,n)
    witnesses = []
    for i,rates in enumerate(options):
        surface = flight.Surface(p,rates)
        for r in flight.roots(surface,law):
            if r["clearance"]>=.045:
                witnesses.append(dict(r,candidate=i))
    if not witnesses:
        return dict(period=n,count=len(options),roots=0,stable=0)
    selected = min(witnesses,key=lambda x:(x["rho"],-x["clearance"]))
    rates = options[selected["candidate"]]
    surface = flight.Surface(p,rates)
    trials = [flight.run(surface,law,selected["phase"]+ms*.001) for ms in flight.OFFSETS]
    good = sum(x["rho"]<1. for x in witnesses)
    return dict(period=n,count=len(options),roots=len(witnesses),stable=good,selected=selected,
                rates=rates,trials=trials)


def main():
    start = process_time()
    rows = []
    for name in ("desk","faster"):
        for j in range(2):
            p = model.setup(1,j,name)
            for n in (7,8):
                result = evaluate(p,n)
                rows.append(dict(result,variant=name,tool=1,body=model.BODIES[j]))
                print(name,j,n,result["count"],result["roots"],result["stable"],
                      [x["both"] for x in result.get("trials",[])],round(process_time()-start,1),
                      flush=True)
    save("slope.json.gz",dict(rows=rows,cpu=process_time()-start,offsets=flight.OFFSETS))


if __name__=="__main__":
    main()

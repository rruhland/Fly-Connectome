"""CL2094. Acquire phase-dependent measured effects on earlier public histories."""
from pathlib import Path
import sys
import numpy as np

from . import rally_contact94_lag as lag
from .rally_contact94_lag import ROOT,trial,checked,save,history
from .rally_contact94_trial import model,streams

PLAN = ROOT/"PULSE.md"
PULSES = ROOT/"pulses.json.gz"
SIZE = .030


def profiles():
    s = trial.live.smooth
    t = np.arange(22)
    end = s((t-12.)/8.)
    return np.column_stack((s(t/4.)-end,s((t-4.)/6.)-end))


def offsets(z):
    return np.diff(profiles(),axis=0)@np.asarray(z).reshape(2,5)


def run():
    from . import rival_symmetry_match as match
    files = {PLAN,Path(__file__),Path(lag.__file__)}
    checked(lag.OUTPUT,files)
    body = trial.archive.ingredients(files)
    probes = np.vstack((np.eye(10),-np.eye(10)))*SIZE
    out = []
    with match.native(files) as court:
        for meta,p,state,tape,_ in streams("earlier",files,cuts=True):
            view = model.views(body,**p).get("closure")
            z = model.label(body,p["x"],p["q"])
            if view is None or z is None or not 3.<z["contact"]-view["k"]<11.:
                continue
            t = view["k"]
            prior = {"original":match.env.fixed(tape)}
            for i,v in enumerate(probes):
                change = offsets(v)/court.limits[0]
                stop = min(46-t,len(change))
                candidate = tape.copy()
                candidate[t:t+stop] = np.clip(tape[t:t+stop]+change[:stop],-.8,.8)
                prior[str(i)] = match.env.fixed(candidate)
            actions = court.run(state,prior,heights=(0.,))
            n = min(t+13,len(p["q"]),*(len(r["q"]) for r in actions.values()))
            q = np.asarray(actions["original"]["q"][:n])
            np.testing.assert_allclose(q,p["q"][:len(q)],atol=1.e-7,rtol=0.)
            delta = np.array([actions[str(i)]["q"][:n] for i in range(len(probes))])-q
            np.testing.assert_allclose(delta[:,:t+1],0.,atol=1.e-8,rtol=0.)
            out.append(dict(index=meta["index"],t=t,n=n,delta=delta[:,t:]))
            if len(out)%15==0:
                print(len(out),court.checks,round(history.cpu(),2),flush=True)
        save(PULSES,files,rows=out,checks=court.checks,size=SIZE,probes=probes)
        print(len(out),court.checks,round(history.cpu(),2))


if __name__=="__main__":
    sys.setrecursionlimit(8600)
    run()

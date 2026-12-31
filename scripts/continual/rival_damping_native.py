"""CL1971. Compare shaping methods before changing the direct motor."""
from pathlib import Path
import sys
from time import process_time
import numpy as np

from . import rival_reach_transfer as old, rival_reach_expand as expansion, rival_damping as policy
from .rival_reach_transfer import history,engine,wide,native,save

ROOT = Path("artifacts/cl1971_rival_damping")
PLAN = ROOT/"PROTOCOL.md"
PRACTICE = ROOT/"practice.json.gz"


def compare(panel,methods,out,extra=()):
    sys.setrecursionlimit(6500)
    start = process_time()
    refs = native.TRAIN if panel==909 else old.OUT
    data = history.read(refs)
    locked = {(r["uid"],r["j"]):r for r in data["rows"]}
    files = {ROOT/"BOUNDARY.md",PLAN,Path(__file__),refs,wide.BANK,native.TRAIN,Path(policy.__file__),Path(old.__file__),
             Path(wide.__file__),Path(history.__file__),Path(engine.__file__),*extra}
    narrow,broad,home = history.model(files),wide.model(),old.pose()
    rows = []
    with engine.court(files) as (limits,advance,evaluate):
        step,lo,hi = limits
        for meta,source,s,row,p in history.cases(panel,files):
            previous = locked[meta["uid"],meta["j"]]
            sign = old.choice(previous["pred"]) if panel==909 else previous["signs"]["rgb"]
            if not sign:
                continue
            trial = dict(i=meta["i"],j=meta["j"],uid=meta["uid"],nominal=previous["nominal"],moves={})
            rows.append(trial)
            at,origin = native.AT,np.array(meta["origin"])
            initial = np.array(p["obs"][meta["start"]+at][3])
            base = np.array(meta["base"])
            for mode in ("original","hard",*methods):
                if mode=="original":
                    ref = home
                    prefix = np.vstack((origin,np.zeros((len(meta["packets"]),5))))
                else:
                    proposed,ref = policy.prepare(mode,home,initial,limits,origin[at-1],
                                                 len(origin)-at,meta["packets"],sign)
                    prefix = np.vstack((origin[:at],proposed))
                if mode=="hard":
                    r = previous if panel==909 else previous["trials"][str(sign)]
                    np.testing.assert_allclose(prefix,r["prefix"],atol=1.e-11,rtol=0)
                state,reason,trace = advance(source,s,prefix)
                result = dict(reason=reason,history=trace.tolist(),prefix=prefix.tolist())
                trial["moves"][mode] = result
                if reason:
                    continue
                np.testing.assert_allclose(ref,state["ref"][:5],atol=1.e-8,rtol=0.)
                branch,tape,_ = (old.drive(narrow,broad,home,ref,sign,meta["f"],base,limits)
                                 if mode!="original" else ("base",base,None))
                physical, = evaluate(state,[tape],(0.,-1.,1.))
                result.update(kind=branch,ref=ref.tolist(),tape=tape.tolist(),actual=physical)
                if mode=="original":
                    assert [g["win"] for g in physical["grades"]]==previous["nominal"]
            if len(rows)%10==0:
                print(len(rows),round(process_time()-start,2),flush=True)
    save(out,dict(rows=rows,pins=history.pins(files),cpu=process_time()-start))


if __name__=="__main__":
    compare(909,("filter","brake"),PRACTICE)

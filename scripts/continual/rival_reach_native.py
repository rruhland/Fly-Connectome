"""CL1966. Two causal withdrawals over physically isolated historical starts."""
from pathlib import Path
import sys
from time import process_time
import numpy as np

from . import rally_pursuit_native as engine, rival_rgb_score as cameras, rival_reach as motor
from .rally_pursuit_native import policy,history,save

ROOT = Path("artifacts/cl1966_rival_reach")
TRAIN = ROOT/"practice.json.gz"
PLAN = ROOT/"PROTOCOL.md"
AT = cameras.VIEW


def prepare(m,p,start,credit,limits,sign):
    origin = np.asarray(m["origin"])
    assert credit-start>=AT
    initial = np.array(p["obs"][start+AT][3])
    ready = np.array(m["ref"])
    before,ref,first,side = motor.turn(initial,ready,m["packets"],limits,credit-start-AT,sign)
    return np.vstack([origin[:AT],before]),ref,first,side


def preview(panel):
    camera = cameras.read(panel)
    practice = camera if panel==909 else cameras.read(909)
    predicted = cameras.report(practice,camera,AT,"rgb")
    source = history.read(cameras.ROOT/"results.json.gz")
    key = "practice" if panel==909 else "transfer"
    assert predicted==source["rows"][key]["rgb_4"]
    return {(i,j):f for i,j,f in predicted["predictions"]},camera


def run(panel,eligible=None,location=TRAIN,extra=()):
    sys.setrecursionlimit(6500)
    start = process_time()
    modules = (history,engine,policy,motor,cameras,cameras.approach,motor.legacy)
    files = {PLAN,Path(__file__),cameras.ROOT/"results.json.gz",
             cameras.ROOT/"camera-909.json.gz",cameras.ROOT/f"camera-{panel}.json.gz",
             *[Path(m.__file__) for m in modules],*extra}
    model = history.model(files)
    predicted,camera = preview(panel)
    rows = []
    with engine.court(files) as (limits,advance,evaluate):
        pad = 0
        for m,source,s,row,p in history.cases(panel,files):
            i,j = m["i"],m["j"]
            optic = camera["games"][i]["rows"][j-1]
            assert (optic["start"],optic["end"],optic["credit"],optic["label"])==(
                    m["start"],m["cue"],m["credit"],m["f"])
            assert optic["ball"]==[o[1] for o in p["obs"][m["start"]:m["cue"]]]
            guess = predicted[i,j]
            sign = 1 if guess[0]>0 else -1
            record = dict(i=i,j=j,uid=m["uid"],nominal=[bool(h[0]) for h in row["wins"]],
                          touched=[bool(h[0]) for h in row["hits"]],sign=sign,pred=guess)
            rows.append(record)
            if eligible is not None and not eligible(i,j,optic,guess):
                continue
            m["initial"] = p["obs"][m["start"]+AT][3]
            prefix,ref,first,side = prepare(m,p,m["start"],m["credit"],limits,sign)
            anchor = np.array(m["ref"])
            base = np.asarray(m["base"])
            original = np.vstack((m["origin"],np.zeros((len(m["packets"]),5))))
            if pad<6:
                unmodified,reason,trace = advance(source,s,original)
                assert not reason
                np.testing.assert_allclose(trace,[o[2] for o in p["obs"][m["start"]:m["cue"]+1]],
                                           atol=1.e-7,rtol=0.)
                old, = evaluate(unmodified,[base],(0.,-1.,1.))
                assert [g["win"] for g in old["grades"]]==record["nominal"]
                pad+=1
            state,reason,trace = advance(source,s,prefix)
            record.update(reason=reason,first=first,side=side,history=trace.tolist(),prefix=prefix.tolist(),
                          ready=anchor.tolist(),ref=ref.tolist(),initial=m["initial"])
            if reason:
                continue
            np.testing.assert_allclose(state["ref"][:5],ref,atol=1.e-8,rtol=0.)
            a,b,front = motor.stroke(model,anchor,ref,sign,m["f"],base,limits)
            pair = evaluate(state,[a] if np.array_equal(a,b) else [a,b],(0.,-1.,1.))
            record.update(front=bool(front),previous=pair[0],urgent=pair[-1])
            if len(rows)%20==0:
                print(len(rows),round(process_time()-start,2),flush=True)
    assert len(rows)==(159 if panel==909 else 113)
    save(location,dict(rows=rows,pins=history.pins(files),cpu=process_time()-start,limits=limits.tolist()))


if __name__=="__main__":
    run(909)

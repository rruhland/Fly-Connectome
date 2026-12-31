"""CL1966. Early optical prediction, direct motion and opportunity cost."""
from pathlib import Path
from time import process_time
import sys
import numpy as np

from . import rival_reach_native as native, rival_reach_wide as wide
from .rival_reach_native import ROOT,history,save,engine,motor,AT,cameras,policy

TRANSFER = ROOT/"TRANSFER.md"
SHA = "294a05f50892179666cee10d25ac3f3bc2258fdc41559df970693b486fd0c38e"
OUT = ROOT/"transfer.json.gz"


def choice(guess):
    if guess is None or not np.isfinite(guess).all():
        return 0
    if abs(guess[0])>.075 and guess[1]<1.10 and guess[2]<.55:
        return int(np.sign(guess[0]))
    return 0


def pose():
    training = history.read(native.TRAIN)
    poses = np.unique([t["ready"] for t in training["rows"]],axis=0)
    assert poses.shape==(1,5)
    return poses[0]


def forecast(practice):
    x,y = cameras.records(practice,AT,"rgb")[2:]
    return cameras.approach.fit(x,y)


def early(estimate,ball,blade):
    if len(ball)!=AT+1 or len(blade)!=AT+1:
        raise ValueError("wrong prefix")
    x = cameras.approach.basis(ball,blade)
    return cameras.approach.predict(estimate,x) if x is not None else None


def drive(narrow,broad,ready,ref,sign,f,base,limits):
    a,b,small = motor.stroke(narrow,ready,ref,sign,f,base,limits)
    if small:
        return "low",b,b
    if wide.wider(ref,f):
        return "wide",wide.approach(broad.code(f),ref,limits,1.5),b
    return "rejoin",b,b


def actual(original,ref,first,side,prefix,advance,evaluate,arguments):
    source,s,narrow,broad,ready,sign,f,base,limits = arguments
    state,reason,trace = advance(source,s,prefix)
    result = dict(reason=reason,first=first,side=side,history=trace.tolist(),prefix=prefix.tolist(),
                  ref=ref.tolist())
    if reason:
        return result
    np.testing.assert_allclose(state["ref"][:5],ref,atol=1.e-8,rtol=0.)
    kind,tape,control = (("base",base,base) if original else
                         drive(narrow,broad,ready,ref,sign,f,base,limits))
    pair = evaluate(state,[tape] if np.array_equal(tape,control) else [tape,control],(0.,-1.,1.))
    np.testing.assert_allclose(pair[0]["q"][0],trace[-1],atol=1.e-8,rtol=0.)
    result.update(kind=kind,tape=tape.tolist(),actual=pair[0],ablation=pair[-1])
    return result


def run():
    sys.setrecursionlimit(7000)
    start=process_time()
    assert history.digest(TRANSFER)==SHA
    modules = (history,engine,policy,motor,cameras,cameras.approach,motor.legacy,native,wide)
    files = {TRANSFER,Path(__file__),native.TRAIN,wide.BANK,cameras.ROOT/"results.json.gz",
             cameras.ROOT/"camera-909.json.gz",cameras.ROOT/"camera-914.json.gz",
             *[Path(m.__file__) for m in modules]}
    ready = pose()
    narrow,broad = history.model(files),wide.model()
    rgb,camera = native.preview(914)
    practice = cameras.read(909)
    est = forecast(practice)
    control = cameras.report(practice,camera,AT,"ball")
    ball = {(i,j):f for i,j,f in control["predictions"]}
    rows=[]
    with engine.court(files) as (limits,advance,evaluate):
        for m,source,s,row,p in history.cases(914,files):
            i,j = m["i"],m["j"]
            optic = camera["games"][i]["rows"][j-1]
            assert (optic["start"],optic["end"],optic["credit"],optic["label"])==(
                    m["start"],m["cue"],m["credit"],m["f"])
            assert optic["ball"]==[o[1] for o in p["obs"][m["start"]:m["cue"]]]
            np.testing.assert_array_equal(m["ref"],ready)
            pred = early(est,optic["ball"][:AT+1],optic["blade"][:AT+1])
            guess = dict(rgb=rgb.get((i,j)),ball=ball.get((i,j)))
            np.testing.assert_allclose(pred,guess["rgb"],atol=1.e-10,rtol=0.)
            signs = {k:choice(z) for k,z in guess.items()}
            base = np.asarray(m["base"])
            x = p["obs"][m["start"]+AT][3]
            trials={}
            record = dict(i=i,j=j,uid=m["uid"],signs=signs,pred=guess,initial=x,f=m["f"],
                          nominal=[bool(h[0]) for h in row["wins"]],trials=trials)
            rows.append(record)
            for sign in sorted({0,*signs.values()}):
                ref,first,side = ready,None,0
                origin = np.array(m["origin"])
                if not sign:
                    prefix = np.vstack([origin,np.zeros((len(m["packets"]),5))])
                else:
                    before,ref,first,side = motor.turn(np.array(x),ready,m["packets"],limits,
                                                      len(origin)-AT,sign)
                    prefix = np.vstack((origin[:AT],before))
                args = (source,s,narrow,broad,ready,sign,m["f"],base,limits)
                trial = actual(not sign,ref,first,side,prefix,advance,evaluate,args)
                trials[str(sign)] = trial
                if not sign:
                    assert not trial["reason"]
                    np.testing.assert_allclose(trial["history"],
                                 [o[2] for o in p["obs"][m["start"]:m["cue"]+1]],atol=1.e-7,rtol=0.)
                    assert [k["win"] for k in trial["actual"]["grades"]]==record["nominal"]
            if len(rows)%20==0:
                print(len(rows),round(process_time()-start,2),flush=True)
    assert len(rows)==113
    save(OUT,dict(rows=rows,pins=history.pins(files),cpu=process_time()-start,limits=limits.tolist(),
                  ready=ready.tolist()))


if __name__=="__main__":
    run()

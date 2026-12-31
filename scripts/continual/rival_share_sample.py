"""CL2013. Paired testing in the existing native court."""
from pathlib import Path
import sys
import numpy as np
from . import rival_share as actor,rival_flight_practice as previous
from .rival_flight_practice import live,match,newer,job,proof

ROOT=Path("artifacts/cl2013_rival_share")
PLAN=ROOT/"PROTOCOL.md"


def examples(name,files):
    if name=="prior":
        yield from match.history.cases(files)
    elif name=="settle":
        with newer.fixed():
            yield from proof.cases(name,files)
    elif name in ("earlier","next"):
        with live.application(name):
            yield from proof.cases(name,files)
    else:
        raise ValueError(name)


def movements(case,models,court,pressure,methods):
    (_,_,cut),p,t,m,_=case
    b=m["trial"]
    if not b or not actor.motor.candidate(b.get("branch"),b.get("trigger")):
        return
    home,library,direction=models
    model=library,(direction,"learned" if pressure else "stock")
    req=m["r"]
    f=np.asarray(req["choice"]["f"])
    s=req["revision"]
    first,x=p["obs"][t][1],p["obs"][t+4][1]
    delta,w=actor.optics.change(first,x)
    np.testing.assert_array_equal(delta,s["delta"])
    assert w==s["weight"]
    z,tape=actor.new_drive(*model,court.limits,b["original"],b["bridge"],np.asarray(b["ref"]),f)
    n=match.check_start(p,m,t)
    assert n>4
    np.testing.assert_allclose(tape[:n],np.asarray(p["actions"][t:t+n])[:,:5],rtol=0.,atol=1.e-8)
    # The entry gain is set at the public cue, before any updates for this turn.
    answers={}
    for key in methods:
        gain=s["gain"] if key!="static" else .2
        fresh=actor.update(f,first,x,gain,key if key!="static" else "shared")
        u=actor.answer(f,fresh,model,court.limits,b,tape)
        np.testing.assert_array_equal(u[:4],tape[:4])
        answers[key]=u
    info=dict(index=(m["i"],m["p"],m["j"]),f=f.tolist(),gain=s["gain"],
              original=s["changed"],weight=w,delta=delta.tolist(),n=n)
    return info,answers,cut,p["placements"]["delivered"][m["j"]]


def run(panel):
    files={Path(__file__),PLAN,Path(actor.__file__),Path(actor.optics.__file__)}
    models=previous.context(files)
    methods=actor.OPTIONS
    if panel in ("next","settle"):
        from . import rival_share_select as select
        methods=select.transfer(files)
    rows=[]
    with match.native(files) as court:
        for case in examples(panel,files):
            study=movements(case,models,court,panel in ("earlier","next"),methods)
            if study is None:
                continue
            info,answers,cut,event=study
            used={u.tobytes():match.env.fixed(u) for u in answers.values()}
            # Reuse exact repeats only. No substitution for nearly equal actions.
            candidate={j:u for j,u in enumerate(used.values())}
            grades=court.run(cut,candidate)
            key=dict(zip(used,grades.values(),strict=True))
            results={k:key[u.tobytes()] for k,u in answers.items()}
            p,t=case[1:3]
            n=min(len(results["fixed"]["q"]),info["n"])
            np.testing.assert_allclose(results["fixed"]["q"][:n],
                                       [o[2][:5] for o in p["obs"][t:t+n]],rtol=0.,atol=1.e-7)
            native=event["near_landed"]
            if native!=results["fixed"]["grades"][0]["win"]:
                assert native and len(results["fixed"]["q"])<=info["n"]
            rows.append(dict(**info,result=results,native=native))
            print(panel,info["index"],len(used),[int(g["grades"][0]["win"]) for g in results.values()],flush=True)
        match.store(ROOT/(panel+".json.gz"),files,rows=rows,checks=court.checks)


if __name__=="__main__":
    sys.setrecursionlimit(7800)
    run(sys.argv[1])

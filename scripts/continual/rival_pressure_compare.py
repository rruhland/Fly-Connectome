"""CL2000. Compare movement at the same late cues before trying another opponent."""
from pathlib import Path
import sys
import numpy as np
from . import rival_pressure_live as live, rival_pressure as policy
from . import rival_symmetry_match as match, rival_confirm as newer

from .rival_pressure import ROOT,PLAN,PRACTICE,STRENGTH


def controls(f,ref,b,limits,reader,normal,prior):
    z=live.origin(reader,f,ref,normal,b["original"],b["bridge"])
    return {k:prior.commands(f,z,ref,limits,k) for k in STRENGTH}


def examples(panel,files):
    if panel=="earlier":
        yield from match.history.cases(files)
    elif panel=="next":
        with newer.fixed():
            yield from newer.proof.cases("settle",files)
    else:
        raise ValueError(panel)


def compare(panel):
    sys.setrecursionlimit(7800)
    from scripts.experimental import tt1065_rotary_transfer as optical
    files={PLAN,PRACTICE,Path(__file__),optical.MODEL}
    files.update(Path(m.__file__) for m in (match,match.history,match.witness,match.choose,
                      newer,policy,policy.motor,policy.motor.motion,live,live.base,live.base.prior,
                      live.base.settle,live.base.settle.release,optical))
    normal=optical.Arm().coef[-2:,1].copy()
    wide=live.base.prior.endpoint.model(files)
    with np.load(PRACTICE) as data:
        practice=policy.train(data)
    rows=[]
    with match.native(files) as court:
        for (_,_,cut),p,t,m,_ in examples(panel,files):
            b=m["trial"]
            if not b or not live.candidate(b.get("branch"),b.get("trigger")):
                continue
            f=np.asarray(m["r"]["choice"]["f"])
            ref=np.asarray(b["ref"])
            key=[m["i"],m["p"],m["j"]]
            n=match.check_start(p,m,t)
            assert n>0
            u=controls(f,ref,b,court.limits,wide,normal,practice)
            np.testing.assert_allclose(u["stock"][:n],np.array(p["actions"][t:t+n])[:,:5],
                                       atol=1.e-8,rtol=0.)
            np.testing.assert_allclose(ref,cut["ref"][:5],atol=1.e-8,rtol=0.)
            y=court.run(cut,{k:match.env.fixed(a) for k,a in u.items()})
            y0=y["stock"]
            seen=min(n,len(y0["q"]))
            np.testing.assert_allclose(y0["q"][:seen],[o[2][:5] for o in p["obs"][t:t+seen]],
                                       atol=1.e-7,rtol=0.)
            a=p["placements"]["delivered"][m["j"]]
            known=(panel=="earlier" and key==[23,0,3])
            assert y0["grades"][0]["win"]==(a["near_landed"] and not known)
            assert y0["grades"][0]["hit"]==(bool(a["near_contact"]) and not known)
            follow=p["placements"]["delivered"][m["j"]+1:]
            if a["near_landed"]:
                assert follow
            rows.append(dict(index=key,truncated=known,n=n,public=f.tolist(),next_ok=bool(follow[0]["near_landed"])
                             if follow else None,weight=practice.weight(f),result=y))
            print(panel,key,round(practice.weight(f),2),[int(x["grades"][0]["win"]) for x in y.values()],
                  flush=True)
        match.store(ROOT/f"local-{panel}.json.gz",files,rows=rows,
                    learned={k:t.tolist() for k,t in vars(practice).items()},checks=court.checks)


if __name__=="__main__":
    compare(sys.argv[1])

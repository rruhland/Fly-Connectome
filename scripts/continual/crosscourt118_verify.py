"""Reissue all decisions, compare with the parent movement and check clearance."""
from pathlib import Path
from time import process_time
import sys
import numpy as np
from . import crosscourt118_fit as fit
from .crosscourt118_fit import archive,player,TRAIN,read,write,ROOT,live
from .crosscourt118_cases import GROUPS,CHECK,match,shadow

OUT=ROOT/"verified.json.gz"


def motion(q,rate):
    diff=np.diff(q,axis=0)
    def stat(v):
        speed=(v*v).sum()
        jerk=np.diff(v,n=2,axis=0)
        return [len(v),speed,float((jerk*jerk).sum()),
                  int((v[1:]*v[:-1]<0.).sum()),float(np.sum(abs(v)))]
    return [stat(diff*60),stat(np.asarray(rate)*5.2)]


def one(court,model,rule,row,state,prior):
    p=row["public"]
    actor=player.Transfer(model,rule,court.limits,p["f"],p["prev"],p["last"])
    def ctl(k,q,ref):
        if k>=46:
            return np.zeros(5)
        return actor.step(p["x"][k] if k<=4 else None,q,ref,prior[k])
    z=court.run(state,dict(old=match.env.fixed(prior),new=ctl))
    old=z["old"]
    new=z["new"]
    assert (old["grades"][0]["win"],old["grades"][0]["hit"])==(row["won"],row["hit"])
    assert actor.use is not None
    np.testing.assert_array_equal(old["tape"][:4],new["tape"][:4])
    np.testing.assert_array_equal(old["q"][:5],new["q"][:5])
    n=min(row["n"],46,len(old["q"]),len(new["q"]))
    if actor.use:
        shadow.measure(court,state,z,46)
    else:
        assert new==old
    replay=player.Transfer(model,rule,court.limits,p["f"],p["prev"],p["last"])
    ref=np.array(p["ref"])
    step,lo,hi=court.limits
    writes=0
    for k,q in enumerate(new["q"][:46]):
        u=replay.step(p["x"][k] if k<=4 else None,q,ref,prior[k])
        np.testing.assert_allclose(u,new["tape"][k],atol=1.e-8,rtol=0.)
        ref=np.clip(ref+step*u,lo,hi)
        writes+=1
    assert replay.use==actor.use
    def summarize(d):
        return dict(grades=d["grades"],motion=motion(d["q"][:n],d["tape"][:n]),
                    clearance=d.get("clearance"))
    return dict(key=row["key"],index=row["index"],use=actor.use,cost=actor.late.cost,
                 writes=writes,old=summarize(old),new=summarize(new))


def run():
    files={Path(__file__),Path(fit.__file__)}
    start=process_time()
    skill=live.load(files)
    rule=player.load(files)
    study=read(player.PATH,files)
    old=read(TRAIN,files)
    seen=set()
    rows=[]
    with match.native(files) as court:
        for group,source in (("prior",GROUPS),("later",CHECK)):
            by_key={s["key"]:s for s in old["rows"]}
            for r,state,tape in archive.cases(source,files,seen):
                z=one(court,skill,rule,r,state,tape)
                if group=="prior":
                    earlier=by_key.pop(z["key"])
                    kind="later" if z["use"] else "archive"
                    assert earlier["options"][kind]["grades"]==z["new"]["grades"]
                rows.append(dict(group=group,**z))
                if len(rows)%30==0:
                    print(len(rows),z["index"],sum(b["use"] for b in rows),
                        [sum(b[k]["grades"][0]["win"] for b in rows) for k in ("old","new")],
                        round(process_time()-start,2),flush=True)
            if group=="prior":
                assert not by_key
                assert sum(z["use"] for z in rows)==study["earlier"]["used"]
    write(OUT,files,rows=rows,cpu=process_time()-start)


if __name__=="__main__":
    sys.setrecursionlimit(7800)
    run()

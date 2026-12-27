"""CL1892. Causal recorded-lesson play on distinct groups and height stresses."""
from pathlib import Path
import time
import numpy as np

from . import speed_shortfall_fit as fit, rim_authority_score as grade, release_coverage_score as coverage
from .speed_shortfall_fit import actor, bench, pair, sessions, films, ROOT, FIT
from .release_coverage_score import exp, energy, live

RESULT = ROOT/"results.json.gz"


def inputs():
    return [*fit.inputs(),FIT,Path(__file__),Path(grade.__file__),Path(fit.__file__),live.RESULT,
            Path(live.__file__),Path(exp.__file__),Path(coverage.__file__),coverage.RESULT,energy.prior.RESULT]


def extras(files):
    motor,params = bench.weights(),bench.governor.screen.weights()
    constants = bench.old.archive.sim.constants()
    for row in pair.read(live.RESULT)["rows"]:
        i = row["i"]
        role = "base" if live.study.use(i,"base") else "online"
        f = live.study.path(i,role)
        files.append(f)
        r, = pair.read(f)
        with live.study.config(i,role):
            p = bench.old.mechanics(i,r,constants)
            state = bench.old.audit.initial(r)["table"]
            e = bench.prepare(i,r,p,state,motor,params)
        yield "lively",i,r,e
    until = time.monotonic()+180
    while not coverage.RESULT.exists():
        if time.monotonic()>until:
            raise FileNotFoundError(coverage.RESULT)
        time.sleep(.5)
    rows = pair.read(coverage.RESULT)["rows"]
    for h in coverage.ROLES:
        for row in rows:
            i = row["i"]
            f = exp.path(i,h)
            files.append(f)
            r, = pair.read(f)
            ref = row[str(h)]
            ctx = exp.config(i,h) if h else exp.study.config(i,"online")
            with ctx:
                e = bench.prepare(i,r,np.array(ref["params"]),np.array(ref["state"]),motor,params)
            yield "short"+str(h),i,r,e


def policy(e,w,prior,role):
    _,ratio = prior[role]
    features = actor.basis(e["frames"],ratio,role=="reverse")
    return actor.apply(e["x"],w,features,e["origin"])


def report(rows,role):
    vs = [dict(r,base=r["reset"]) for r in rows]
    out = grade.stats(vs,role)
    out.update(available=sum(r["before"][role][0] is not None for r in rows),
               diff=sum(r["different"][role] for r in rows))
    return out


def main():
    law = pair.read(FIT)
    assert law["pins"]==films.src.pins(fit.inputs())
    w = np.array(law["w"])[None]
    files = inputs()
    rows = []
    with pair.runtime() as (play,sim):
        for episodes in (fit.read(True),fit.read(False),extras(files)):
            for d,r,e in fit.stream(episodes):
                x = np.concatenate([policy(e,w,d["before"],k) for k in actor.ROLES])
                u,q,slots = grade.evaluate(e,r,x,play,sim)
                np.testing.assert_array_equal(u[1],e["tape"])
                np.testing.assert_allclose(q[1],[t["measured"][1:4] for t in r["trace"][16:]],
                                           atol=1.e-8,rtol=0)
                d.update(dict(zip(actor.ROLES,slots,strict=True)))
                d.update(different={k:bool((u[0]!=t).any()) for k,t in zip(actor.ROLES,u,strict=True)})
                rows.append(d)
                if len(rows)%24==0:
                    print(len(rows),pair.cpu(),flush=True)
    groups = {k:[r for r in rows if r["panel"]==k] for k in sorted({r["panel"] for r in rows})}
    groups["held"] = rows[48:168]
    assert len(rows)==216 and groups["held"][-1]["panel"]=="short0"
    stats = {name:{k:report(batch,k) for k in actor.ROLES} for name,batch in groups.items()}
    sessions.base.write(RESULT,dict(rows=rows,stats=stats,pins=films.src.pins(files),cpu=pair.cpu()))


if __name__=="__main__":
    main()

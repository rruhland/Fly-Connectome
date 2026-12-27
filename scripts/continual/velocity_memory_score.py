"""CL1914. Cross-check the selected direct rate fields and oracle selector headroom."""
from pathlib import Path
import numpy as np
from . import velocity_memory_fit as fit, motion_alternative
from .velocity_memory_fit import train,study,pair,films,sessions,grade,model,BANK,RESULT,LAWS,ROOT

ROLES = ("base","both",*LAWS,"informed")


def evaluate(film,e,bank,law,play,sim):
    choices = bank["choice"]
    x = fit.actions(e,np.asarray(bank["w"]))[[0,*[choices[k] for k in ROLES[1:4]]]]
    u,q,slots = train.grade.evaluate(e,film,x,play,sim)
    np.testing.assert_array_equal(u[0],e["rehearsal"])
    end = e["r"]["start"]+e["revision"]
    assert (u[:,:end]==u[0,:end]).all()
    low,high = pair.common.grade(sim,e,u)
    for j,s in enumerate(slots):
        stop = e["stop"]
        tape = np.pad(u[j],((0,max(0,stop+16-len(u[j]))),(0,0)),mode="edge")
        measured = motion_alternative.measured(e["p"][0],tape)
        np.testing.assert_allclose(measured[:len(q[j]),1:4],q[j],atol=1.e-8,rtol=0.)
        np.testing.assert_array_equal(low[:,j],s["shifts"])
        s.update(upper=high[:,j],pitch=u[j,:,1:4].astype(int),
                 complete=np.linalg.norm(np.diff(measured[stop:stop+16],axis=0),axis=1).sum())
        s["hits"] = s["hits"][s["hits"][:,3]>0,:5]
        s["protected"] = fit.review.grade.passes(slots[0],s)
    return dict(zip(ROLES,[*slots,slots[ROLES.index(law)]],strict=True))


def comparison(a,b):
    assert (a["i"],a["seed"])==(b["i"],b["seed"])
    scores = np.array([[r[k]["n"] for k in ROLES[:4]] for r in (a,b)])
    passes = np.array([[r[k]["protected"] for k in ROLES[:4]] for r in (a,b)])
    out = []
    for m in [np.ones_like(scores,dtype=bool),*passes.transpose(2,0,1)]:
        val = np.where(m,scores,-100)
        shared = val.sum(0).max()
        separate = val.max(1).sum()
        assert 0<=shared<=separate
        out.append([shared,separate])
    return dict(i=a["i"],scores=scores,totals=out)


def main():
    files = [Path(__file__),Path(fit.__file__),Path(grade.__file__),Path(motion_alternative.__file__),
             Path(fit.review.grade.__file__),BANK,Path(model.__file__),ROOT/"PROTOCOL.md"]
    bank = pair.read(BANK)
    for role,j in bank["choice"].items():
        print(role,j,bank["donors"][j-1] if j else None)
    with pair.runtime() as (play,sim):
        rows = []
        for k,i,film,e,ref in study.examples(files):
            study.verify(e,film,ref,play,sim)
            rows.append(dict(panel=k,i=i,seed=film["seed"],start=e["r"]["start"],stop=e["stop"],
                             cut=e["revision"],**evaluate(film,e,bank,k,play,sim)))
    report,pairs = {},{}
    for part in ("practice","later"):
        group = [r for r in rows if (r["i"]%6<4)==(part=="practice")]
        report[part] = {k:grade.stats(group,k) for k in ROLES}
        pairs[part] = [comparison(a,b) for a,b in zip(*[[r for r in group if r["panel"]==k] for k in LAWS],strict=True)]
        for k,s in report[part].items():
            print(part,k,s["n"],s["floor"],s["high"],s["reach"][:4],s["motion"]["measured"]["rapid"],flush=True)
    sessions.base.write(RESULT,dict(rows=rows,report=report,pairs=pairs,cpu=pair.cpu(),pins=films.src.pins(files)))


if __name__=="__main__":
    main()

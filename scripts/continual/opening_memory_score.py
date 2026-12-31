"""CL1942. Chronological reissue with a fresh observation per chosen movement."""
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import opening_memory_fit as fit
from .opening_memory_fit import actor, body, old, train, study, films, pair, sessions, RESULT, MODEL

NAMES = ("base","carry","reset","reverse","first","fixed")


def advance(memory,lesson):
    if lesson is None:
        return memory
    out = lesson.copy()
    out[:1] = 0.
    out[2] = 0.
    out[3] *= -1.
    if memory is not None:
        out[4] = memory[4]
    return out


def response(name,i):
    if name.startswith("switch_"):
        return name[7:] if i%6 in (3,4) else "signed"
    return name


def episode(ex,curve,wave,engine,memory,pre,w,reference):
    play,sim = engine
    law,i,film,b,_ = ex
    e = fit.setup(b,curve,pre)
    p, = e["p"]
    if not wave:
        p[106] = 0.
    m = np.zeros((len(w),3)) if memory is None else memory
    x = actor.apply(e["broad"],e["horizon"],w,m)
    slots,u,q = [],[],[]
    for control,learning in ((x[:-1],"carry"),(x[-1:],"fixed")):
        a,d,s = train.grade.evaluate(e,film,control,play,sim,learning)
        u.extend(a)
        q.extend(d)
        slots.extend(s)
    u,q = np.array(u),np.array(q)
    np.testing.assert_array_equal(u[0,:,1:4],reference["pitch"])
    np.testing.assert_array_equal(slots[0]["shifts"],reference["shifts"])
    start,stop = e["r"]["start"],e["stop"]
    if memory is None:
        np.testing.assert_array_equal(u[1],u[2])
    lesson = fit.observation(e,u,q)
    for j,s in enumerate(slots):
        measured = body.measured(p,u[j],curve)
        np.testing.assert_allclose(q[j],measured[:-1,1:4],rtol=0,atol=1.e-8)
        s["hits"] = s["hits"][s["hits"][:,3]>0,:5]
        s.update(pitch=u[j,:,1:4].astype(int),complete=None)
        if start is not None and stop<len(u[j]):
            tape = np.pad(u[j],((0,max(0,stop+16-len(u[j]))),(0,0)),mode="edge")
            s["complete"] = np.linalg.norm(np.diff(body.measured(p,tape,curve)[stop:stop+16],axis=0),axis=1).sum()
    row = dict(panel=law,i=i,start=start,stop=stop,read=m,lesson=lesson,
               **dict(zip(NAMES,slots,strict=True)))
    return row,advance(memory,lesson)


def report(rows,name):
    v = train.grade.stats(rows,name)
    n = np.array([s[name]["n"] for s in rows]).reshape(4,6)
    ref = np.array([[s[k]["n"] for s in rows] for k in ("base","reset")]).reshape(2,4,6)
    group = (n-ref).sum(2)
    v.update(slot=n.sum(0),group=group,omit_setup=group.sum(1)-group.max(1),
             later=n[:,1:].sum(),lost=((n==0)&(ref>0)).sum((1,2)),
             tail=np.mean([s[name]["complete"] for s in rows if s[name]["complete"] is not None]))
    return v


def main():
    files = [Path(__file__),Path(fit.__file__),MODEL,study.RESULT,*fit.inputs()]
    w = np.repeat(np.array(pair.read(MODEL)["model"]["w"])[None],len(NAMES),axis=0)
    w[0] = 0.
    pre = np.array(pair.read(old.MODEL)["models"]["broad"]["w"])
    inputs = list(old.challenge(old.weak,files))
    data = pair.read(study.RESULT)
    curves = dict(original=None,**{k:np.array(a) for k,a in data["curves"].items()})
    results,stats = {},{}
    cpp,probe = pair.run.CPP,pair.probe
    with ExitStack() as stack:
        engines = {}
        for k,z in curves.items():
            stack.enter_context(patch.object(pair.run,"CPP",cpp))
            stack.enter_context(patch.object(pair,"probe",probe))
            engines[k] = stack.enter_context(body.runtime(z))
        for name in (*curves,"switch_delay","switch_lead"):
            for wave in (True,False):
                suffix = "" if wave else "_plain"
                key = name+suffix
                rows = results[key] = []
                for ex in inputs:
                    i = ex[1]
                    if i%6==0:
                        memory = None
                    k = response(name,i)
                    ref = data["rows"][k+suffix][i]["broad"]
                    row,memory = episode(ex,curves[k],wave,engines[k],memory,pre,w,ref)
                    rows.append(row)
                stats[key] = {k:report(rows,k) for k in NAMES}
                print(key,[int(s["n"]) for s in stats[key].values()],pair.cpu(),flush=True)
    sessions.base.write(RESULT,dict(rows=results,report=stats,pins=films.src.pins(files),cpu=pair.cpu()))


if __name__=="__main__":
    main()
